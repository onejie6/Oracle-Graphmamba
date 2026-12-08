import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .modules import ResnetBlock, AttnBlock, CrossAttnBlock, Downsample, Upsample, get_timestep_embedding, nonlinearity, TimestepEmbedSequential

class DiffusionUNet(nn.Module):
    def __init__(self, 
                 in_channels=3, 
                 out_channels=3, 
                 model_channels=64, 
                 channel_mult=(1, 2, 4, 8), 
                 num_res_blocks=2, 
                 attention_resolutions=(16, 8), 
                 dropout=0.1, 
                 num_heads=1,
                 image_size=64,
                 context_dim=128,
                 num_classes=20000):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.num_heads = num_heads
        self.context_dim = context_dim

        time_embed_dim = model_channels * 4
        self.num_classes = num_classes
        self.class_emb = nn.Embedding(num_classes + 1, model_channels * 4, padding_idx=0) # +1 for unconditional (index 0 is padding/null)
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(nn.Conv2d(in_channels, model_channels, 3, padding=1))
        ])
        
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResnetBlock(
                        in_channels=ch,
                        out_channels=mult * model_channels,
                        dropout=dropout,
                        temb_channels=time_embed_dim
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    layers.append(AttnBlock(ch))
                    # Inject graph tokens after image self-attention.
                    layers.append(CrossAttnBlock(ch, context_dim=self.context_dim))
                
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                input_block_chans.append(ch)
                
            if level != len(channel_mult) - 1:
                self.input_blocks.append(TimestepEmbedSequential(Downsample(ch, with_conv=True)))
                input_block_chans.append(ch)
                ds *= 2

        self.middle_block = TimestepEmbedSequential(
            ResnetBlock(in_channels=ch, out_channels=ch, dropout=dropout, temb_channels=time_embed_dim),
            AttnBlock(ch),
            # The bottleneck receives the same graph-token condition.
            CrossAttnBlock(ch, context_dim=self.context_dim),
            ResnetBlock(in_channels=ch, out_channels=ch, dropout=dropout, temb_channels=time_embed_dim),
        )

        self.output_blocks = nn.ModuleList([])
        for level, mult in reversed(list(enumerate(channel_mult))):
            for i in range(num_res_blocks + 1):
                layers = [
                    ResnetBlock(
                        in_channels=ch + input_block_chans.pop(),
                        out_channels=model_channels * mult,
                        dropout=dropout,
                        temb_channels=time_embed_dim
                    )
                ]
                ch = model_channels * mult
                if ds in attention_resolutions:
                    layers.append(AttnBlock(ch))
                    # Inject graph tokens after image self-attention.
                    layers.append(CrossAttnBlock(ch, context_dim=self.context_dim))
                
                if level and i == num_res_blocks:
                    layers.append(Upsample(ch, with_conv=True))
                    ds //= 2
                
                self.output_blocks.append(TimestepEmbedSequential(*layers))

        self.out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

    def forward(self, x, timesteps, graph_feat=None, class_id=None, graph_mask=None):
        """
        x: [B, In_Channels, H, W]  (Noisy Image)
        timesteps: [B]
        graph_feat: [B, N, D_feat] (Graph node features)
        graph_mask: [B, N] bool, True for real (non-padding) tokens
        """
        t = get_timestep_embedding(timesteps, self.model_channels)
        emb = self.time_embed(t)
        if class_id is not None:
            # class_id is -1 for uncond, map -1 to 0 padding index, others + 1
            mapped_class_id = torch.where(class_id == -1, torch.zeros_like(class_id), class_id + 1)
            emb = emb + self.class_emb(mapped_class_id)

        context = graph_feat
        if context is not None and context.dim() == 2:
            context = context.unsqueeze(0) # [1, N, D]

        # Start with the initial convolution
        h = self.input_blocks[0](x, emb)

        hs = [h]
        # Process the rest of the input blocks
        for module in self.input_blocks[1:]:
            h = self._forward_module(module, h, emb, context, graph_mask)
            hs.append(h)

        h = self._forward_module(self.middle_block, h, emb, context, graph_mask)

        for module in self.output_blocks:
            h = torch.cat([h, hs.pop()], dim=1)
            h = self._forward_module(module, h, emb, context, graph_mask)
        
        return self.out(h)

    def _forward_module(self, module, h, emb, context, graph_mask=None):
        if isinstance(module, TimestepEmbedSequential):
            for layer in module:
                if isinstance(layer, CrossAttnBlock):
                    h = layer(h, context, graph_mask)
                elif hasattr(layer, 'forward') and 'emb' in layer.forward.__code__.co_varnames:
                    h = layer(h, emb)
                elif hasattr(layer, 'forward') and 'temb' in layer.forward.__code__.co_varnames:
                    h = layer(h, emb)
                else:
                    h = layer(h)
            return h
        else:
            return module(h, emb)


# --- Diffusion Utilities ---

def get_beta_schedule(beta_schedule, beta_start, beta_end, num_diffusion_timesteps):
    if beta_schedule == "quad":
        betas = (np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2)
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    else:
        raise NotImplementedError(beta_schedule)
    return betas

class GaussianDiffusion(object):
    def __init__(self, betas, model, device):
        self.betas = torch.tensor(betas).float().to(device)
        self.num_timesteps = len(betas)
        self.model = model.to(device)
        self.device = device

        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).to(device), self.alphas_cumprod[:-1]])
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

        axis = torch.arange(-2, 3, dtype=torch.float32, device=device)
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        sigma = 1.0
        radius_sq = xx.square() + yy.square()
        log_kernel = (radius_sq - 2.0 * sigma ** 2) * torch.exp(
            -radius_sq / (2.0 * sigma ** 2)
        )
        log_kernel = log_kernel - log_kernel.mean()
        log_kernel = log_kernel / log_kernel.abs().sum().clamp(min=1e-8)
        self.log_kernel = log_kernel.view(1, 1, 5, 5)

    def _edge_map(self, x: torch.Tensor):
        _, channels, _, _ = x.shape
        kernel = self.log_kernel.repeat(channels, 1, 1, 1)
        return F.conv2d(x, kernel, padding=2, groups=channels)

    def p_losses(
        self,
        x_start,
        t,
        graph_feat=None,
        class_id=None,
        graph_mask=None,
        lambda_noise: float = 1.0,
        lambda_x0: float = 0.5,
        lambda_edge: float = 0.2,
        edge_gamma: float = 3.0,
    ):
        # x_start: [B, C_target, H, W] (Clean Image)
        # graph_feat: [B, N, D_feat] (Structure Condition)
        noise = torch.randn_like(x_start)
        
        x_noisy = (
            self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1) * x_start +
            self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1) * noise
        )
        
        model_output = self.model(x_noisy, t, graph_feat=graph_feat, class_id=class_id, graph_mask=graph_mask)

        # Standard noise-prediction objective.
        loss_noise = (noise - model_output).square().mean()

        # Additional constraints: x0 reconstruction + edge consistency.
        sqrt_alpha_t = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_one_minus_t = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        x0_pred = (x_noisy - sqrt_one_minus_t * model_output) / torch.clamp(sqrt_alpha_t, min=1e-6)
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        loss_x0 = F.l1_loss(x0_pred, x_start)
        edge_delta = torch.abs(self._edge_map(x0_pred) - self._edge_map(x_start))
        edge_per_sample = edge_delta.flatten(1).mean(dim=1)
        normalized_t = t.float() / float(max(self.num_timesteps - 1, 1))
        edge_weight = torch.exp(-float(edge_gamma) * normalized_t)
        loss_edge = (edge_weight * edge_per_sample).mean()

        loss = lambda_noise * loss_noise + lambda_x0 * loss_x0 + lambda_edge * loss_edge
        return loss
