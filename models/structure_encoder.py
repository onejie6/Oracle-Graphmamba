"""Joint local-global stroke topology encoder.

Residual GatedGCN layers aggregate local stroke contacts; a sequence branch scans
the nodes in a serialized order (``GraphBatch.order_pos``, the Fiedler order by
default) and a learned element-wise gate fuses the two. ``encoder`` selects the
sequence branch: ``mamba_bi`` (the OracleGraphMamba encoder: one Mamba block
shared by both scan directions), ``mamba_fwd``, ``gru``, ``gatedgcn`` (no
sequence branch) or ``graph_mamba`` (degree-sorted scan with training noise).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.graph_batch import GraphBatch

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    Mamba = None
    HAS_MAMBA = False

ENCODERS = ("mamba_bi", "mamba_fwd", "gru", "gatedgcn", "graph_mamba")


class GatedGCNLayer(nn.Module):
    """Gated message passing over ``edge_index`` (edge j -> i aggregates at i)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.self_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.msg_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.edge_gate = nn.Linear(self.hidden_dim * 3, self.hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, edge_index: torch.Tensor, h: torch.Tensor):
        src, dst = edge_index
        if src.numel() == 0:
            return self.norm(h + self.dropout(F.silu(self.self_proj(h))))
        h_src, h_dst = h[src], h[dst]
        gate = torch.sigmoid(self.edge_gate(torch.cat([h_src, h_dst, h_src - h_dst], dim=-1)))
        msg = self.msg_proj(h_src) * gate
        agg = torch.zeros_like(h).index_add_(0, dst, msg)
        deg = torch.zeros((h.shape[0], 1), dtype=h.dtype, device=h.device)
        deg.index_add_(0, dst, torch.ones((dst.shape[0], 1), dtype=h.dtype, device=h.device))
        out = F.silu(self.self_proj(h) + agg / deg.clamp(min=1.0))
        return self.norm(h + self.dropout(out))


def _sequence_layout(key: torch.Tensor, batch: torch.Tensor, num_graphs: int):
    """Sort nodes by (graph, key); return padded gather index [B, L] (-1 = pad) and lengths."""
    perm = torch.argsort(key, stable=True)
    perm = perm[torch.argsort(batch[perm], stable=True)]
    lengths = torch.bincount(batch, minlength=num_graphs)
    starts = torch.cumsum(lengths, 0) - lengths
    rank = torch.arange(perm.numel(), device=key.device) - starts[batch[perm]]
    index = torch.full((num_graphs, int(lengths.max())), -1, dtype=torch.long, device=key.device)
    index[batch[perm], rank] = perm
    return index, lengths


def _reverse_valid(index: torch.Tensor, lengths: torch.Tensor):
    """Reverse each row's valid prefix, keeping padding at the end."""
    pos = torch.arange(index.shape[1], device=index.device)[None, :]
    src = (lengths[:, None] - 1 - pos).clamp(min=0)
    rev = torch.gather(index, 1, src)
    return torch.where(pos < lengths[:, None], rev, torch.full_like(rev, -1))


class SequenceBranch(nn.Module):
    def __init__(self, hidden_dim: int, encoder: str, d_state=16, d_conv=4, expand=1):
        super().__init__()
        self.encoder = encoder
        if encoder in ("mamba_bi", "mamba_fwd", "graph_mamba"):
            if not HAS_MAMBA:
                raise ImportError(f"mamba_ssm is required for encoder={encoder}")
            self.seq = Mamba(d_model=hidden_dim, d_state=d_state, d_conv=d_conv, expand=expand)
        elif encoder == "gru":
            self.seq = nn.GRU(hidden_dim, hidden_dim, num_layers=1, bidirectional=True, batch_first=True)
            self.seq_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        else:
            raise ValueError(encoder)

    def _scan(self, h: torch.Tensor, index: torch.Tensor):
        """Run Mamba over node sequences given a padded gather index; scatter back."""
        valid = index >= 0
        dense = torch.where(valid[..., None], h[index.clamp(min=0)], torch.zeros((), dtype=h.dtype, device=h.device))
        out = self.seq(dense)
        scattered = torch.zeros_like(h)
        scattered[index[valid]] = out[valid].to(h.dtype)
        return scattered

    def forward(self, h, order_key, batch, num_graphs, edge_index=None):
        if self.encoder == "graph_mamba":
            deg = torch.zeros(h.shape[0], device=h.device).index_add_(
                0, edge_index[0], torch.ones(edge_index.shape[1], device=h.device))
            draws = 1 if self.training else 5
            out = 0
            for _ in range(draws):
                index, _ = _sequence_layout(deg + torch.rand_like(deg), batch, num_graphs)
                out = out + self._scan(h, index)
            return out / draws

        index, lengths = _sequence_layout(order_key, batch, num_graphs)
        if self.encoder == "gru":
            valid = index >= 0
            dense = torch.where(valid[..., None], h[index.clamp(min=0)], torch.zeros((), dtype=h.dtype, device=h.device))
            packed = nn.utils.rnn.pack_padded_sequence(dense, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.seq(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=index.shape[1])
            out = self.seq_proj(out)
            scattered = torch.zeros_like(h)
            scattered[index[valid]] = out[valid].to(h.dtype)
            return scattered
        fwd = self._scan(h, index)
        if self.encoder == "mamba_fwd":
            return fwd
        return 0.5 * (fwd + self._scan(h, _reverse_valid(index, lengths)))


class GraphMambaEncoder(nn.Module):
    def __init__(self, in_dim: int = 8, hidden_dim: int = 128, out_dim: int = 8,
                 encoder: str = "mamba_bi", mamba_d_state: int = 16, mamba_d_conv: int = 4,
                 mamba_expand: int = 1, num_classes: int = 20000):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f"encoder must be one of {ENCODERS}")
        self.encoder = encoder
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.cls_head = nn.Linear(self.hidden_dim, self.num_classes)
        self.input_proj = nn.Linear(in_dim, self.hidden_dim)
        self.gnn1 = GatedGCNLayer(self.hidden_dim, dropout=0.1)
        self.gnn2 = GatedGCNLayer(self.hidden_dim, dropout=0.1)
        self.sequence_encoder = None
        if encoder != "gatedgcn":
            self.sequence_encoder = SequenceBranch(self.hidden_dim, encoder, mamba_d_state,
                                                   mamba_d_conv, mamba_expand)
            self.fusion_gate = nn.Sequential(
                nn.Linear(self.hidden_dim * 2, self.hidden_dim), nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim), nn.Sigmoid())
        self.feat_head = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, out_dim))

    @staticmethod
    def _graph_mean(x, batch, num_graphs):
        total = torch.zeros((num_graphs, x.shape[-1]), dtype=x.dtype, device=x.device).index_add_(0, batch, x)
        count = torch.bincount(batch, minlength=num_graphs).clamp(min=1).to(x.dtype)
        return total / count[:, None]

    def forward(self, g: GraphBatch, return_embeddings: bool = False):
        """Return node embeddings Z, or (pred_feat [N,8], node states, class logits [B,C])."""
        h = self.input_proj(g.feat)
        h = self.gnn1(g.edge_index, h)
        h = self.gnn2(g.edge_index, h)
        if self.sequence_encoder is None:
            h_fused, pooled = h, self._graph_mean(h, g.batch, g.num_graphs)
        else:
            h_seq = self.sequence_encoder(h, g.order_pos, g.batch, g.num_graphs, g.edge_index)
            pooled = self._graph_mean(h_seq, g.batch, g.num_graphs)
            gate = self.fusion_gate(torch.cat([h, h_seq], dim=-1))
            h_fused = gate * h + (1.0 - gate) * h_seq
        if return_embeddings:
            return h_fused
        return self.feat_head(h_fused), h_fused, self.cls_head(pooled)
