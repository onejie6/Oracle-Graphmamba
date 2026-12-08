"""Run one stroke graph through the encoder and the diffusion U-Net and compute the training loss.

    python examples/forward_check.py [path/to/oracle.png]

Without an image, a small random graph is used. The Mamba encoder needs a CUDA
GPU with ``mamba-ssm``; on CPU the script falls back to the bidirectional-GRU
branch so that the shapes can still be checked.
"""
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.graph_batch import collate_graphs, order_positions, pad_nodes  # noqa: E402
from data.graph_builder import OracleStrokeGraphBuilder  # noqa: E402
from data.serialization import fiedler_serialization  # noqa: E402
from models.diffusion import DiffusionUNet, GaussianDiffusion, get_beta_schedule  # noqa: E402
from models.structure_encoder import HAS_MAMBA, GraphMambaEncoder  # noqa: E402
from models.tokens import graph_tokens  # noqa: E402


def random_graph(n=12, seed=0):
    rng = np.random.default_rng(seed)
    feat = rng.random((n, 8)).astype(np.float32)
    adj = np.eye(n, dtype=np.uint8)
    for i in range(n - 1):
        adj[i, i + 1] = adj[i + 1, i] = 1
    order = fiedler_serialization(adj.astype(np.float32), feat[:, 4:6])
    return {"feat": feat, "adj": adj, "order_pos": order_positions(np.asarray(order), n)}


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = yaml.safe_load(open(os.path.join(here, "configs", "model.yaml")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if len(sys.argv) > 1:
        res = OracleStrokeGraphBuilder().build_from_image(sys.argv[1])
        graph = {"feat": res.feat, "adj": (res.adj > 0).astype(np.uint8), "order_pos": res.order_pos}
    else:
        graph = random_graph()
    batch = collate_graphs([graph]).to(device)

    e = dict(cfg["encoder"])
    if not (HAS_MAMBA and device.type == "cuda"):
        print("mamba-ssm/CUDA not available: using the GRU sequence branch for this shape check")
        e["encoder"] = "gru"
    encoder = GraphMambaEncoder(**e).to(device).eval()
    with torch.no_grad():
        tokens = graph_tokens(encoder, batch, batch.feat)          # [N, 128]
    tokens, mask = pad_nodes(tokens, batch.ptr)                     # [1, N, 128], [1, N]
    print("structural tokens:", tuple(tokens.shape))

    d = cfg["diffusion"]
    unet = DiffusionUNet(in_channels=3, out_channels=3, model_channels=d["model_channels"],
                         channel_mult=tuple(d["channel_mult"]), num_res_blocks=d["num_res_blocks"],
                         dropout=d["dropout"], image_size=d["image_size"], context_dim=d["context_dim"]).to(device)
    diffusion = GaussianDiffusion(get_beta_schedule("linear", d["beta_start"], d["beta_end"], d["T"]), unet, device)
    x0 = torch.zeros(1, 3, d["image_size"], d["image_size"], device=device)   # a blank target image
    t = torch.randint(0, d["T"], (1,), device=device)
    class_id = torch.tensor([7], device=device)                    # any category index
    lam = d["lambda"]
    loss = diffusion.p_losses(x0, t, graph_feat=tokens, class_id=class_id, graph_mask=mask,
                              lambda_noise=lam["noise"], lambda_x0=lam["x0"],
                              lambda_edge=lam["edge"], edge_gamma=lam["edge_gamma"])
    print(f"training loss at t={int(t)}: {float(loss):.4f}")
    print(f"parameters: encoder {sum(p.numel() for p in encoder.parameters()) / 1e6:.1f}M, "
          f"U-Net {sum(p.numel() for p in unet.parameters()) / 1e6:.1f}M")


if __name__ == "__main__":
    main()
