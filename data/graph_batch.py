"""Batching of stroke graphs.

A batch concatenates graphs as in PyG: node tensors are stacked, ``edge_index``
holds every nonzero adjacency entry (self-loops included) and ``batch`` maps each
node to its graph.
"""
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
import torch


@dataclass
class GraphBatch:
    feat: torch.Tensor  # [N, 8]
    edge_index: torch.Tensor  # [2, E]
    batch: torch.Tensor  # [N]
    order_pos: torch.Tensor  # [N]
    ptr: torch.Tensor  # [B + 1]

    @property
    def num_graphs(self) -> int:
        return int(self.ptr.numel() - 1)

    def to(self, device):
        return GraphBatch(*(getattr(self, k).to(device, non_blocking=True)
                            for k in ("feat", "edge_index", "batch", "order_pos", "ptr")))


def order_positions(order: np.ndarray, n: int) -> np.ndarray:
    pos = np.zeros((n,), dtype=np.float32)
    for rank, node in enumerate(order):
        pos[int(node)] = float(rank + 1) / float(len(order))
    return pos


def dummy_graph(dim: int = 8):
    """The 1-node graph the builder returns when extraction finds no strokes."""
    return {"feat": np.zeros((1, dim), np.float32), "adj": np.eye(1, dtype=np.uint8),
            "order_pos": np.ones((1,), np.float32)}


def collate_graphs(graphs: Sequence[Dict[str, np.ndarray]]) -> GraphBatch:
    feats, edges, batch, orders, ptr = [], [], [], [], [0]
    for b, graph in enumerate(graphs):
        n = graph["feat"].shape[0]
        src, dst = np.nonzero(graph["adj"])
        edges.append(np.stack([src, dst]) + ptr[-1])
        feats.append(graph["feat"])
        orders.append(graph["order_pos"])
        batch.append(np.full(n, b, dtype=np.int64))
        ptr.append(ptr[-1] + n)
    return GraphBatch(
        feat=torch.from_numpy(np.concatenate(feats)).float(),
        edge_index=torch.from_numpy(np.concatenate(edges, axis=1)).long(),
        batch=torch.from_numpy(np.concatenate(batch)),
        order_pos=torch.from_numpy(np.concatenate(orders)).float(),
        ptr=torch.tensor(ptr, dtype=torch.long),
    )


def pad_nodes(x: torch.Tensor, ptr: torch.Tensor):
    """[N, ...] -> ([B, Nmax, ...], mask [B, Nmax]) in node order."""
    sizes = (ptr[1:] - ptr[:-1]).tolist()
    nmax = max(sizes)
    out = x.new_zeros((len(sizes), nmax) + tuple(x.shape[1:]))
    mask = torch.zeros((len(sizes), nmax), dtype=torch.bool, device=x.device)
    for b, (start, n) in enumerate(zip(ptr[:-1].tolist(), sizes)):
        out[b, :n] = x[start:start + n]
        mask[b, :n] = True
    return out, mask
