"""Structural tokens Z that condition the diffusion U-Net.

Node embeddings from the stroke-topology encoder plus a Fourier encoding of the
normalized stroke endpoints, so each token carries both topology and location.
"""
from .positional_encoding import get_spatial_positional_encoding


def graph_tokens(encoder, graphs, feat):
    """[N, D] tokens for the nodes of a ``GraphBatch``; ``feat`` is its [N, 8] node features."""
    z = encoder(graphs, return_embeddings=True)
    return z + get_spatial_positional_encoding(feat[:, :4], hidden_dim=z.shape[-1])
