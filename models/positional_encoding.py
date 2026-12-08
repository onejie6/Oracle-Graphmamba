import torch
import math

def get_spatial_positional_encoding(coords: torch.Tensor, hidden_dim: int = 128):
    """
    Fourier features positional encoding for spatial coordinates.
    coords: [N, C] where C=4 (start_x, start_y, end_x, end_y), bounded roughly in [0, 1]
    hidden_dim: Default 128
    """
    N, C = coords.shape
    device = coords.device
    
    dim_per_coord = hidden_dim // C
    half_dim = dim_per_coord // 2
    
    pe = []
    # Frequency bands for NeRF-like smooth smooth spatial mapping
    bands = 2 ** torch.arange(0, half_dim, dtype=torch.float32, device=device)
    
    for i in range(C):
        c = coords[:, i:i+1] # [N, 1]
        freqs = c * bands.unsqueeze(0) * math.pi # [N, half_dim]
        pe.append(torch.sin(freqs))
        pe.append(torch.cos(freqs))
        
    # Scale down by 0.1 so it acts as a layout hint without destroying GraphMamba's semantic prior
    return torch.cat(pe, dim=-1)
