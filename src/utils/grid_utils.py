import torch
import torch.nn.functional as F

def make_base_grid(H, W, device):
    # Normalized coordinates for grid_sample: [-1, 1]
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing='ij'
    )
    return torch.stack((xs, ys), dim=-1)   # H, W, 2