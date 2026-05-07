"""
Score Network for fSGM on S2
==============================
MLP score network s_theta(t, x) with tangent-space projection.

Architecture:
  - Sinusoidal time embedding (dim=64)
  - MLP: [3 + 64] -> 256 -> 256 -> 256 -> 256 -> 3 with SiLU + skip connections
  - Output projection: s_theta(t,x) = P_x(s_hat(t,x))

The tangent-space projection enforces s_theta(t,x) in T_x S2.
"""

import torch
import torch.nn as nn
import math
from geometry import project_tangent


class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional encoding for time, following DDPM convention."""
    
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        """
        Args:
            t: (B,) time values in [0, T]
        Returns:
            (B, dim) embedding
        """
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000.0) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=t.dtype) * -emb)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)  # (B, half_dim)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)  # (B, dim)
        return emb


class ResidualBlock(nn.Module):
    """MLP block with skip connection and SiLU activation."""
    
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.act = nn.SiLU()
    
    def forward(self, x):
        return self.act(x + self.net(x))


class ScoreNetwork(nn.Module):
    """
    Score network on S2.
    
    Takes (t, x) where x is on S2, outputs s_theta(t, x) in T_x S2.
    The tangent-space constraint is enforced by projecting the raw
    output via P_x.
    """
    
    def __init__(self, hidden_dim=256, n_layers=4, time_dim=64):
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)
        
        # Input projection: 3 (coordinates on S2) + time_dim
        self.input_proj = nn.Linear(3 + time_dim, hidden_dim)
        self.input_act = nn.SiLU()
        
        # Residual blocks
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(n_layers)
        ])
        
        # Output projection to R^3 (before tangent-space projection)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )
        
        # Initialize output layer to near-zero for stable training start
        nn.init.zeros_(self.output_proj[-1].weight)
        nn.init.zeros_(self.output_proj[-1].bias)
    
    def forward(self, t, x):
        """
        Args:
            t: (B,) time values
            x: (B, 3) points on S2
        Returns:
            (B, 3) score vectors in T_x S2
        """
        # Time embedding
        t_emb = self.time_embed(t)  # (B, time_dim)
        
        # Concatenate and process
        h = torch.cat([x, t_emb], dim=-1)  # (B, 3 + time_dim)
        h = self.input_act(self.input_proj(h))  # (B, hidden_dim)
        
        for block in self.blocks:
            h = block(h)
        
        # Raw output in R^3
        s_hat = self.output_proj(h)  # (B, 3)
        
        # Project onto tangent space: s_theta(t, x) = P_x(s_hat)
        s = project_tangent(x, s_hat)
        
        return s
