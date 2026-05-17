from __future__ import annotations

import torch
from torch import nn


class FactorBinaryDecoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_factor: torch.Tensor) -> torch.Tensor:
        return self.mlp(h_factor).squeeze(-1)


class LinkPredictionDecoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, h_src: torch.Tensor, h_factor: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([h_src, h_factor, h_dst, h_src * h_dst], dim=-1)).squeeze(-1)
