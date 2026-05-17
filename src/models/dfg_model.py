from __future__ import annotations

import math

import torch
from torch import nn

from src.data.factor_graph_batch import FactorGraphBatch
from src.models.decoders import FactorBinaryDecoder
from src.models.factor_message_passing import AttentiveFactorMessagePassing


class SinusoidalTimeEncoder(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        half = max(1, hidden_dim // 2)
        freq = torch.exp(torch.linspace(0, math.log(1000.0), half))
        self.register_buffer("freq", freq)
        self.proj = nn.Linear(half * 2, hidden_dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().view(-1, 1)
        angles = t * self.freq.view(1, -1)
        return self.proj(torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1))


class AttentiveDynamicFactorGNN(nn.Module):
    def __init__(
        self,
        var_feat_dim: int,
        factor_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_factor_types: int | None = None,
        use_time: bool = True,
    ):
        super().__init__()
        self.use_time = use_time
        self.var_proj = nn.Sequential(nn.Linear(var_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.factor_proj = nn.Sequential(
            nn.Linear(factor_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.type_emb = (
            nn.Embedding(num_factor_types, hidden_dim) if num_factor_types is not None else None
        )
        self.time_encoder = SinusoidalTimeEncoder(hidden_dim) if use_time else None
        self.layers = nn.ModuleList(
            [AttentiveFactorMessagePassing(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.decoder = FactorBinaryDecoder(hidden_dim)

    def forward(self, batch: FactorGraphBatch) -> dict[str, torch.Tensor]:
        batch.validate()
        h_var = self.var_proj(batch.x_var)
        h_factor = self.factor_proj(batch.x_factor)
        if self.type_emb is not None and batch.factor_type is not None:
            factor_type = batch.factor_type.clamp_min(0).clamp_max(self.type_emb.num_embeddings - 1)
            h_factor = h_factor + self.type_emb(factor_type)
        if self.time_encoder is not None and batch.factor_time is not None:
            h_factor = h_factor + self.time_encoder(batch.factor_time)
        for layer in self.layers:
            h_var, h_factor = layer(h_var, h_factor, batch.var_index, batch.factor_index)
        return {
            "var_emb": h_var,
            "factor_emb": h_factor,
            "logits": self.decoder(h_factor),
        }
