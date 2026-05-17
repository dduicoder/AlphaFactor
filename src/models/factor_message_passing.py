from __future__ import annotations

import math

import torch
from torch import nn

from src.models.attention import grouped_softmax, scatter_sum


class AttentiveFactorMessagePassing(nn.Module):
    """One bidirectional sparse attention layer on variable-factor incidence edges."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_factor = nn.Linear(hidden_dim, hidden_dim)
        self.k_var = nn.Linear(hidden_dim, hidden_dim)
        self.v_var = nn.Linear(hidden_dim, hidden_dim)
        self.out_factor = nn.Linear(hidden_dim, hidden_dim)

        self.q_var = nn.Linear(hidden_dim, hidden_dim)
        self.k_factor = nn.Linear(hidden_dim, hidden_dim)
        self.v_factor = nn.Linear(hidden_dim, hidden_dim)
        self.out_var = nn.Linear(hidden_dim, hidden_dim)

        self.factor_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.var_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm_factor_attn = nn.LayerNorm(hidden_dim)
        self.norm_factor_ffn = nn.LayerNorm(hidden_dim)
        self.norm_var_attn = nn.LayerNorm(hidden_dim)
        self.norm_var_ffn = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], self.num_heads, self.head_dim)

    def forward(
        self,
        h_var: torch.Tensor,
        h_factor: torch.Tensor,
        var_index: torch.LongTensor,
        factor_index: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if var_index.numel() == 0:
            return h_var, h_factor

        q_f = self._heads(self.q_factor(h_factor))[factor_index]
        k_v = self._heads(self.k_var(h_var))[var_index]
        v_v = self._heads(self.v_var(h_var))[var_index]
        score_vf = (q_f * k_v).sum(dim=-1) / math.sqrt(self.head_dim)
        alpha = grouped_softmax(score_vf, factor_index).unsqueeze(-1)
        msg_factor = scatter_sum(alpha * v_v, factor_index, h_factor.shape[0]).reshape(
            h_factor.shape[0], self.hidden_dim
        )
        h_factor = self.norm_factor_attn(h_factor + self.dropout(self.out_factor(msg_factor)))
        h_factor = self.norm_factor_ffn(h_factor + self.dropout(self.factor_ffn(h_factor)))

        q_v = self._heads(self.q_var(h_var))[var_index]
        k_f = self._heads(self.k_factor(h_factor))[factor_index]
        v_f = self._heads(self.v_factor(h_factor))[factor_index]
        score_fv = (q_v * k_f).sum(dim=-1) / math.sqrt(self.head_dim)
        beta = grouped_softmax(score_fv, var_index).unsqueeze(-1)
        msg_var = scatter_sum(beta * v_f, var_index, h_var.shape[0]).reshape(
            h_var.shape[0], self.hidden_dim
        )
        h_var = self.norm_var_attn(h_var + self.dropout(self.out_var(msg_var)))
        h_var = self.norm_var_ffn(h_var + self.dropout(self.var_ffn(h_var)))
        return h_var, h_factor


class MeanFactorMessagePassing(nn.Module):
    """Bidirectional mean-aggregation ablation for the same factor graph."""

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.factor_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.var_mlp = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.factor_norm = nn.LayerNorm(hidden_dim)
        self.var_norm = nn.LayerNorm(hidden_dim)

    def forward(self, h_var, h_factor, var_index, factor_index):
        ones = torch.ones(var_index.numel(), 1, device=h_var.device, dtype=h_var.dtype)
        factor_degree = scatter_sum(ones, factor_index, h_factor.shape[0]).clamp_min(1.0)
        msg_factor = scatter_sum(h_var[var_index], factor_index, h_factor.shape[0]) / factor_degree
        h_factor = self.factor_norm(h_factor + self.factor_mlp(msg_factor))

        var_degree = scatter_sum(ones, var_index, h_var.shape[0]).clamp_min(1.0)
        msg_var = scatter_sum(h_factor[factor_index], var_index, h_var.shape[0]) / var_degree
        h_var = self.var_norm(h_var + self.var_mlp(msg_var))
        return h_var, h_factor
