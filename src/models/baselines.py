from __future__ import annotations

import torch
from torch import nn

from src.data.factor_graph_batch import FactorGraphBatch
from src.models.decoders import FactorBinaryDecoder
from src.models.factor_message_passing import MeanFactorMessagePassing


class FactorOnlyMLP(nn.Module):
    def __init__(self, factor_feat_dim: int, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(factor_feat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: FactorGraphBatch) -> dict[str, torch.Tensor]:
        logits = self.net(batch.x_factor).squeeze(-1)
        return {"logits": logits, "factor_emb": batch.x_factor}


class MeanFactorGNN(nn.Module):
    def __init__(
        self,
        var_feat_dim: int,
        factor_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.var_proj = nn.Sequential(nn.Linear(var_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.factor_proj = nn.Sequential(
            nn.Linear(factor_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()
        )
        self.layers = nn.ModuleList([MeanFactorMessagePassing(hidden_dim, dropout) for _ in range(num_layers)])
        self.decoder = FactorBinaryDecoder(hidden_dim)

    def forward(self, batch: FactorGraphBatch) -> dict[str, torch.Tensor]:
        batch.validate()
        h_var = self.var_proj(batch.x_var)
        h_factor = self.factor_proj(batch.x_factor)
        for layer in self.layers:
            h_var, h_factor = layer(h_var, h_factor, batch.var_index, batch.factor_index)
        return {"var_emb": h_var, "factor_emb": h_factor, "logits": self.decoder(h_factor)}


class PairwiseTemporalBaseline(MeanFactorGNN):
    """Simple pairwise expansion baseline placeholder.

    The first milestone keeps the same forward path as `MeanFactorGNN`, which is a
    conservative non-attentive graph baseline. Full clique/star expansion for TGB
    belongs in the benchmark adapter where source/destination ids are explicit.
    """

    pass
