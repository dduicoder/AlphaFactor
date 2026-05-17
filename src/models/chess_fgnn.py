from __future__ import annotations

import math

import torch
from torch import nn

from src.data.factor_graph_batch import FactorGraphBatch
from src.models.attention import grouped_softmax, scatter_sum


class GateauFGNNLayer(nn.Module):
    """Edge-featured FGNN layer for move-factor graphs.

    This combines the two paper ideas used by the chess bot:
    - AlphaGATEAU: incidence edge states are updated from source square,
      move-factor, and prior edge features, then used as attention logits.
    - FGNN: each layer has a variable-to-factor pass followed by a
      factor-to-variable pass on the bipartite factor graph.
    """

    def __init__(self, hidden_dim: int, edge_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.edge_from_var = nn.Linear(hidden_dim, hidden_dim)
        self.edge_from_factor = nn.Linear(hidden_dim, hidden_dim)
        self.edge_from_attr = nn.Linear(edge_dim, hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)

        self.vf_score = nn.Linear(hidden_dim, num_heads)
        self.vf_msg_var = nn.Linear(hidden_dim, hidden_dim)
        self.vf_msg_edge = nn.Linear(hidden_dim, hidden_dim)
        self.vf_out = nn.Linear(hidden_dim, hidden_dim)

        self.fv_score = nn.Linear(hidden_dim, num_heads)
        self.fv_msg_factor = nn.Linear(hidden_dim, hidden_dim)
        self.fv_msg_edge = nn.Linear(hidden_dim, hidden_dim)
        self.fv_out = nn.Linear(hidden_dim, hidden_dim)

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
        self.norm_factor_msg = nn.LayerNorm(hidden_dim)
        self.norm_factor_ffn = nn.LayerNorm(hidden_dim)
        self.norm_var_msg = nn.LayerNorm(hidden_dim)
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
        edge_attr: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if var_index.numel() == 0:
            return h_var, h_factor
        if edge_attr is None:
            edge_attr = h_var.new_zeros((var_index.numel(), self.edge_dim))

        h_edge = self.edge_norm(
            self.edge_from_var(h_var[var_index])
            + self.edge_from_factor(h_factor[factor_index])
            + self.edge_from_attr(edge_attr)
        )
        h_edge = torch.nn.functional.leaky_relu(h_edge, negative_slope=0.2)

        vf_alpha = grouped_softmax(self.vf_score(h_edge), factor_index).unsqueeze(-1)
        vf_msg = self._heads(self.vf_msg_var(h_var)[var_index] + self.vf_msg_edge(h_edge))
        msg_factor = scatter_sum(vf_alpha * vf_msg, factor_index, h_factor.shape[0]).reshape(
            h_factor.shape[0], self.hidden_dim
        )
        h_factor = self.norm_factor_msg(h_factor + self.dropout(self.vf_out(msg_factor)))
        h_factor = self.norm_factor_ffn(h_factor + self.dropout(self.factor_ffn(h_factor)))

        # Re-score after factor update, matching the FGNN variable-to-factor then
        # factor-to-variable sequencing.
        fv_edge = self.edge_norm(
            self.edge_from_var(h_var[var_index])
            + self.edge_from_factor(h_factor[factor_index])
            + self.edge_from_attr(edge_attr)
        )
        fv_edge = torch.nn.functional.leaky_relu(fv_edge, negative_slope=0.2)
        fv_alpha = grouped_softmax(self.fv_score(fv_edge), var_index).unsqueeze(-1)
        fv_msg = self._heads(self.fv_msg_factor(h_factor)[factor_index] + self.fv_msg_edge(fv_edge))
        msg_var = scatter_sum(fv_alpha * fv_msg, var_index, h_var.shape[0]).reshape(
            h_var.shape[0], self.hidden_dim
        )
        h_var = self.norm_var_msg(h_var + self.dropout(self.fv_out(msg_var)))
        h_var = self.norm_var_ffn(h_var + self.dropout(self.var_ffn(h_var)))
        return h_var, h_factor


class LowRankSumProductFGNNLayer(nn.Module):
    """Neuralized low-rank Sum-Product LBP layer for sparse factor graphs.

    The FGNN paper derives factor-to-variable messages by representing a
    higher-order potential as a mixture of rank-1 tensors.  In that form, each
    incidence edge contributes a rank-vector and a factor aggregates its
    incident rank-vectors with a Hadamard product.  This layer implements the
    same inductive bias in log-space for stability:

        product_j positive_rank_msg_j == exp(sum_j log positive_rank_msg_j)

    We keep node-level embeddings, rather than explicit directed BP messages, so
    this remains a practical neural FGNN module; unlike `GateauFGNNLayer`, its
    aggregation bottleneck is an explicit low-rank product rather than attention.
    """

    def __init__(self, hidden_dim: int, edge_dim: int, rank_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.rank_dim = rank_dim
        edge_input_dim = hidden_dim * 2 + edge_dim

        self.vf_rank = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank_dim),
        )
        self.vf_gate = nn.Linear(edge_input_dim, rank_dim)
        self.vf_out = nn.Linear(rank_dim, hidden_dim)

        self.fv_rank = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, rank_dim),
        )
        self.fv_gate = nn.Linear(edge_input_dim, rank_dim)
        self.fv_out = nn.Linear(rank_dim, hidden_dim)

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
        self.norm_factor_msg = nn.LayerNorm(hidden_dim)
        self.norm_factor_ffn = nn.LayerNorm(hidden_dim)
        self.norm_var_msg = nn.LayerNorm(hidden_dim)
        self.norm_var_ffn = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _positive_rank(logits: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(logits) + 1e-4

    def _product_aggregate(
        self,
        rank_logits: torch.Tensor,
        gate_logits: torch.Tensor,
        group_index: torch.LongTensor,
        num_groups: int,
    ) -> torch.Tensor:
        # Positive rank messages keep the Sum-Product interpretation.  Gates
        # let the layer suppress irrelevant incidence edges without abandoning
        # the low-rank product bottleneck.
        positive = self._positive_rank(rank_logits)
        log_msg = torch.log(positive) * torch.sigmoid(gate_logits)
        log_product = scatter_sum(log_msg, group_index, num_groups)
        # Normalize by degree to avoid numerical blow-up on high-arity tactical
        # factors while preserving product-style interaction structure.
        ones = torch.ones((group_index.numel(), 1), dtype=log_msg.dtype, device=log_msg.device)
        degree = scatter_sum(ones, group_index, num_groups).clamp_min(1.0)
        log_product = (log_product / degree).clamp(min=-8.0, max=8.0)
        return torch.exp(log_product)

    def forward(
        self,
        h_var: torch.Tensor,
        h_factor: torch.Tensor,
        var_index: torch.LongTensor,
        factor_index: torch.LongTensor,
        edge_attr: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if var_index.numel() == 0:
            return h_var, h_factor
        if edge_attr is None:
            edge_attr = h_var.new_zeros((var_index.numel(), self.edge_dim))

        edge_input = torch.cat([h_var[var_index], h_factor[factor_index], edge_attr], dim=-1)
        factor_rank = self._product_aggregate(
            self.vf_rank(edge_input),
            self.vf_gate(edge_input),
            factor_index,
            h_factor.shape[0],
        )
        h_factor = self.norm_factor_msg(h_factor + self.dropout(self.vf_out(factor_rank)))
        h_factor = self.norm_factor_ffn(h_factor + self.dropout(self.factor_ffn(h_factor)))

        updated_edge_input = torch.cat([h_var[var_index], h_factor[factor_index], edge_attr], dim=-1)
        var_rank = self._product_aggregate(
            self.fv_rank(updated_edge_input),
            self.fv_gate(updated_edge_input),
            var_index,
            h_var.shape[0],
        )
        h_var = self.norm_var_msg(h_var + self.dropout(self.fv_out(var_rank)))
        h_var = self.norm_var_ffn(h_var + self.dropout(self.var_ffn(h_var)))
        return h_var, h_factor


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, group_id: torch.LongTensor, num_groups: int) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros((num_groups, x.shape[-1]))
        alpha = grouped_softmax(torch.nn.functional.leaky_relu(self.score(x).squeeze(-1)), group_id)
        return scatter_sum(alpha.unsqueeze(-1) * x, group_id, num_groups)


class ChessFGNN(nn.Module):
    """Policy/value chess network over legal-move factor graphs."""

    def __init__(
        self,
        square_feat_dim: int,
        move_feat_dim: int,
        edge_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_factor_types: int | None = None,
    ):
        super().__init__()
        self.square_feat_dim = square_feat_dim
        self.move_feat_dim = move_feat_dim
        self.edge_feat_dim = edge_feat_dim
        self.var_proj = nn.Sequential(nn.Linear(square_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.factor_proj = nn.Sequential(nn.Linear(move_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.type_emb = nn.Embedding(num_factor_types, hidden_dim) if num_factor_types is not None else None
        self.layers = nn.ModuleList(
            [GateauFGNNLayer(hidden_dim, edge_feat_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.policy_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.value_pool = AttentionPool(hidden_dim)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh(),
        )

    def forward(self, batch: FactorGraphBatch) -> dict[str, torch.Tensor]:
        batch.validate()
        h_var = self.var_proj(batch.x_var)
        h_factor = self.factor_proj(batch.x_factor)
        if self.type_emb is not None and batch.factor_type is not None and batch.factor_type.numel():
            factor_type = batch.factor_type.clamp_min(0).clamp_max(self.type_emb.num_embeddings - 1)
            h_factor = h_factor + self.type_emb(factor_type)
        for layer in self.layers:
            h_var, h_factor = layer(
                h_var,
                h_factor,
                batch.var_index,
                batch.factor_index,
                batch.edge_attr,
            )

        num_graphs = 1
        if batch.metadata and "num_graphs" in batch.metadata:
            num_graphs = int(batch.metadata["num_graphs"])
        if batch.metadata and "num_variables_per_graph" in batch.metadata:
            counts = torch.tensor(batch.metadata["num_variables_per_graph"], dtype=torch.long, device=h_var.device)
            var_graph_id = torch.repeat_interleave(torch.arange(num_graphs, device=h_var.device), counts)
        else:
            var_graph_id = torch.zeros(h_var.shape[0], dtype=torch.long, device=h_var.device)

        graph_emb = self.value_pool(h_var, var_graph_id, num_graphs)
        return {
            "var_emb": h_var,
            "factor_emb": h_factor,
            "policy_logits": self.policy_head(h_factor).squeeze(-1),
            "value": self.value_head(graph_emb).squeeze(-1),
        }


class LowRankSumProductChessFGNN(ChessFGNN):
    """Chess policy/value network using low-rank product FGNN layers."""

    def __init__(
        self,
        square_feat_dim: int,
        move_feat_dim: int,
        edge_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 6,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_factor_types: int | None = None,
        rank_dim: int | None = None,
    ):
        super().__init__(
            square_feat_dim=square_feat_dim,
            move_feat_dim=move_feat_dim,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=hidden_dim,
            num_layers=0,
            num_heads=num_heads,
            dropout=dropout,
            num_factor_types=num_factor_types,
        )
        del num_heads  # kept for config/checkpoint compatibility
        self.rank_dim = int(rank_dim or hidden_dim)
        self.layers = nn.ModuleList(
            [LowRankSumProductFGNNLayer(hidden_dim, edge_feat_dim, self.rank_dim, dropout) for _ in range(num_layers)]
        )


def chess_policy_value_loss(
    out: dict[str, torch.Tensor],
    batch: FactorGraphBatch,
    value_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Graph-level legal-move cross entropy plus optional value regression."""

    if batch.metadata is None:
        raise ValueError("chess batches require metadata")
    has_hard_targets = "target_factor_index" in batch.metadata
    has_soft_targets = "policy_target" in batch.metadata
    if not has_hard_targets and not has_soft_targets:
        raise ValueError("chess batches require metadata['target_factor_index'] or metadata['policy_target']")
    targets = batch.metadata["target_factor_index"].to(out["policy_logits"].device) if has_hard_targets else None
    policy_targets = batch.metadata["policy_target"].to(out["policy_logits"].device) if has_soft_targets else None
    graph_id = batch.metadata["graph_id"].to(out["policy_logits"].device)
    losses = []
    correct = 0
    num_graphs = int(batch.metadata.get("num_graphs", len(targets) if targets is not None else int(graph_id.max()) + 1))
    for graph_idx in range(num_graphs):
        mask = graph_id == graph_idx
        logits = out["policy_logits"][mask]
        if logits.numel() == 0:
            continue
        if has_soft_targets:
            assert policy_targets is not None
            soft_target = policy_targets[mask]
            total = soft_target.sum()
            if float(total.detach().cpu()) <= 0.0:
                continue
            soft_target = soft_target / total
            losses.append(-(soft_target * torch.nn.functional.log_softmax(logits, dim=0)).sum())
            correct += int(torch.argmax(logits).item() == int(torch.argmax(soft_target).item()))
        else:
            assert targets is not None
            target = targets[graph_idx]
            factor_indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            local_target = torch.nonzero(factor_indices == target, as_tuple=False).squeeze(-1)
            if local_target.numel() != 1:
                continue
            local_target = local_target[:1]
            losses.append(torch.nn.functional.cross_entropy(logits.view(1, -1), local_target))
            correct += int(torch.argmax(logits).item() == int(local_target.item()))
    if not losses:
        raise ValueError("no non-terminal chess positions in batch")
    policy_loss = torch.stack(losses).mean()
    loss = policy_loss
    metrics = {
        "policy_loss": float(policy_loss.detach().cpu()),
        "policy_accuracy": correct / len(losses),
    }
    if batch.metadata is not None and "value" in batch.metadata:
        value_target = batch.metadata["value"].to(out["value"].device)
        value_loss = torch.nn.functional.mse_loss(out["value"], value_target)
        loss = loss + value_weight * value_loss
        metrics["value_loss"] = float(value_loss.detach().cpu())
    metrics["loss"] = float(loss.detach().cpu())
    return loss, metrics
