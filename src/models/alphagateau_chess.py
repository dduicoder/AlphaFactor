from __future__ import annotations

import torch
from torch import nn

from src.data.factor_graph_batch import FactorGraphBatch
from src.models.attention import grouped_softmax, scatter_sum
from src.models.chess_fgnn import AttentionPool


class GateauLayer(nn.Module):
    """Sparse PyTorch GATEAU layer for chess move-edge graphs.

    AlphaGATEAU treats legal moves as directed graph edges. This layer updates
    each move/edge feature from source square, previous edge state, and target
    square, then uses the edge state as the attention logit for receiver-square
    aggregation. The policy head consumes edge features, matching AlphaGATEAU's
    edge-policy design.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1, mix_edge_node: bool = True):
        super().__init__()
        self.mix_edge_node = mix_edge_node
        self.edge_from_src = nn.Linear(hidden_dim, hidden_dim)
        self.edge_from_edge = nn.Linear(hidden_dim, hidden_dim)
        self.edge_from_dst = nn.Linear(hidden_dim, hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.msg_src = nn.Linear(hidden_dim, hidden_dim)
        self.msg_edge = nn.Linear(hidden_dim, hidden_dim)
        self.node_self = nn.Linear(hidden_dim, hidden_dim)
        self.node_out = nn.Linear(hidden_dim, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.edge_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.edge_ffn_norm = nn.LayerNorm(hidden_dim)
        self.node_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.node_ffn_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_node: torch.Tensor,
        h_edge: torch.Tensor,
        src_square: torch.LongTensor,
        dst_square: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h_edge.numel() == 0:
            return h_node, h_edge
        updated_edge = self.edge_norm(
            self.edge_from_src(h_node[src_square])
            + self.edge_from_edge(h_edge)
            + self.edge_from_dst(h_node[dst_square])
        )
        updated_edge = torch.nn.functional.leaky_relu(updated_edge, negative_slope=0.2)
        h_edge = self.edge_ffn_norm(updated_edge + self.dropout(self.edge_ffn(updated_edge)))

        attn = grouped_softmax(
            torch.nn.functional.leaky_relu(self.attn_score(h_edge).squeeze(-1), negative_slope=0.2),
            dst_square,
        )
        message = self.msg_src(h_node[src_square])
        if self.mix_edge_node:
            message = message + self.msg_edge(h_edge)
        node_msg = scatter_sum(attn.unsqueeze(-1) * message, dst_square, h_node.shape[0])
        h_node = self.node_norm(self.node_self(h_node) + self.dropout(self.node_out(node_msg)))
        h_node = self.node_ffn_norm(h_node + self.dropout(self.node_ffn(h_node)))
        return h_node, h_edge


class AlphaGateauChess(nn.Module):
    """Concrete AlphaGATEAU-style policy/value network for our chess graphs."""

    def __init__(
        self,
        square_feat_dim: int,
        move_feat_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 5,
        dropout: float = 0.1,
        num_factor_types: int | None = None,
        mix_edge_node: bool = True,
    ):
        super().__init__()
        self.square_feat_dim = square_feat_dim
        self.move_feat_dim = move_feat_dim
        self.var_proj = nn.Sequential(nn.Linear(square_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.edge_proj = nn.Sequential(nn.Linear(move_feat_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.type_emb = nn.Embedding(num_factor_types, hidden_dim) if num_factor_types is not None else None
        self.layers = nn.ModuleList([GateauLayer(hidden_dim, dropout, mix_edge_node) for _ in range(num_layers)])
        self.policy_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.value_pool = AttentionPool(hidden_dim)
        self.value_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1), nn.Tanh())

    @staticmethod
    def _source_destination(batch: FactorGraphBatch) -> tuple[torch.LongTensor, torch.LongTensor]:
        if batch.edge_attr is None or batch.edge_attr.shape[1] < 2:
            raise ValueError("AlphaGateauChess requires edge_attr role bits for source/destination")
        src_mask = batch.edge_attr[:, 0] > 0.5
        dst_mask = batch.edge_attr[:, 1] > 0.5
        if int(src_mask.sum()) != batch.num_factors or int(dst_mask.sum()) != batch.num_factors:
            raise ValueError("AlphaGateauChess expects exactly one source and one destination incidence per move factor")
        src = torch.empty(batch.num_factors, dtype=torch.long, device=batch.var_index.device)
        dst = torch.empty(batch.num_factors, dtype=torch.long, device=batch.var_index.device)
        src[batch.factor_index[src_mask]] = batch.var_index[src_mask]
        dst[batch.factor_index[dst_mask]] = batch.var_index[dst_mask]
        return src, dst

    def forward(self, batch: FactorGraphBatch) -> dict[str, torch.Tensor]:
        batch.validate()
        src_square, dst_square = self._source_destination(batch)
        h_node = self.var_proj(batch.x_var)
        h_edge = self.edge_proj(batch.x_factor)
        if self.type_emb is not None and batch.factor_type is not None and batch.factor_type.numel():
            factor_type = batch.factor_type.clamp_min(0).clamp_max(self.type_emb.num_embeddings - 1)
            h_edge = h_edge + self.type_emb(factor_type)
        for layer in self.layers:
            h_node, h_edge = layer(h_node, h_edge, src_square, dst_square)

        num_graphs = int(batch.metadata.get("num_graphs", 1)) if batch.metadata else 1
        if batch.metadata and "num_variables_per_graph" in batch.metadata:
            counts = torch.tensor(batch.metadata["num_variables_per_graph"], dtype=torch.long, device=h_node.device)
            node_graph_id = torch.repeat_interleave(torch.arange(num_graphs, device=h_node.device), counts)
        else:
            node_graph_id = torch.zeros(h_node.shape[0], dtype=torch.long, device=h_node.device)
        graph_emb = self.value_pool(h_node, node_graph_id, num_graphs)
        return {
            "var_emb": h_node,
            "factor_emb": h_edge,
            "policy_logits": self.policy_head(h_edge).squeeze(-1),
            "value": self.value_head(graph_emb).squeeze(-1),
        }
