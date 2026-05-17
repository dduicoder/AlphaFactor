from __future__ import annotations

import torch

from src.data.factor_graph_batch import FactorGraphBatch


def temporal_edges_to_factor_graph(
    src: torch.LongTensor,
    dst: torch.LongTensor,
    timestamp: torch.Tensor,
    edge_features: torch.Tensor | None = None,
    edge_type: torch.LongTensor | None = None,
) -> tuple[FactorGraphBatch, torch.LongTensor, torch.LongTensor]:
    """Convert a batch of pairwise temporal edges into event-factor graph form.

    Returns the factor graph plus local source/destination variable ids for each
    event. It intentionally does not import TGB so synthetic tests stay lightweight.
    """

    nodes, inverse = torch.unique(torch.cat([src, dst]), sorted=True, return_inverse=True)
    local_src = inverse[: src.numel()]
    local_dst = inverse[src.numel() :]
    num_events = src.numel()
    x_var = torch.zeros(nodes.numel(), 1)
    if edge_features is None:
        edge_features = timestamp.float().view(-1, 1)
    x_factor = edge_features.float()
    var_index = torch.stack([local_src, local_dst], dim=1).reshape(-1).long()
    factor_index = torch.arange(num_events).repeat_interleave(2).long()
    batch = FactorGraphBatch(
        x_var=x_var,
        x_factor=x_factor,
        var_index=var_index,
        factor_index=factor_index,
        factor_time=timestamp.float(),
        factor_type=edge_type.long() if edge_type is not None else None,
        metadata={"global_node_ids": nodes},
    ).validate()
    return batch, local_src.long(), local_dst.long()
