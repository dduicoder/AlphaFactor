from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch


@dataclass
class FactorGraphBatch:
    """Sparse batch of variable nodes, factor nodes, and incidence edges."""

    x_var: torch.Tensor
    x_factor: torch.Tensor
    var_index: torch.LongTensor
    factor_index: torch.LongTensor
    edge_attr: Optional[torch.Tensor] = None
    factor_time: Optional[torch.Tensor] = None
    factor_type: Optional[torch.LongTensor] = None
    y: Optional[torch.Tensor] = None
    metadata: Optional[Dict[str, Any]] = None

    def to(self, device: torch.device | str) -> "FactorGraphBatch":
        def move_metadata(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.to(device)
            if isinstance(value, dict):
                return {k: move_metadata(v) for k, v in value.items()}
            if isinstance(value, list):
                return [move_metadata(v) for v in value]
            if isinstance(value, tuple):
                return tuple(move_metadata(v) for v in value)
            return value

        return FactorGraphBatch(
            x_var=self.x_var.to(device),
            x_factor=self.x_factor.to(device),
            var_index=self.var_index.to(device),
            factor_index=self.factor_index.to(device),
            edge_attr=None if self.edge_attr is None else self.edge_attr.to(device),
            factor_time=None if self.factor_time is None else self.factor_time.to(device),
            factor_type=None if self.factor_type is None else self.factor_type.to(device),
            y=None if self.y is None else self.y.to(device),
            metadata=None if self.metadata is None else move_metadata(self.metadata),
        )

    @property
    def num_variables(self) -> int:
        return int(self.x_var.shape[0])

    @property
    def num_factors(self) -> int:
        return int(self.x_factor.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.var_index.numel())

    def validate(self) -> "FactorGraphBatch":
        if self.x_var.ndim != 2:
            raise ValueError(f"x_var must be 2D, got shape {tuple(self.x_var.shape)}")
        if self.x_factor.ndim != 2:
            raise ValueError(f"x_factor must be 2D, got shape {tuple(self.x_factor.shape)}")
        if self.var_index.ndim != 1:
            raise ValueError("var_index must be 1D")
        if self.factor_index.ndim != 1:
            raise ValueError("factor_index must be 1D")
        if self.var_index.shape != self.factor_index.shape:
            raise ValueError("var_index and factor_index must have identical shapes")
        if self.var_index.dtype != torch.long or self.factor_index.dtype != torch.long:
            raise ValueError("var_index and factor_index must be torch.long tensors")
        if self.edge_attr is not None:
            if self.edge_attr.ndim != 2:
                raise ValueError("edge_attr must be 2D")
            if self.edge_attr.shape[0] != self.num_edges:
                raise ValueError("edge_attr must have one feature row per incidence edge")
        if self.num_edges:
            if int(self.var_index.min()) < 0 or int(self.factor_index.min()) < 0:
                raise ValueError("incidence indices must be non-negative")
            if int(self.var_index.max()) >= self.num_variables:
                raise ValueError("var_index contains an out-of-range variable id")
            if int(self.factor_index.max()) >= self.num_factors:
                raise ValueError("factor_index contains an out-of-range factor id")
        if self.factor_time is not None and self.factor_time.shape[0] != self.num_factors:
            raise ValueError("factor_time must have one value per factor")
        if self.factor_type is not None:
            if self.factor_type.shape[0] != self.num_factors:
                raise ValueError("factor_type must have one value per factor")
            if self.factor_type.dtype != torch.long:
                raise ValueError("factor_type must be a torch.long tensor")
        if self.y is not None and self.y.shape[0] != self.num_factors:
            raise ValueError("y must have one label per factor")
        return self


def _cat_optional(tensors: list[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    if all(t is None for t in tensors):
        return None
    if any(t is None for t in tensors):
        raise ValueError("cannot collate when an optional field is missing from only some graphs")
    return torch.cat([t for t in tensors if t is not None], dim=0)


def collate_factor_graphs(graphs: list[FactorGraphBatch]) -> FactorGraphBatch:
    """Concatenate factor graphs, offsetting variable/factor incidence ids."""

    if not graphs:
        raise ValueError("collate_factor_graphs requires at least one graph")

    x_vars: list[torch.Tensor] = []
    x_factors: list[torch.Tensor] = []
    var_indices: list[torch.Tensor] = []
    factor_indices: list[torch.Tensor] = []
    factor_times: list[Optional[torch.Tensor]] = []
    factor_types: list[Optional[torch.Tensor]] = []
    edge_attrs: list[Optional[torch.Tensor]] = []
    ys: list[Optional[torch.Tensor]] = []
    graph_id_parts: list[torch.Tensor] = []
    target_factor_indices: list[int] = []
    policy_targets: list[torch.Tensor] = []
    value_targets: list[float] = []
    legal_uci: list[list[str]] = []

    var_offset = 0
    factor_offset = 0
    for graph_id, graph in enumerate(graphs):
        graph.validate()
        x_vars.append(graph.x_var)
        x_factors.append(graph.x_factor)
        var_indices.append(graph.var_index + var_offset)
        factor_indices.append(graph.factor_index + factor_offset)
        edge_attrs.append(graph.edge_attr)
        factor_times.append(graph.factor_time)
        factor_types.append(graph.factor_type)
        ys.append(graph.y)
        graph_id_parts.append(torch.full((graph.num_factors,), graph_id, dtype=torch.long))
        graph_metadata = graph.metadata or {}
        if "target_factor_index" in graph_metadata:
            target_factor_indices.append(int(graph_metadata["target_factor_index"]) + factor_offset)
        if "policy_target" in graph_metadata:
            target = graph_metadata["policy_target"]
            if not isinstance(target, torch.Tensor):
                target = torch.tensor(target, dtype=torch.float)
            if target.shape != (graph.num_factors,):
                raise ValueError("policy_target must have one probability per factor")
            policy_targets.append(target.float())
        if "value" in graph_metadata:
            value_targets.append(float(graph_metadata["value"]))
        if "legal_uci" in graph_metadata:
            legal_uci.append(list(graph_metadata["legal_uci"]))
        var_offset += graph.num_variables
        factor_offset += graph.num_factors

    metadata = {
        "num_graphs": len(graphs),
        "graph_id": torch.cat(graph_id_parts, dim=0),
        "num_variables_per_graph": [g.num_variables for g in graphs],
        "num_factors_per_graph": [g.num_factors for g in graphs],
    }
    if target_factor_indices:
        if len(target_factor_indices) != len(graphs):
            raise ValueError("target_factor_index must be present for every graph or none")
        metadata["target_factor_index"] = torch.tensor(target_factor_indices, dtype=torch.long)
    if policy_targets:
        if len(policy_targets) != len(graphs):
            raise ValueError("policy_target must be present for every graph or none")
        metadata["policy_target"] = torch.cat(policy_targets, dim=0)
    if value_targets:
        if len(value_targets) != len(graphs):
            raise ValueError("value must be present for every graph or none")
        metadata["value"] = torch.tensor(value_targets, dtype=torch.float)
    if legal_uci:
        if len(legal_uci) != len(graphs):
            raise ValueError("legal_uci must be present for every graph or none")
        metadata["legal_uci"] = legal_uci

    return FactorGraphBatch(
        x_var=torch.cat(x_vars, dim=0),
        x_factor=torch.cat(x_factors, dim=0),
        var_index=torch.cat(var_indices, dim=0),
        factor_index=torch.cat(factor_indices, dim=0),
        edge_attr=_cat_optional(edge_attrs),
        factor_time=_cat_optional(factor_times),
        factor_type=_cat_optional(factor_types),
        y=_cat_optional(ys),
        metadata=metadata,
    ).validate()
