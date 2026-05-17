from __future__ import annotations

import math

import torch
from torch.utils.data import Dataset

from src.data.factor_graph_batch import FactorGraphBatch


class SyntheticDynamicFactorDataset(Dataset):
    """Synthetic higher-order dynamic factor prediction dataset.

    Each graph samples latent variable types, noisy variable features, temporal factors
    with arity 2..5, and binary labels from a type-compatibility plus time-phase rule.
    """

    def __init__(
        self,
        num_graphs: int = 1000,
        num_variables: int = 100,
        num_factors: int = 200,
        var_feat_dim: int = 16,
        factor_feat_dim: int = 8,
        num_types: int = 4,
        min_arity: int = 2,
        max_arity: int = 5,
        seed: int = 42,
    ):
        if min_arity < 1 or max_arity < min_arity:
            raise ValueError("arity bounds must satisfy 1 <= min_arity <= max_arity")
        if max_arity > num_variables:
            raise ValueError("max_arity cannot exceed num_variables")
        if var_feat_dim < num_types:
            raise ValueError("var_feat_dim must be >= num_types so latent types are observable with noise")
        if factor_feat_dim < 4:
            raise ValueError("factor_feat_dim must be at least 4")
        self.num_graphs = num_graphs
        self.num_variables = num_variables
        self.num_factors = num_factors
        self.var_feat_dim = var_feat_dim
        self.factor_feat_dim = factor_feat_dim
        self.num_types = num_types
        self.min_arity = min_arity
        self.max_arity = max_arity
        self.seed = seed

    def __len__(self) -> int:
        return self.num_graphs

    def __getitem__(self, idx: int) -> FactorGraphBatch:
        if idx < 0 or idx >= self.num_graphs:
            raise IndexError(idx)
        g = torch.Generator().manual_seed(self.seed + idx)

        hidden_types = torch.randint(self.num_types, (self.num_variables,), generator=g)
        x_var = torch.zeros(self.num_variables, self.var_feat_dim)
        x_var[:, : self.num_types] = torch.nn.functional.one_hot(hidden_types, self.num_types).float()
        if self.var_feat_dim > self.num_types:
            x_var[:, self.num_types :] = torch.randn(
                self.num_variables, self.var_feat_dim - self.num_types, generator=g
            ) * 0.25
        x_var = x_var + 0.08 * torch.randn(self.num_variables, self.var_feat_dim, generator=g)

        factor_type = torch.randint(self.num_types, (self.num_factors,), generator=g)
        factor_time = torch.rand(self.num_factors, generator=g)
        arities = torch.randint(
            self.min_arity, self.max_arity + 1, (self.num_factors,), generator=g
        )

        # Vectorized factor incidence: sample max_arity distinct variables per factor
        # via random top-k, then keep the requested arity for each factor. This avoids
        # expensive per-factor randperm loops in the training path.
        top_vars = torch.rand(
            self.num_factors, self.num_variables, generator=g
        ).topk(self.max_arity, dim=1).indices
        keep_mask = torch.arange(self.max_arity).view(1, -1) < arities.view(-1, 1)
        var_index = top_vars[keep_mask].long()
        factor_index = torch.arange(self.num_factors).repeat_interleave(arities).long()

        padded_types = hidden_types[top_vars]
        target_matches = (padded_types == factor_type.view(-1, 1)) & keep_mask
        target_count = target_matches.sum(dim=1)
        type_fraction = target_count.float() / arities.float()
        phase = torch.sin(2 * math.pi * factor_time + factor_type.float() * math.pi / self.num_types)
        active = phase > -0.15
        compatible = target_count >= torch.ceil(arities.float() / 2).long().clamp_min(1)
        type_sum = (padded_types * keep_mask.long()).sum(dim=1)
        parity_match = (type_sum % self.num_types) == factor_type
        labels = ((compatible & active) | (parity_match & (phase > 0.75))).float()

        x_factor = torch.zeros(self.num_factors, self.factor_feat_dim)
        cols = min(self.num_types, self.factor_feat_dim)
        x_factor[:, :cols] = torch.nn.functional.one_hot(factor_type, self.num_types).float()[:, :cols]
        if self.factor_feat_dim > cols:
            x_factor[:, cols] = factor_time
        if self.factor_feat_dim > cols + 1:
            x_factor[:, cols + 1] = torch.sin(2 * math.pi * factor_time)
        if self.factor_feat_dim > cols + 2:
            x_factor[:, cols + 2] = torch.cos(2 * math.pi * factor_time)
        if self.factor_feat_dim > cols + 3:
            x_factor[:, cols + 3] = arities.float() / self.max_arity
        if self.factor_feat_dim > cols + 4:
            x_factor[:, cols + 4 :] = torch.randn(
                self.num_factors, self.factor_feat_dim - (cols + 4), generator=g
            ) * 0.2
        x_factor = x_factor + 0.05 * torch.randn(self.num_factors, self.factor_feat_dim, generator=g)

        return FactorGraphBatch(
            x_var=x_var.float(),
            x_factor=x_factor.float(),
            var_index=var_index,
            factor_index=factor_index,
            factor_time=factor_time.float(),
            factor_type=factor_type.long(),
            y=labels.float(),
            metadata={"hidden_types": hidden_types, "type_fraction": type_fraction},
        ).validate()
