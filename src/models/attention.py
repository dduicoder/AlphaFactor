from __future__ import annotations

import torch


def grouped_softmax(scores: torch.Tensor, group_index: torch.LongTensor) -> torch.Tensor:
    """Softmax over entries that share the same group id.

    `scores` may have shape [num_edges] or [num_edges, ...]. The first dimension is
    grouped by `group_index`; all trailing dimensions are normalized independently.
    """

    if scores.shape[0] != group_index.shape[0]:
        raise ValueError("scores and group_index must agree on their first dimension")
    if group_index.ndim != 1 or group_index.dtype != torch.long:
        raise ValueError("group_index must be a 1D torch.long tensor")
    if scores.numel() == 0:
        return torch.empty_like(scores)
    if int(group_index.min()) < 0:
        raise ValueError("group_index must be non-negative")

    dim_size = int(group_index.max()) + 1
    trailing_shape = scores.shape[1:]

    try:
        max_per_group = torch.full(
            (dim_size, *trailing_shape),
            -torch.inf,
            dtype=scores.dtype,
            device=scores.device,
        )
        expand_index = group_index.view(-1, *([1] * len(trailing_shape))).expand_as(scores)
        max_per_group.scatter_reduce_(0, expand_index, scores, reduce="amax", include_self=True)
        shifted = scores - max_per_group[group_index]
        exp_scores = torch.exp(shifted)
        denom = torch.zeros((dim_size, *trailing_shape), dtype=scores.dtype, device=scores.device)
        denom.scatter_add_(0, expand_index, exp_scores)
        return exp_scores / denom[group_index].clamp_min(torch.finfo(scores.dtype).tiny)
    except Exception:
        # Slow fallback keeps tests working on older PyTorch versions.
        out = torch.empty_like(scores)
        for group in torch.unique(group_index):
            mask = group_index == group
            out[mask] = torch.softmax(scores[mask], dim=0)
        return out


def scatter_sum(src: torch.Tensor, index: torch.LongTensor, dim_size: int) -> torch.Tensor:
    if src.shape[0] != index.shape[0]:
        raise ValueError("src and index must agree on their first dimension")
    out = torch.zeros(dim_size, *src.shape[1:], device=src.device, dtype=src.dtype)
    if src.numel() == 0:
        return out
    expand_index = index.view(-1, *([1] * (src.ndim - 1))).expand_as(src)
    out.scatter_add_(0, expand_index, src)
    return out
