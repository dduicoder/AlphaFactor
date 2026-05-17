from __future__ import annotations

import torch


def binary_metrics(logits: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    y = y.float().detach().view(-1).cpu()
    logits = logits.detach().view(-1).cpu()
    prob = torch.sigmoid(logits)
    pred = (prob >= 0.5).float()

    acc = (pred == y).float().mean().item() if y.numel() else 0.0
    tp = ((pred == 1) & (y == 1)).sum().item()
    fp = ((pred == 1) & (y == 0)).sum().item()
    fn = ((pred == 0) & (y == 1)).sum().item()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": acc, "f1": f1, "auroc": auroc_from_scores(prob, y)}


def auroc_from_scores(scores: torch.Tensor, y: torch.Tensor) -> float:
    y = y.float().view(-1)
    scores = scores.float().view(-1)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = torch.argsort(scores)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.arange(1, scores.numel() + 1, dtype=scores.dtype)
    # Average tied ranks for stable AUROC.
    unique_scores = torch.unique(scores)
    for value in unique_scores:
        mask = scores == value
        if int(mask.sum()) > 1:
            ranks[mask] = ranks[mask].mean()
    rank_sum_pos = ranks[y == 1].sum().item()
    return float((rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg))
