from __future__ import annotations

import torch
from torch.nn import functional as F


def factor_binary_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits.view(-1), y.float().view(-1))
