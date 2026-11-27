"""Length-normalized conditional answer ranking with live gradients."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def sequence_log_probability(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Mean target-token log P, excluding prompt and padding labels (-100)."""
    if logits.ndim != 3 or labels.shape != logits.shape[:2]:
        raise ValueError("Expected logits [B,T,V] and matching labels [B,T]")
    valid = labels != -100
    if not bool(valid.any(dim=1).all()):
        raise ValueError("Every sequence needs supervised answer tokens")
    gathered = F.log_softmax(logits, dim=-1).gather(-1, labels.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return (gathered * valid).sum(dim=1) / valid.sum(dim=1)


def contrastive_loss(positive: torch.Tensor, negative: torch.Tensor,
                     *, weight: float = 0.5, temperature: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    if positive.shape != negative.shape or positive.ndim != 1:
        raise ValueError("Positive/negative sequence scores must align")
    if not 0 <= weight <= 2 or temperature <= 0:
        raise ValueError("Invalid contrastive weight or temperature")
    margin = positive - negative
    return weight * F.softplus(-margin / temperature).mean(), margin
