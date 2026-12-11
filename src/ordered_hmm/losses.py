"""Pretraining objectives: MAE reconstruction and ordered state prediction."""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch.nn.functional import cross_entropy, softmax

from ordered_hmm.models.vit import patchify_3d


def mae_reconstruction_loss(
    pred_patches: torch.Tensor,
    target_patches: torch.Tensor,
    spatial_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    patch_size: tuple[int, int, int],
    *,
    visible_weight: float = 0.1,
    eps: float = 1.0e-6,
    min_std: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Masked MSE plus weighted visible MSE against patch-normalized targets.

    Both terms average over their own valid voxels. ``min_std`` limits the
    amplification of nearly constant patches.
    """
    valid = patchify_3d(valid_mask.unsqueeze(1), patch_size)
    target = _normalize_patches(
        target_patches.detach().to(dtype=pred_patches.dtype), valid, eps, min_std
    )
    hidden = spatial_mask.reshape(*pred_patches.shape[:2], 1, 1)
    error = (pred_patches - target).square()
    masked = _masked_mean(error, hidden & valid)
    visible = _masked_mean(error, ~hidden & valid)
    loss = masked + masked.new_tensor(visible_weight) * visible
    return {"loss": loss, "masked": masked, "visible": visible}


def _normalize_patches(
    patches: torch.Tensor, valid: torch.Tensor, eps: float, min_std: float
) -> torch.Tensor:
    weight = valid.to(dtype=patches.dtype)
    count = weight.sum(dim=-1, keepdim=True)
    safe = count.clamp_min(1.0)
    mean = (patches * weight).sum(dim=-1, keepdim=True) / safe
    centered = (patches - mean) * weight
    variance = centered.square().sum(dim=-1, keepdim=True) / safe
    std = torch.sqrt(variance + eps).clamp_min(min_std)
    nonempty = count > 0
    std = torch.where(nonempty, std, torch.ones_like(std))
    mean = torch.where(nonempty, mean, torch.zeros_like(mean))
    normalized = (patches - mean) / std
    return torch.where(valid, normalized, torch.zeros_like(normalized))


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return values.masked_select(mask).sum() / mask.sum().clamp_min(1)


def ordered_state_loss(
    logits: Mapping[int, torch.Tensor],
    labels: Mapping[int, torch.Tensor],
    valid: torch.Tensor,
    *,
    usage_weight: float = 0.005,
    entropy_floor_fraction: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Average cross-entropy over heads plus the entropy-floor usage penalty.

    ``logits[k]`` has shape ``[B, N, k]``, ``labels[k]`` and ``valid`` have shape
    ``[B, N]``. ``valid`` marks tokens with valid input and a pseudo-label.
    """
    if not bool(valid.any()):
        raise ValueError("the batch contains no supervised token")
    predictions, penalties = [], []
    result: dict[str, torch.Tensor] = {}
    for k, head_logits in logits.items():
        selected = head_logits[valid]
        nll = cross_entropy(selected, labels[k][valid].long(), reduction="none")
        prediction = nll.sum() / nll.numel()
        usage = softmax(head_logits, dim=-1)[valid].mean(dim=0)
        entropy = -(usage * (usage + 1.0e-8).log()).sum()
        floor = usage.new_tensor(entropy_floor_fraction * math.log(k))
        penalty = (floor - entropy).clamp_min(0.0).square()
        predictions.append(prediction)
        penalties.append(penalty)
        result[f"ce_k{k}"] = prediction
        result[f"usage_entropy_k{k}"] = entropy
    ce = torch.stack(predictions).mean()
    penalty = torch.stack(penalties).mean()
    return {"loss": ce + usage_weight * penalty, "ce": ce, "usage": penalty, **result}
