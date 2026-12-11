"""Structural climb helpers: trajectory aug, InfoNCE, EMA (defaults off)."""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn.functional as F

from src.data.features import Batch


def clone_batch(batch: Batch) -> Batch:
    return Batch(
        batch.poi.clone(),
        batch.category.clone(),
        batch.time.clone(),
        batch.loc.clone(),
        batch.valid.clone(),
        batch.uid.clone(),
        list(batch.raw_user_key),
        batch.as_of.clone(),
        None if batch.y is None else batch.y.clone(),
        batch.city,
        list(batch.split),
        batch.origin.clone(),
    )


def augment_trajectory(batch: Batch, mode: str, p: float = 0.15) -> Batch:
    """Augment history tokens in-place on a clone. Modes: mask|crop|reorder|dropout|none."""
    mode = (mode or "none").strip().lower()
    if mode in {"", "none", "off", "false"}:
        return batch
    out = clone_batch(batch)
    bsz, length = out.poi.shape
    device = out.poi.device
    for i in range(bsz):
        valid_idx = out.valid[i].nonzero(as_tuple=False).view(-1)
        n = int(valid_idx.numel())
        if n < 2:
            continue
        if mode == "mask":
            k = max(1, int(round(n * float(p))))
            pick = valid_idx[torch.randperm(n, device=device)[:k]]
            out.poi[i, pick] = 0
            out.category[i, pick] = 0
            out.time[i, pick] = 0
            out.loc[i, pick] = 0
            # keep valid so length/readout unchanged; zeros act as pad tokens
        elif mode == "dropout":
            keep = torch.rand(n, device=device) > float(p)
            if int(keep.sum()) < 1:
                keep[0] = True
            drop = valid_idx[~keep]
            out.valid[i, drop] = False
            out.poi[i, drop] = 0
            out.category[i, drop] = 0
            out.time[i, drop] = 0
            out.loc[i, drop] = 0
        elif mode == "crop":
            keep_n = max(1, int(round(n * (1.0 - float(p)))))
            start = int(torch.randint(0, n - keep_n + 1, (1,), device=device).item())
            keep = valid_idx[start : start + keep_n]
            drop_mask = torch.ones(length, dtype=torch.bool, device=device)
            drop_mask[keep] = False
            drop_mask = drop_mask & out.valid[i]
            out.valid[i, drop_mask] = False
            out.poi[i, drop_mask] = 0
            out.category[i, drop_mask] = 0
            out.time[i, drop_mask] = 0
            out.loc[i, drop_mask] = 0
        elif mode == "reorder":
            perm = valid_idx[torch.randperm(n, device=device)]
            out.poi[i, valid_idx] = out.poi[i, perm]
            out.category[i, valid_idx] = out.category[i, perm]
            out.time[i, valid_idx] = out.time[i, perm]
            out.loc[i, valid_idx] = out.loc[i, perm]
            out.origin[i, valid_idx] = out.origin[i, perm]
        else:
            raise ValueError(f"unknown traj_aug mode: {mode}")
    return out


def info_nce(anchor: torch.Tensor, positive: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Batch InfoNCE: each row's positive is the paired view; other rows are negatives."""
    if anchor.shape != positive.shape or anchor.ndim != 2:
        raise ValueError("anchor/positive must be [B, D] with matching shapes")
    if anchor.shape[0] < 2:
        return anchor.new_zeros(())
    a = F.normalize(anchor, dim=-1)
    p = F.normalize(positive, dim=-1)
    logits = (a @ p.T) / max(float(temperature), 1e-6)
    labels = torch.arange(a.shape[0], device=a.device)
    return F.cross_entropy(logits, labels)


class ModelEMA:
    """Keep an exponential moving average of model (+ optional decoder) weights."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        for name, param in model.named_parameters():
            if name not in self.shadow:
                continue
            backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name])
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])
