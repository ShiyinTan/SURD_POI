"""Structural climb helpers: traj aug, InfoNCE, EMA/SWA, hard-neg, multitask (defaults off)."""

from __future__ import annotations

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


class ModelSWA:
    """Uniform stochastic weight average of trainable parameters (defaults unused)."""

    def __init__(self, model: torch.nn.Module):
        self.n = 0
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.n += 1
        frac_old = (self.n - 1) / float(self.n)
        frac_new = 1.0 / float(self.n)
        for name, param in model.named_parameters():
            if not param.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(frac_old).add_(param.detach(), alpha=frac_new)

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


def hard_negative_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k: int = 16,
    weight: float = 0.0,
    soft: bool = False,
    soft_temp: float = 1.0,
) -> torch.Tensor:
    """Push positives above hard or soft non-label competitors (off when weight=0).

    Default: hard top-k non-label logits.
    soft=True: softmax-weighted softplus margin over all non-label logits (k=∞).
    """
    if float(weight) <= 0.0 or labels.numel() == 0:
        return logits.new_zeros(())
    pos = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, labels.view(-1, 1), float("-inf"))
    if soft:
        t = max(float(soft_temp), 1e-6)
        # Replace -inf for stable softmax; label column gets ~0 mass.
        safe = torch.nan_to_num(masked, neginf=-1e4)
        weights = torch.softmax(safe / t, dim=1)
        per = (weights * F.softplus(safe - pos.unsqueeze(1))).sum(dim=1)
        return float(weight) * per.mean()
    k = max(1, int(k))
    k = min(k, max(1, int(logits.shape[-1]) - 1))
    hard = masked.topk(k, dim=1).values
    per = torch.log1p(torch.exp(hard - pos.unsqueeze(1)).sum(dim=1))
    return float(weight) * per.mean()


def multitask_aux_loss(
    model: torch.nn.Module,
    query: torch.Tensor,
    batch: Batch,
    poi_to_cat: Optional[torch.Tensor] = None,
    poi_to_loc: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Optional category / loc-cell heads on the query (weights default 0)."""
    loss = query.new_zeros(())
    cat_head = getattr(model, "aux_cat_head", None)
    cat_w = float(getattr(model, "aux_cat_weight", 0.0) or 0.0)
    if cat_head is not None and cat_w > 0.0 and poi_to_cat is not None:
        cats = poi_to_cat.index_select(0, batch.y.long())
        valid = cats >= 0
        if bool(valid.any()):
            loss = loss + cat_w * F.cross_entropy(cat_head(query[valid]), cats[valid].long())
    loc_head = getattr(model, "aux_loc_head", None)
    loc_w = float(getattr(model, "aux_loc_weight", 0.0) or 0.0)
    if loc_head is not None and loc_w > 0.0 and poi_to_loc is not None:
        cells = poi_to_loc.index_select(0, batch.y.long())
        valid = cells >= 0
        if bool(valid.any()):
            loss = loss + loc_w * F.cross_entropy(loc_head(query[valid]), cells[valid].long())
    time_head = getattr(model, "aux_time_head", None)
    time_w = float(getattr(model, "aux_time_weight", 0.0) or 0.0)
    if time_head is not None and time_w > 0.0:
        hours = ((batch.as_of // 3600) % 24).long().clamp(0, 23)
        loss = loss + time_w * F.cross_entropy(time_head(query), hours)
    return loss
