"""Post-fuse score residuals: stay marker I_j and personal timed dest H_j.

Both coefficients default to learnable scalars initialized at 0 so logits /
ranks / loss match the base model until gradients move them. Neighborhood
transition residual is stubbed (default off).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.data.signals import civil_hour


def true_last_output_ids(poi: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """True last history check-in as output id; -1 if PAD/UNK/empty.

    Unlike transition ``last_poi`` fallback, this never substitutes an earlier
    known POI when the final step is unknown.
    """
    batch, _ = poi.shape
    out = torch.full((batch,), -1, dtype=torch.long, device=poi.device)
    for b in range(batch):
        steps = valid[b].nonzero(as_tuple=False).flatten()
        if steps.numel() == 0:
            continue
        venue = int(poi[b, int(steps[-1])].item())
        out[b] = venue - 2 if venue >= 2 else -1
    return out


class ScoreResidual(nn.Module):
    """z' = z + b I_j + w_h H_j (+ optional nbhd, default off)."""

    def __init__(self, cfg):
        super().__init__()
        self.use_stay = bool(cfg.get("use_stay_residual", False))
        self.use_personal_timed = bool(cfg.get("use_personal_timed", False))
        self.use_nbhd = bool(cfg.get("use_nbhd_transition", False))
        self.hour_window = int(cfg.get("personal_timed_hour_window", 2) or 2)
        self.offset_hours = float(cfg.get("utc_offset_hours", 0.0) or 0.0)
        # Learnable scalars; zero-init ⇒ identity mapping when features attached.
        self.stay_scale = nn.Parameter(torch.zeros(())) if self.use_stay else None
        self.timed_scale = nn.Parameter(torch.zeros(())) if self.use_personal_timed else None
        self.nbhd_scale = nn.Parameter(torch.zeros(())) if self.use_nbhd else None
        self._timed_index = None

    def enabled(self) -> bool:
        return self.use_stay or self.use_personal_timed or self.use_nbhd

    def attach_timed_index(self, index) -> None:
        self._timed_index = index

    def forward(self, logits: torch.Tensor, batch) -> torch.Tensor:
        if not self.enabled():
            return logits
        out = logits
        device = logits.device
        batch_size, n_poi = logits.shape
        if self.use_stay and self.stay_scale is not None:
            last = true_last_output_ids(batch.poi, batch.valid)
            stay = torch.zeros(batch_size, n_poi, device=device, dtype=logits.dtype)
            good = (last >= 0) & (last < n_poi)
            rows = torch.arange(batch_size, device=device)[good]
            stay[rows, last[good]] = 1.0
            out = out + self.stay_scale.to(dtype=logits.dtype) * stay
        if self.use_personal_timed and self.timed_scale is not None:
            feats = self._personal_timed_features(batch, n_poi, device, logits.dtype)
            out = out + self.timed_scale.to(dtype=logits.dtype) * feats
        if self.use_nbhd and self.nbhd_scale is not None:
            # Second-priority branch: reserved; returns zeros until wired.
            pass
        return out

    def _personal_timed_features(self, batch, n_poi, device, dtype):
        index = self._timed_index
        rows = []
        as_of = batch.as_of.detach().cpu().numpy()
        uid = batch.uid.detach().cpu().numpy()
        for stamp, user in zip(as_of, uid):
            if index is None:
                rows.append(np.zeros(n_poi, dtype=np.float32))
                continue
            hour = civil_hour(int(stamp), self.offset_hours)
            rows.append(
                index.log1p_counts(
                    int(user), int(stamp), hour, n_poi, window=self.hour_window
                )
            )
        return torch.as_tensor(np.stack(rows, axis=0), device=device, dtype=dtype)


def stay_pair_loss(logits: torch.Tensor, batch, weight: float = 0.0) -> torch.Tensor:
    """Optional softplus(z_last - z_y) when last ≠ y (train-only). Empty → 0."""
    zero = logits.new_zeros(())
    w = float(weight)
    if w <= 0.0 or logits.numel() == 0:
        return zero
    last = true_last_output_ids(batch.poi, batch.valid)
    y = batch.y
    n_poi = logits.shape[-1]
    mask = (last >= 0) & (last < n_poi) & (y >= 0) & (y < n_poi) & (last != y)
    if not bool(mask.any()):
        return zero
    z_last = logits[mask].gather(1, last[mask].view(-1, 1)).squeeze(1)
    z_y = logits[mask].gather(1, y[mask].view(-1, 1)).squeeze(1)
    return w * torch.nn.functional.softplus(z_last - z_y).mean()
