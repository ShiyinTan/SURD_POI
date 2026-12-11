"""Optional per-POI SURD injections into the recommender (default off).

Uses the offline 26-d teacher table T[y] ∈ Δ^{25} (U₄‖R₁₁‖S₁₁).
Never indexes the label y for gates/biases during the forward that builds logits —
history uses batch.poi; candidate bias is applied to the full vocabulary.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.blocks import EPS, MULTIS


SURD_DIM = 26  # 4 U + 11 R + 11 S
N_BLOCKS = 16  # base + 4 singles + 11 multi


def teacher_row_to_block_gates(row: torch.Tensor) -> torch.Tensor:
    """Map teacher row(s) [..., 26] → non-neg block masses [..., 16].

    Same layout as SurdBlockGate teacher_global:
      base ≈ Σ R, U ≈ U_PCTL, multi ≈ R+S.
    """
    if row.shape[-1] != SURD_DIM:
        raise ValueError(f"expected SURD_DIM={SURD_DIM}, got {row.shape[-1]}")
    u = row[..., :4]
    r = row[..., 4 : 4 + len(MULTIS)]
    s = row[..., 4 + len(MULTIS) :]
    multi = r + s
    base = r.sum(dim=-1, keepdim=True).clamp_min(EPS)
    return torch.cat([base, u, multi], dim=-1)


def mean_history_teacher(
    teacher: torch.Tensor,
    poi: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Mean teacher over valid history steps. poi/valid: [B,T]; teacher: [V,26] → [B,26]."""
    v = int(teacher.shape[0])
    ids = poi.long().clamp(0, max(v - 1, 0))
    rows = teacher.index_select(0, ids.reshape(-1)).view(*ids.shape, teacher.shape[-1])
    mask = valid.unsqueeze(-1).to(dtype=rows.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (rows * mask).sum(dim=1) / denom


class SurdCandBias(nn.Module):
    """f_k = MLP(T[k]) ∈ R, added to every candidate logit (full vocab)."""

    def __init__(self, hidden: int = 32, scale_init: float = 1.0):
        super().__init__()
        h = max(1, int(hidden))
        self.mlp = nn.Sequential(
            nn.Linear(SURD_DIM, h),
            nn.ReLU(),
            nn.Linear(h, 1),
        )
        # Zero-init last layer ⇒ starts as exact no-op.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.scale = float(scale_init)

    def forward(self, teacher: torch.Tensor) -> torch.Tensor:
        # teacher [V,26] → bias [V]
        return self.scale * self.mlp(teacher.float()).squeeze(-1)


class SurdHistTokenProj(nn.Module):
    """Project per-step history POI teacher into encoder token space (add to P or all)."""

    def __init__(self, enc_dim: int, hidden: int = 32):
        super().__init__()
        h = max(1, int(hidden))
        d = int(enc_dim)
        self.proj = nn.Sequential(
            nn.Linear(SURD_DIM, h),
            nn.ReLU(),
            nn.Linear(h, d),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, teacher_steps: torch.Tensor) -> torch.Tensor:
        # [B,T,26] → [B,T,d_enc]
        return self.proj(teacher_steps.float())
