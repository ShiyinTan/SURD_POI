"""Optional per-POI SURD injections / dense MoE block gates (default off).

Offline teacher table T[y] ∈ R^{26} = [U_4 ; R_11 ; S_11], built from **train**
events with target_time < prior_cutoff only (see scripts/prepare.py). Val/test
never enter the joint counts → no split leakage into T.

Dense MoE (t458u): 16 trajectory blocks are experts; router g(s)→z∈R^{16},
ω = 16·softmax(z/τ). Zero-init last layer ⇒ z≡0 ⇒ ω≡1 at start.
Never uses label y for sample-side pooling (history batch.poi only).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks import EPS, MULTIS


SURD_DIM = 26  # 4 U + 11 R + 11 S
N_BLOCKS = 16  # base + 4 singles + 11 multi


def teacher_row_to_block_gates(row: torch.Tensor) -> torch.Tensor:
    """Map teacher row(s) [..., 26] → non-neg block masses [..., 16]."""
    if row.shape[-1] != SURD_DIM:
        raise ValueError(f"expected SURD_DIM={SURD_DIM}, got {row.shape[-1]}")
    u = row[..., :4]
    r = row[..., 4 : 4 + len(MULTIS)]
    s = row[..., 4 + len(MULTIS) :]
    multi = r + s
    base = r.sum(dim=-1, keepdim=True).clamp_min(EPS)
    return torch.cat([base, u, multi], dim=-1)


def history_output_ids(
    poi: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    index_mode: str = "output_id",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map history input POI ids → teacher row ids.

    ``output_id`` (ppt default): drop PAD/UNK/invalid; legal id − 2.
    ``input_id`` (legacy): clamp poi into [0, V) without −2 (old buggy path kept for old runs).
    Returns (ids[B,T], step_mask[B,T] bool).
    """
    ids = poi.long()
    mode = str(index_mode or "output_id").lower()
    if mode in {"output_id", "output", "id_minus_2", "minus2"}:
        step_ok = ids >= 2
        if valid is not None:
            step_ok = step_ok & valid.bool()
        out = (ids - 2).clamp_min(0)
        return out, step_ok
    # legacy input_id
    step_ok = ids >= 0
    if valid is not None:
        step_ok = step_ok & valid.bool()
    return ids.clamp_min(0), step_ok


def mean_history_teacher(
    teacher: torch.Tensor,
    poi: torch.Tensor,
    valid: torch.Tensor,
    *,
    index_mode: str = "output_id",
) -> torch.Tensor:
    """Mean teacher over valid history steps. poi/valid: [B,T]; teacher: [V,26] → [B,26]."""
    v = int(teacher.shape[0])
    ids, step_ok = history_output_ids(poi, valid, index_mode=index_mode)
    ids = ids.clamp(0, max(v - 1, 0))
    rows = teacher.index_select(0, ids.reshape(-1)).view(*ids.shape, teacher.shape[-1])
    mask = step_ok.unsqueeze(-1).to(dtype=rows.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (rows * mask).sum(dim=1) / denom


def history_teacher_steps(
    teacher: torch.Tensor,
    poi: torch.Tensor,
    valid: torch.Tensor | None = None,
    *,
    index_mode: str = "output_id",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lookup T[poi_t] for every step. → steps[B,T,26], step_mask[B,T]."""
    v = int(teacher.shape[0])
    ids, step_ok = history_output_ids(poi, valid, index_mode=index_mode)
    ids = ids.clamp(0, max(v - 1, 0))
    steps = teacher.index_select(0, ids.reshape(-1)).view(*ids.shape, teacher.shape[-1])
    return steps, step_ok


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
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.scale = float(scale_init)

    def forward(self, teacher: torch.Tensor) -> torch.Tensor:
        return self.scale * self.mlp(teacher.float()).squeeze(-1)


class SurdHistTokenProj(nn.Module):
    """Project per-step history POI teacher into encoder token space."""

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
        return self.proj(teacher_steps.float())


class SurdMoERouter(nn.Module):
    """Dense MoE router: s∈R^{...,26} → ω∈R^{...,16} with ω=N·softmax(z/τ).

    Last Linear zero-init ⇒ z≡0 ⇒ uniform 1/N ⇒ after ×N, ω≡1 (identity experts).
    No top-k / noisy top-k / sparsemax (t458u).
    """

    def __init__(
        self,
        hidden: int = 32,
        temperature: float = 1.0,
        pool: str = "mean",
        lb_weight: float = 0.0,
        zloss_weight: float = 0.0,
    ):
        super().__init__()
        h = max(1, int(hidden))
        self.temperature = max(float(temperature), 1e-4)
        self.pool = str(pool or "mean").lower()
        self.lb_weight = float(lb_weight)
        self.zloss_weight = float(zloss_weight)
        self.mlp = nn.Sequential(
            nn.Linear(SURD_DIM, h),
            nn.ReLU(),
            nn.Linear(h, N_BLOCKS),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        # Optional attn pool over history steps (sample side).
        self.step_score = nn.Linear(SURD_DIM, 1) if self.pool in {"attn", "attention"} else None

    def pool_history(
        self,
        teacher: torch.Tensor,
        poi: torch.Tensor,
        valid: torch.Tensor,
        *,
        index_mode: str = "output_id",
    ) -> torch.Tensor:
        """s̄ ∈ R^{B×26} from valid history SURD (never uses label)."""
        if self.step_score is None or self.pool in {"mean", "avg", "average"}:
            return mean_history_teacher(teacher, poi, valid, index_mode=index_mode)
        steps, step_ok = history_teacher_steps(teacher, poi, valid, index_mode=index_mode)
        scores = self.step_score(steps.float()).squeeze(-1)  # B,T
        scores = scores.masked_fill(~step_ok, float("-inf"))
        blocked = torch.isinf(scores).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(blocked, 0.0)
        return (weights.unsqueeze(-1) * steps.float()).sum(dim=1)

    def route(self, s: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """s [...,26] → ω [...,16] dense; aux may hold optional LB / z-loss scalars."""
        z = self.mlp(s.float())
        probs = torch.softmax(z / self.temperature, dim=-1)
        omega = probs * float(N_BLOCKS)
        aux: dict[str, torch.Tensor] = {}
        flat_p = probs.reshape(-1, N_BLOCKS)
        if self.lb_weight > 0.0 and flat_p.shape[0] > 0:
            # Switch-style: N * ⟨f, P⟩ with f=P under dense routing.
            mean_p = flat_p.mean(dim=0)
            aux["lb"] = float(N_BLOCKS) * (mean_p * mean_p).sum()
        if self.zloss_weight > 0.0:
            aux["zloss"] = torch.logsumexp(z, dim=-1).square().mean()
        return omega, aux

    def aux_loss(self, aux: dict[str, torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
        loss = ref.new_zeros(())
        if self.lb_weight > 0.0 and "lb" in aux:
            loss = loss + self.lb_weight * aux["lb"]
        if self.zloss_weight > 0.0 and "zloss" in aux:
            loss = loss + self.zloss_weight * aux["zloss"]
        return loss


def blockwise_gated_logits(
    query: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    widths: tuple[int, ...] | list[int],
    user_dim: int,
    omega_sample: torch.Tensor | None = None,
    omega_cand: torch.Tensor | None = None,
) -> torch.Tensor:
    """Block-wise dots with optional sample ω[B,16] and/or candidate ω[V,16].

    logits_i = Σ_b ω^s_b · ω^c_{i,b} · ⟨u_b, W_{i,b}⟩ + ⟨u_user, W_{i,user}⟩ + b_i
    Missing ω treated as 1.
    """
    hist = int(sum(widths))
    if query.shape[-1] != hist + int(user_dim) or weight.shape[-1] != hist + int(user_dim):
        raise ValueError("query/W width mismatch with widths+user_dim")
    q_hist, q_user = query.split([hist, int(user_dim)], dim=-1)
    w_hist, w_user = weight.split([hist, int(user_dim)], dim=-1)
    q_parts = torch.split(q_hist, tuple(int(w) for w in widths), dim=-1)
    w_parts = torch.split(w_hist, tuple(int(w) for w in widths), dim=-1)
    logits = query.new_zeros(query.shape[0], weight.shape[0])
    for b, (qb, wb) in enumerate(zip(q_parts, w_parts)):
        # qb: B×w, wb: V×w → B×V
        block = qb @ wb.T
        if omega_sample is not None:
            block = block * omega_sample[:, b].unsqueeze(-1)
        if omega_cand is not None:
            block = block * omega_cand[:, b].unsqueeze(0)
        logits = logits + block
    logits = logits + (q_user @ w_user.T) + bias.unsqueeze(0)
    return logits
