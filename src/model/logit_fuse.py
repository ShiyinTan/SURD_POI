"""Rank-aware fusion of model logits a=qWᵀ+b and signal scores s=Σα_k f_k.

Default mode is ``sum`` / ``none`` (ℓ=a+s). Ranking modes are opt-in via
``logit_fuse_mode`` and are intended for xattn overlay settings only.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_rank(scores: torch.Tensor, tau: float, chunk: int = 64) -> torch.Tensor:
    """Differentiable 1-based soft ranks along the last dim.

    r_i = Σ_j σ((s_j − s_i) / τ).  Larger scores → smaller ranks.
    Memory: O(B · N · chunk) instead of full B×N×N when chunk < N.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank expects [B,N], got {tuple(scores.shape)}")
    tau = max(float(tau), 1e-6)
    bsz, n = scores.shape
    chunk = max(1, int(chunk) or n)
    out = scores.new_zeros(bsz, n)
    # r_i = Σ_j σ((s_j - s_i)/τ) = Σ_j σ((s_j)/τ) with s_i subtracted per column.
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        # [B, chunk, 1] vs [B, 1, N] → [B, chunk, N]
        si = scores[:, start:end].unsqueeze(-1)
        sj = scores.unsqueeze(1)
        out[:, start:end] = torch.sigmoid((sj - si) / tau).sum(dim=-1)
    return out.clamp_min(1e-4)


def hard_rank(scores: torch.Tensor) -> torch.Tensor:
    """1-based dense ranks (ties broken by stable argsort). Not differentiable."""
    # Higher score → rank 1. argsort descending → positions, then invert.
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ranks = torch.empty_like(order, dtype=scores.dtype)
    arange = torch.arange(1, scores.shape[-1] + 1, device=scores.device, dtype=scores.dtype)
    ranks.scatter_(-1, order, arange.unsqueeze(0).expand_as(order))
    return ranks


def normalize_scores(scores: torch.Tensor, mode: str) -> torch.Tensor:
    """Per-sample magnitude alignment before weighted sum."""
    mode = str(mode or "log_softmax").lower()
    if mode in {"log_softmax", "logsoftmax", "ls"}:
        return F.log_softmax(scores, dim=-1)
    if mode in {"softmax"}:
        return F.softmax(scores, dim=-1)
    if mode in {"zscore", "z", "standard"}:
        mean = scores.mean(dim=-1, keepdim=True)
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (scores - mean) / std
    if mode in {"quantile", "cdf", "rank_cdf"}:
        # Soft approximate CDF via soft-rank / N.
        n = float(scores.shape[-1])
        return 1.0 - (soft_rank(scores, tau=1.0, chunk=64) / n)
    raise ValueError(f"unknown logit_fuse_norm: {mode}")


class LogitFuse(nn.Module):
    """Fuse content logits ``a`` with signal extras ``s``."""

    MODES = {
        "",
        "none",
        "off",
        "false",
        "sum",
        "add",
        "soft_rrf",
        "softrrf",
        "rrf",
        "soft_logrank",
        "softlogrank",
        "logrank",
        "norm_sum",
        "normsum",
        "twostage",
        "two_stage",
        "recall_rerank",
    }

    def __init__(self, cfg):
        super().__init__()
        self.mode = str(cfg.get("logit_fuse_mode", "sum") or "sum").lower()
        self.tau = float(cfg.get("logit_fuse_tau", 1.0) or 1.0)
        self.rrf_k = float(cfg.get("logit_fuse_rrf_k", 60.0) or 60.0)
        self.chunk = int(cfg.get("logit_fuse_chunk", 64) or 64)
        self.norm_mode = str(cfg.get("logit_fuse_norm", "log_softmax") or "log_softmax").lower()
        self.hard_eval = bool(cfg.get("logit_fuse_hard_eval", False))
        self.recall_by = str(cfg.get("logit_fuse_recall_by", "signal") or "signal").lower()
        self.topk = max(1, int(cfg.get("logit_fuse_topk", 50) or 50))
        self.gate_mode = str(cfg.get("logit_fuse_gate", "none") or "none").lower()
        learn_w = bool(cfg.get("logit_fuse_learn_w", False))
        w_a0 = float(cfg.get("logit_fuse_w_a", 1.0) or 1.0)
        w_s0 = float(cfg.get("logit_fuse_w_s", 1.0) or 1.0)
        if learn_w:
            # softplus^{-1} so softplus(raw) ≈ |w0| at init when w0>0.
            self.w_a_raw = nn.Parameter(torch.tensor(self._inv_softplus(abs(w_a0))))
            self.w_s_raw = nn.Parameter(torch.tensor(self._inv_softplus(abs(w_s0))))
            self._w_a_const = None
            self._w_s_const = None
        else:
            self.w_a_raw = None
            self.w_s_raw = None
            self.register_buffer("_w_a_const", torch.tensor(w_a0), persistent=False)
            self.register_buffer("_w_s_const", torch.tensor(w_s0), persistent=False)
        if self.gate_mode in {"sample", "per_sample", "query"}:
            # Tiny gate over [mean(a), std(a), mean(s), std(s)] → (w_a, w_s).
            self.sample_gate = nn.Linear(4, 2)
            nn.init.zeros_(self.sample_gate.weight)
            nn.init.zeros_(self.sample_gate.bias)
        else:
            self.sample_gate = None

    @staticmethod
    def _inv_softplus(y: float) -> float:
        y = max(float(y), 1e-4)
        return math.log(math.expm1(y))

    def weights(self, a: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.w_a_raw is not None:
            w_a = F.softplus(self.w_a_raw).clamp_min(1e-4)
            w_s = F.softplus(self.w_s_raw).clamp_min(1e-4)
        else:
            w_a = self._w_a_const.to(device=a.device, dtype=a.dtype)
            w_s = self._w_s_const.to(device=a.device, dtype=a.dtype)
        if self.sample_gate is not None:
            feats = torch.stack(
                [
                    a.mean(dim=-1),
                    a.std(dim=-1, unbiased=False),
                    s.mean(dim=-1),
                    s.std(dim=-1, unbiased=False),
                ],
                dim=-1,
            )
            gate = torch.softmax(self.sample_gate(feats), dim=-1)  # [B,2]
            w_a = w_a * gate[:, 0:1]
            w_s = w_s * gate[:, 1:2]
            return w_a, w_s
        # Broadcast scalars to [1,1] for uniform math with gated path.
        return w_a.view(1, 1), w_s.view(1, 1)

    def _ranks(self, scores: torch.Tensor) -> torch.Tensor:
        use_hard = (not self.training) and self.hard_eval
        if use_hard:
            return hard_rank(scores)
        return soft_rank(scores, tau=self.tau, chunk=self.chunk)

    def forward(self, a: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        if s is None:
            return a
        mode = self.mode
        if mode in {"", "none", "off", "false", "sum", "add"}:
            return a + s

        w_a, w_s = self.weights(a, s)

        if mode in {"soft_rrf", "softrrf", "rrf"}:
            r_a = self._ranks(a)
            r_s = self._ranks(s)
            k = max(float(self.rrf_k), 0.0)
            return w_a / (k + r_a) + w_s / (k + r_s)

        if mode in {"soft_logrank", "softlogrank", "logrank"}:
            r_a = self._ranks(a)
            r_s = self._ranks(s)
            return -(w_a * torch.log(r_a) + w_s * torch.log(r_s))

        if mode in {"norm_sum", "normsum"}:
            a_n = normalize_scores(a, self.norm_mode)
            s_n = normalize_scores(s, self.norm_mode)
            return w_a * a_n + w_s * s_n

        if mode in {"twostage", "two_stage", "recall_rerank"}:
            return self._two_stage(a, s, w_a, w_s)

        raise ValueError(f"unknown logit_fuse_mode: {mode}")

    def _two_stage(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        w_a: torch.Tensor,
        w_s: torch.Tensor,
    ) -> torch.Tensor:
        """Recall by one pathway (top-K), score inside pool with the other (+ soft outside).

        Training: differentiable mask — outside-pool candidates get a large negative
        offset so CE concentrates on the recalled set while still receiving a tiny
        gradient from the soft outside floor.
        """
        recall_by = self.recall_by
        if recall_by in {"signal", "s", "extra"}:
            recall, rerank = s, a
        else:
            recall, rerank = a, s
        k = min(int(self.topk), recall.shape[-1])
        # Soft membership via temperature-scaled top-k mask.
        # Hard top-k indices for the pool; soft weights for differentiability.
        topv, topi = torch.topk(recall, k=k, dim=-1)
        # Build soft mask: 1 on selected, ~0 elsewhere (STE-style via detach gap).
        hard = torch.zeros_like(recall)
        hard.scatter_(-1, topi, torch.ones_like(topv))
        # Soft gate proportional to recall strength relative to k-th threshold.
        thresh = topv[:, -1:].detach()
        soft = torch.sigmoid((recall - thresh) / max(self.tau, 1e-6))
        mask = hard + (soft - soft.detach())  # STE: forward=hard, backward=soft
        # Inside pool: fuse rerank with a touch of recall; outside: large negative.
        inside = w_a * rerank + w_s * recall
        neg = inside.new_full((), -1.0e4)
        return mask * inside + (1.0 - mask) * neg
