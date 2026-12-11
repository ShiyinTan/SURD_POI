"""Rank-aware fusion of model logits a=qWᵀ+b and signal scores s=Σα_k f_k.

Default mode is ``sum`` / ``none`` (ℓ=a+s). Ranking modes are opt-in via
``logit_fuse_mode``. The scale-invariant ``rankfuse`` mode (t462u) ranks each
pathway after per-sample std normalization so neither side can swallow the
other by magnitude, then fuses bounded φ(r) with softmax-normalized weights.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_rank(
    scores: torch.Tensor,
    tau: float,
    chunk: int = 64,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
) -> torch.Tensor:
    """Differentiable ranks along the last dim (larger score → smaller rank).

    Default: r_i = Σ_j σ((s_j − s_i) / τ_eff).
    If ``start_at_one``: r_i = 1 + Σ_{j≠i} σ((s_j − s_i) / τ_eff).
    If ``scale_invariant``: τ_eff = τ · std_sample(s) (per-row), so scaling
    scores by a positive constant does not change ranks.
    Memory: O(B · N · chunk) via blocking over the candidate axis.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank expects [B,N], got {tuple(scores.shape)}")
    tau = max(float(tau), 1e-6)
    bsz, n = scores.shape
    chunk = max(1, int(chunk) or n)
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        tau_eff = (tau * std).unsqueeze(-1)  # [B,1,1]
    else:
        tau_eff = scores.new_full((1, 1, 1), tau)
    out = scores.new_zeros(bsz, n)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        si = scores[:, start:end].unsqueeze(-1)  # [B,c,1]
        sj = scores.unsqueeze(1)  # [B,1,N]
        probs = torch.sigmoid((sj - si) / tau_eff)  # [B,c,N]
        if start_at_one:
            # Zero the diagonal contribution inside this chunk, then add 1.
            eye = torch.zeros(end - start, n, device=scores.device, dtype=scores.dtype)
            for local, col in enumerate(range(start, end)):
                eye[local, col] = 1.0
            probs = probs * (1.0 - eye.unsqueeze(0))
            out[:, start:end] = 1.0 + probs.sum(dim=-1)
        else:
            out[:, start:end] = probs.sum(dim=-1)
    return out.clamp_min(1e-4)


def hard_rank(scores: torch.Tensor) -> torch.Tensor:
    """1-based dense ranks (ties broken by stable argsort). Not differentiable."""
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
        n = float(scores.shape[-1])
        return 1.0 - (soft_rank(scores, tau=1.0, chunk=64) / n)
    raise ValueError(f"unknown logit_fuse_norm: {mode}")


def phi_of_rank(ranks: torch.Tensor, phi: str, rrf_k: float) -> torch.Tensor:
    """Map ranks to a bounded, higher-is-better score."""
    phi = str(phi or "rrf").lower()
    if phi in {"rrf", "reciprocal"}:
        return 1.0 / (max(float(rrf_k), 0.0) + ranks)
    if phi in {"log", "logrank", "neglog", "-log"}:
        return -torch.log(ranks.clamp_min(1e-4))
    if phi in {"inv", "one_over"}:
        return 1.0 / ranks.clamp_min(1e-4)
    raise ValueError(f"unknown logit_fuse_phi: {phi}")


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
        "rankfuse",
        "scale_rrf",
        "anti_swallow",
    }

    def __init__(self, cfg):
        super().__init__()
        self.mode = str(cfg.get("logit_fuse_mode", "sum") or "sum").lower()
        self.tau = float(cfg.get("logit_fuse_tau", 1.0) or 1.0)
        self.tau_start = float(cfg.get("logit_fuse_tau_start", self.tau) or self.tau)
        self.tau_end = float(cfg.get("logit_fuse_tau_end", self.tau) or self.tau)
        self.tau_anneal_epochs = max(0, int(cfg.get("logit_fuse_tau_anneal_epochs", 0) or 0))
        self.register_buffer("_epoch", torch.tensor(0), persistent=False)
        self.rrf_k = float(cfg.get("logit_fuse_rrf_k", 60.0) or 60.0)
        self.chunk = int(cfg.get("logit_fuse_chunk", 64) or 64)
        self.norm_mode = str(cfg.get("logit_fuse_norm", "log_softmax") or "log_softmax").lower()
        self.hard_eval = bool(cfg.get("logit_fuse_hard_eval", False))
        self.recall_by = str(cfg.get("logit_fuse_recall_by", "signal") or "signal").lower()
        self.topk = max(1, int(cfg.get("logit_fuse_topk", 50) or 50))
        self.gate_mode = str(cfg.get("logit_fuse_gate", "none") or "none").lower()
        self.phi = str(cfg.get("logit_fuse_phi", "rrf") or "rrf").lower()
        self.scale_invariant = bool(cfg.get("logit_fuse_scale_invariant", True))
        self.out_temp = float(cfg.get("logit_fuse_out_temp", 1.0) or 1.0)
        self.residual = float(cfg.get("logit_fuse_residual", 0.0) or 0.0)
        self.w_softmax = bool(cfg.get("logit_fuse_w_softmax", False))
        learn_w = bool(cfg.get("logit_fuse_learn_w", False))
        w_a0 = float(cfg.get("logit_fuse_w_a", 1.0) or 1.0)
        w_s0 = float(cfg.get("logit_fuse_w_s", 1.0) or 1.0)
        # Softmax-normalized logits for (w_a, w_s); init so softmax ≈ (w_a0, w_s0) normalized.
        if self.w_softmax or self.mode in {"rankfuse", "scale_rrf", "anti_swallow"}:
            # Default equal 0.5/0.5 when both ones (or unspecified).
            wa = max(w_a0, 1e-6)
            ws = max(w_s0, 1e-6)
            # Use log-weights as free params; softmax → proportions.
            self.w_logits = nn.Parameter(torch.tensor([math.log(wa), math.log(ws)]))
            self.w_a_raw = None
            self.w_s_raw = None
            self._w_a_const = None
            self._w_s_const = None
            self.w_softmax = True
        elif learn_w:
            self.w_a_raw = nn.Parameter(torch.tensor(self._inv_softplus(abs(w_a0))))
            self.w_s_raw = nn.Parameter(torch.tensor(self._inv_softplus(abs(w_s0))))
            self.w_logits = None
            self._w_a_const = None
            self._w_s_const = None
        else:
            self.w_a_raw = None
            self.w_s_raw = None
            self.w_logits = None
            self.register_buffer("_w_a_const", torch.tensor(w_a0), persistent=False)
            self.register_buffer("_w_s_const", torch.tensor(w_s0), persistent=False)
        if self.gate_mode in {"sample", "per_sample", "query"}:
            self.sample_gate = nn.Linear(4, 2)
            nn.init.zeros_(self.sample_gate.weight)
            nn.init.zeros_(self.sample_gate.bias)
        else:
            self.sample_gate = None

    @staticmethod
    def _inv_softplus(y: float) -> float:
        y = max(float(y), 1e-4)
        return math.log(math.expm1(y))

    def set_epoch(self, epoch: int) -> None:
        """Optional τ anneal: linear from tau_start → tau_end over tau_anneal_epochs."""
        self._epoch.fill_(int(epoch))

    def current_tau(self) -> float:
        if self.tau_anneal_epochs <= 0 or abs(self.tau_start - self.tau_end) < 1e-12:
            return float(self.tau)
        t = float(self._epoch.item()) / float(self.tau_anneal_epochs)
        t = min(max(t, 0.0), 1.0)
        return float(self.tau_start + (self.tau_end - self.tau_start) * t)

    def weights(self, a: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.w_logits is not None:
            probs = torch.softmax(self.w_logits, dim=0)
            w_a = probs[0]
            w_s = probs[1]
        elif self.w_a_raw is not None:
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
            gate = torch.softmax(self.sample_gate(feats), dim=-1)
            w_a = w_a * gate[:, 0:1]
            w_s = w_s * gate[:, 1:2]
            return w_a, w_s
        return w_a.view(1, 1), w_s.view(1, 1)

    def _ranks(self, scores: torch.Tensor, *, scale_invariant: bool = False, start_at_one: bool = False) -> torch.Tensor:
        use_hard = (not self.training) and self.hard_eval
        if use_hard:
            return hard_rank(scores)
        return soft_rank(
            scores,
            tau=self.current_tau(),
            chunk=self.chunk,
            scale_invariant=scale_invariant,
            start_at_one=start_at_one,
        )

    def forward(self, a: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        if s is None:
            return a
        mode = self.mode
        if mode in {"", "none", "off", "false", "sum", "add"}:
            return a + s

        w_a, w_s = self.weights(a, s)

        if mode in {"rankfuse", "scale_rrf", "anti_swallow"}:
            return self._rankfuse(a, s, w_a, w_s)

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

    def _rankfuse(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        w_a: torch.Tensor,
        w_s: torch.Tensor,
    ) -> torch.Tensor:
        """Scale-invariant soft ranks → bounded φ → weighted sum / τ_f.

        Neither pathway can dominate by raw magnitude: ranks use τ·std, and
        φ maps ranks into a shared bounded range before mixing.
        """
        r_a = self._ranks(a, scale_invariant=self.scale_invariant, start_at_one=True)
        r_s = self._ranks(s, scale_invariant=self.scale_invariant, start_at_one=True)
        phi_a = phi_of_rank(r_a, self.phi, self.rrf_k)
        phi_s = phi_of_rank(r_s, self.phi, self.rrf_k)
        fused = w_a * phi_a + w_s * phi_s
        if self.residual != 0.0:
            # Optional tiny residual in z-scored score space (default off).
            fused = fused + float(self.residual) * (
                normalize_scores(a, "zscore") + normalize_scores(s, "zscore")
            )
        temp = max(float(self.out_temp), 1e-6)
        return fused / temp

    def _two_stage(
        self,
        a: torch.Tensor,
        s: torch.Tensor,
        w_a: torch.Tensor,
        w_s: torch.Tensor,
    ) -> torch.Tensor:
        """Recall by one pathway (top-K), score inside pool with the other."""
        recall_by = self.recall_by
        if recall_by in {"signal", "s", "extra"}:
            recall, rerank = s, a
        else:
            recall, rerank = a, s
        k = min(int(self.topk), recall.shape[-1])
        topv, topi = torch.topk(recall, k=k, dim=-1)
        hard = torch.zeros_like(recall)
        hard.scatter_(-1, topi, torch.ones_like(topv))
        thresh = topv[:, -1:].detach()
        soft = torch.sigmoid((recall - thresh) / max(self.current_tau(), 1e-6))
        mask = hard + (soft - soft.detach())
        inside = w_a * rerank + w_s * recall
        neg = inside.new_full((), -1.0e4)
        return mask * inside + (1.0 - mask) * neg
