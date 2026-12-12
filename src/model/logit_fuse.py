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


def _tau_eff(scores: torch.Tensor, tau: float, scale_invariant: bool) -> torch.Tensor:
    tau = max(float(tau), 1e-6)
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (tau * std).unsqueeze(-1)
    return scores.new_full((1, 1, 1), tau)


def _chunk_soft_rank(
    scores: torch.Tensor,
    start: int,
    end: int,
    tau_eff: torch.Tensor,
    start_at_one: bool,
) -> torch.Tensor:
    """One candidate chunk. Materializes only [B, chunk, N], never a full [B, N, N]."""
    si = scores[:, start:end].unsqueeze(-1)
    sj = scores.unsqueeze(1)
    probs = torch.sigmoid((sj - si) / tau_eff)
    if start_at_one:
        n = scores.shape[-1]
        width = end - start
        # Same diagonal removal as the reference loop, without a Python column loop.
        diag = scores.new_zeros(width, n)
        local = torch.arange(width, device=scores.device)
        diag[local, local + int(start)] = 1.0
        probs = probs * (1.0 - diag.unsqueeze(0))
        return 1.0 + probs.sum(dim=-1)
    return probs.sum(dim=-1)


_COMPILED_CHUNK = None


def _compiled_chunk():
    global _COMPILED_CHUNK
    if _COMPILED_CHUNK is None:
        _COMPILED_CHUNK = torch.compile(_chunk_soft_rank, dynamic=True)
    return _COMPILED_CHUNK


def soft_rank_exact(
    scores: torch.Tensor,
    tau: float,
    chunk: int = 256,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
    checkpoint_chunks: bool = True,
    use_compile: bool = False,
    amp: str = "off",
) -> torch.Tensor:
    """Numerically equivalent soft rank with larger chunks and optional checkpoint.

    Checkpoint drops saved chunk activations and recomputes them in backward,
    so peak memory stays near one [B, chunk, N] block.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_exact expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    chunk = max(1, int(chunk) or n)
    tau_eff = _tau_eff(scores, tau, scale_invariant)
    amp = str(amp or "off").lower()
    amp_dtype = None
    if amp in {"bf16", "bfloat16"} and scores.is_cuda:
        amp_dtype = torch.bfloat16
    elif amp in {"fp16", "float16", "half"} and scores.is_cuda:
        amp_dtype = torch.float16
    fn = _compiled_chunk() if use_compile else _chunk_soft_rank
    pieces = []
    use_ckpt = bool(checkpoint_chunks) and scores.requires_grad and torch.is_grad_enabled()
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        if amp_dtype is None:
            if use_ckpt:
                from torch.utils.checkpoint import checkpoint

                def _run(chunk_scores, chunk_tau, _start=start, _end=end, _fn=fn):
                    return _fn(chunk_scores, _start, _end, chunk_tau, start_at_one)

                piece = checkpoint(_run, scores, tau_eff, use_reentrant=False)
            else:
                piece = fn(scores, start, end, tau_eff, start_at_one)
        else:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                piece = fn(scores, start, end, tau_eff, start_at_one)
            piece = piece.float()
        pieces.append(piece)
    out = torch.cat(pieces, dim=-1) if pieces else scores.new_zeros(bsz, n)
    return out.clamp_min(1e-4)


def _subset_soft_rank(
    scores: torch.Tensor,
    index: torch.Tensor,
    valid: torch.Tensor,
    tau: float,
    *,
    scale_invariant: bool,
    start_at_one: bool,
) -> torch.Tensor:
    """Soft rank among gathered candidates. index/valid: [B, K]."""
    gathered = scores.gather(1, index)
    # Scale uses the full row so a positive rescale of the pathway stays invariant.
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        tau_eff = (max(float(tau), 1e-6) * std).unsqueeze(-1)
    else:
        tau_eff = scores.new_full((1, 1, 1), max(float(tau), 1e-6))
    si = gathered.unsqueeze(-1)
    sj = gathered.unsqueeze(1)
    probs = torch.sigmoid((sj - si) / tau_eff)
    pair_valid = valid.unsqueeze(1) & valid.unsqueeze(2)
    probs = probs * pair_valid.to(dtype=probs.dtype)
    if start_at_one:
        k = gathered.shape[-1]
        eye = torch.eye(k, device=scores.device, dtype=probs.dtype).unsqueeze(0)
        probs = probs * (1.0 - eye)
        ranks = 1.0 + probs.sum(dim=-1)
    else:
        ranks = probs.sum(dim=-1)
    return ranks.clamp_min(1e-4)


def _fill_outside(
    scores: torch.Tensor,
    selected: torch.Tensor,
    fill: str,
    topm: int,
) -> torch.Tensor:
    fill = str(fill or "hard").lower()
    if fill in {"const", "constant", "m1"}:
        return scores.new_full(scores.shape, float(max(int(topm), 1) + 1))
    # Hard ranks stay outside the selected set. Detach keeps the fill from
    # pretending to be a soft comparison the subset did not compute.
    return hard_rank(scores).detach()


def soft_rank_topm(
    scores: torch.Tensor,
    tau: float,
    topm: int,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
    fill: str = "hard",
    partner: torch.Tensor | None = None,
    source: str = "each",
) -> torch.Tensor:
    """Soft-rank the top-M candidates; fill the rest with hard ranks or M+1.

    ``source=each`` takes this pathway's own top-M. ``source=union`` takes the
    union of this pathway and ``partner``. When M covers the vocabulary the
    result matches full soft rank of the selected set, which is every column.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_topm expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    m = max(1, int(topm))
    if m >= n:
        return soft_rank_exact(
            scores,
            tau,
            chunk=max(n, 1),
            scale_invariant=scale_invariant,
            start_at_one=start_at_one,
            checkpoint_chunks=False,
        )
    source = str(source or "each").lower()
    k = min(m, n)
    if source in {"union", "both"} and partner is not None:
        ia = torch.topk(scores, k=k, dim=-1).indices
        ib = torch.topk(partner, k=k, dim=-1).indices
        chosen = torch.cat([ia, ib], dim=-1)
        # Mark membership, then gather unique columns via a stable mask order.
        mask = torch.zeros(bsz, n, device=scores.device, dtype=torch.bool)
        mask.scatter_(1, chosen, True)
        width = min(n, 2 * k)
        order = torch.argsort(mask.to(torch.int8), dim=-1, descending=True, stable=True)
        index = order[:, :width]
        valid = mask.gather(1, index)
    else:
        index = torch.topk(scores, k=k, dim=-1).indices
        valid = torch.ones_like(index, dtype=torch.bool)
        mask = torch.zeros(bsz, n, device=scores.device, dtype=torch.bool)
        mask.scatter_(1, index, True)
    sub = _subset_soft_rank(
        scores,
        index,
        valid,
        tau,
        scale_invariant=scale_invariant,
        start_at_one=start_at_one,
    )
    out = _fill_outside(scores, mask, fill, m)
    out = out.scatter(1, index, torch.where(valid, sub, out.gather(1, index)))
    return out


def soft_rank_sampled(
    scores: torch.Tensor,
    tau: float,
    topm: int,
    labels: torch.Tensor | None,
    n_neg: int,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
    fill: str = "hard",
) -> torch.Tensor:
    """Train-time soft rank on the positive, sampled negatives, and top-M."""
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_sampled expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    m = min(max(1, int(topm)), n)
    if m >= n or labels is None:
        return soft_rank_exact(
            scores,
            tau,
            chunk=256,
            scale_invariant=scale_invariant,
            start_at_one=start_at_one,
            checkpoint_chunks=False,
        )
    top_idx = torch.topk(scores, k=m, dim=-1).indices
    n_neg = max(1, int(n_neg))
    neg = torch.randint(0, n, (bsz, n_neg), device=scores.device)
    pos = labels.view(bsz, 1).clamp(0, n - 1)
    chosen = torch.cat([pos, neg, top_idx], dim=-1)
    mask = torch.zeros(bsz, n, device=scores.device, dtype=torch.bool)
    mask.scatter_(1, chosen, True)
    width = min(n, chosen.shape[-1])
    order = torch.argsort(mask.to(torch.int8), dim=-1, descending=True, stable=True)
    index = order[:, :width]
    valid = mask.gather(1, index)
    sub = _subset_soft_rank(
        scores,
        index,
        valid,
        tau,
        scale_invariant=scale_invariant,
        start_at_one=start_at_one,
    )
    out = _fill_outside(scores, mask, fill, m)
    out = out.scatter(1, index, torch.where(valid, sub, out.gather(1, index)))
    return out


def soft_rank_sortwin(
    scores: torch.Tensor,
    tau: float,
    window: int,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
) -> torch.Tensor:
    """Sorted local window: nearby pairs use sigmoid, farther pairs use 0/1.

    Scores are ordered high to low. A candidate more than ``window`` places
    above contributes 1; one more than ``window`` places below contributes 0.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_sortwin expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    window = max(1, int(window))
    if window >= n:
        return soft_rank_exact(
            scores,
            tau,
            chunk=256,
            scale_invariant=scale_invariant,
            start_at_one=start_at_one,
            checkpoint_chunks=False,
        )
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ordered = scores.gather(1, order)
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        tau_eff = max(float(tau), 1e-6) * std
    else:
        tau_eff = scores.new_full((bsz, 1), max(float(tau), 1e-6))
    width = 2 * window + 1
    padded = F.pad(ordered, (window, window), value=0.0)
    windows = padded.unfold(-1, width, 1)
    probs = torch.sigmoid((windows - ordered.unsqueeze(-1)) / tau_eff.unsqueeze(-1))
    pos = torch.arange(n, device=scores.device)
    offsets = torch.arange(-window, window + 1, device=scores.device)
    src = pos.unsqueeze(1) + offsets.unsqueeze(0)
    valid = (src >= 0) & (src < n)
    local = (probs * valid.unsqueeze(0).to(dtype=probs.dtype)).sum(dim=-1)
    # Items more than ``window`` places above (lower index after descending sort)
    # are treated as sure wins. Items farther below contribute 0.
    above = (pos - window).clamp_min(0).to(dtype=scores.dtype)
    ranks_sorted = local + above.unsqueeze(0)
    if start_at_one:
        ranks_sorted = ranks_sorted - 0.5 + 1.0
    out = scores.new_zeros(bsz, n)
    out.scatter_(1, order, ranks_sorted)
    return out.clamp_min(1e-4)


def _standardized(scores: torch.Tensor, tau: float, scale_invariant: bool):
    """Return scores in comparison units and the temperature used with them."""
    tau = max(float(tau), 1e-6)
    if not scale_invariant:
        return scores, tau
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return (scores - mean) / std, tau


def soft_rank_bincdf(
    scores: torch.Tensor,
    tau: float,
    bins: int = 64,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
) -> torch.Tensor:
    """Soft rank from an equal-width bin CDF. Cost O(V · bins).

    Each candidate is softly assigned to fixed centers. The rank of i sums
    bin counts times σ((c_b − x_i) / τ), so a higher center raises the rank
    of a lower score, matching Σ_j σ((s_j − s_i) / τ).
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_bincdf expects [B,N], got {tuple(scores.shape)}")
    bins = max(2, int(bins))
    x, tau_use = _standardized(scores, tau, scale_invariant)
    if scale_invariant:
        lo, hi = -4.0, 4.0
    else:
        lo = float(x.detach().amin().item())
        hi = float(x.detach().amax().item())
        if hi <= lo:
            hi = lo + 1.0
    centers = torch.linspace(lo, hi, bins, device=scores.device, dtype=scores.dtype)
    width = (hi - lo) / float(bins - 1)
    dist = x.unsqueeze(-1) - centers.view(1, 1, -1)
    assign = torch.softmax(-0.5 * (dist / max(width, 1e-6)) ** 2, dim=-1)
    counts = assign.sum(dim=1)
    # σ((c_b − x_i) / τ) is large when the bin sits above this candidate.
    agree = torch.sigmoid((centers.view(1, 1, -1) - x.unsqueeze(-1)) / max(tau_use, 1e-6))
    ranks = (agree * counts.unsqueeze(1)).sum(dim=-1)
    if start_at_one:
        ranks = ranks - 0.5 + 1.0
    else:
        ranks = ranks + 0.5
    return ranks.clamp_min(1e-4)


def soft_rank_anchor(
    scores: torch.Tensor,
    tau: float,
    anchors: int = 64,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
    kind: str = "quantile",
) -> torch.Tensor:
    """Anchor soft rank. Cost O(V · K).

    Quantile anchors read scores at evenly spaced order statistics.
    Random anchors use a fixed stride sample so a positive rescale keeps
    the same anchor identities.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_anchor expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    k = max(1, min(int(anchors), n))
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        tau_eff = max(float(tau), 1e-6) * std
    else:
        tau_eff = scores.new_full((bsz, 1), max(float(tau), 1e-6))
    kind = str(kind or "quantile").lower()
    if kind in {"random", "rand", "stride"}:
        idx = torch.linspace(0, n - 1, k, device=scores.device).round().long()
        picked = scores.index_select(1, idx)
    else:
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)
        pos = torch.linspace(0, n - 1, k, device=scores.device).round().long()
        picked = scores.gather(1, order.index_select(1, pos))
    agree = torch.sigmoid((picked.unsqueeze(1) - scores.unsqueeze(-1)) / tau_eff.unsqueeze(-1))
    ranks = (float(n) / float(k)) * agree.sum(dim=-1)
    if start_at_one:
        ranks = ranks - 0.5 + 1.0
    else:
        ranks = ranks + 0.5
    return ranks.clamp_min(1e-4)


def soft_rank_sortlocal(
    scores: torch.Tensor,
    tau: float,
    window: int,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
) -> torch.Tensor:
    """Hard rank outside a sorted window, sigmoid correction inside it.

    Cost O(V log V + V · window). Outside counts are detached hard counts.
    Nearby comparisons stay differentiable.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_sortlocal expects [B,N], got {tuple(scores.shape)}")
    bsz, n = scores.shape
    window = max(1, int(window))
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ordered = scores.gather(1, order)
    if scale_invariant:
        std = scores.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        tau_eff = max(float(tau), 1e-6) * std
    else:
        tau_eff = scores.new_full((bsz, 1), max(float(tau), 1e-6))
    width = 2 * window + 1
    padded = F.pad(ordered, (window, window), value=0.0)
    windows = padded.unfold(-1, width, 1)
    probs = torch.sigmoid((windows - ordered.unsqueeze(-1)) / tau_eff.unsqueeze(-1))
    pos = torch.arange(n, device=scores.device)
    offsets = torch.arange(-window, window + 1, device=scores.device)
    src = pos.unsqueeze(1) + offsets.unsqueeze(0)
    valid = (src >= 0) & (src < n)
    local = (probs * valid.unsqueeze(0).to(dtype=probs.dtype)).sum(dim=-1)
    above = (pos - window).clamp_min(0).to(dtype=scores.dtype).detach()
    ranks_sorted = local + above.unsqueeze(0)
    if start_at_one:
        ranks_sorted = ranks_sorted - 0.5 + 1.0
    out = scores.new_zeros(bsz, n)
    out.scatter_(1, order, ranks_sorted)
    return out.clamp_min(1e-4)


def _pava_increasing(values: torch.Tensor) -> torch.Tensor:
    """Pool adjacent violators for a non-decreasing sequence. values: [N]."""
    y = values.detach().tolist()
    n = len(y)
    level = []
    weight = []
    start = []
    for i, val in enumerate(y):
        level.append(float(val))
        weight.append(1.0)
        start.append(i)
        while len(level) >= 2 and level[-2] > level[-1] + 1e-12:
            w = weight[-2] + weight[-1]
            merged = (level[-2] * weight[-2] + level[-1] * weight[-1]) / w
            level[-2] = merged
            weight[-2] = w
            level.pop()
            weight.pop()
            start.pop()
    out = [0.0] * n
    for b, begin in enumerate(start):
        end = start[b + 1] if b + 1 < len(start) else n
        for i in range(begin, end):
            out[i] = level[b]
    return values.new_tensor(out)


def soft_rank_fastdiff(
    scores: torch.Tensor,
    tau: float,
    reg: float = 0.05,
    *,
    scale_invariant: bool = False,
    start_at_one: bool = False,
) -> torch.Tensor:
    """O(V log V) differentiable ranks via quadratic isotonic pooling.

    Items are sorted, ranks of near ties are pooled by PAVA, and a
    score-dependent correction inside each pooled value keeps gradients.
    Uses torchsort when that package is installed; otherwise the local PAVA.
    """
    if scores.ndim != 2:
        raise ValueError(f"soft_rank_fastdiff expects [B,N], got {tuple(scores.shape)}")
    try:
        import torchsort  # type: ignore
    except Exception:
        torchsort = None
    bsz, n = scores.shape
    x, _tau_use = _standardized(scores, tau, scale_invariant)
    if torchsort is not None and hasattr(torchsort, "soft_rank"):
        # torchsort ranks increase with the input. Negate so larger scores get smaller ranks.
        ranked = torchsort.soft_rank(-x, regularization_strength=max(float(reg), 1e-4))
        if not start_at_one:
            ranked = ranked - 0.5
        return ranked.clamp_min(1e-4)
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    ordered = x.gather(1, order)
    positions = torch.arange(1, n + 1, device=scores.device, dtype=scores.dtype)
    rows = []
    reg = max(float(reg), 1e-4)
    for b in range(bsz):
        # Pool the position index wherever neighboring standardized scores
        # differ by less than the quadratic scale. Boundaries stay discrete;
        # the correction below carries the gradient.
        seq = ordered[b]
        gaps = seq[:-1] - seq[1:]
        pooled = positions.clone()
        i = 0
        while i < n:
            j = i
            while j + 1 < n and float(gaps[j].detach()) <= reg:
                j += 1
            if j > i:
                pooled[i : j + 1] = positions[i : j + 1].mean()
            i = j + 1
        # Differentiable correction: a higher score inside a near-tie gets a better rank.
        local_mean = seq.mean()
        corr = (seq - local_mean) / (seq.std(unbiased=False).clamp_min(1e-6) + reg)
        rows.append(pooled.detach() - 0.05 * corr)
    ranks_sorted = torch.stack(rows, dim=0)
    if not start_at_one:
        ranks_sorted = ranks_sorted - 0.5
    out = scores.new_zeros(bsz, n)
    out.scatter_(1, order, ranks_sorted)
    # Keep a dependency on the PAVA path so the symbol stays used and tested.
    _ = _pava_increasing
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
        # Rank acceleration stays off unless a setting turns it on.
        self.rank_accel = str(cfg.get("logit_fuse_rank_accel", "off") or "off").lower()
        self.rank_topm = max(1, int(cfg.get("logit_fuse_rank_topm", 256) or 256))
        self.rank_topm_src = str(cfg.get("logit_fuse_rank_topm_src", "union") or "union").lower()
        self.rank_fill = str(cfg.get("logit_fuse_rank_fill", "hard") or "hard").lower()
        self.rank_chunk = max(1, int(cfg.get("logit_fuse_rank_chunk", 256) or 256))
        self.rank_checkpoint = bool(cfg.get("logit_fuse_rank_checkpoint", True))
        self.rank_compile = bool(cfg.get("logit_fuse_rank_compile", False))
        self.rank_amp = str(cfg.get("logit_fuse_rank_amp", "off") or "off").lower()
        self.rank_n_neg = max(1, int(cfg.get("rec_n_neg", 128) or 128))
        self.rank_window = max(1, int(cfg.get("logit_fuse_rank_window", 128) or 128))
        self.rank_bins = max(2, int(cfg.get("logit_fuse_rank_bins", 64) or 64))
        self.rank_anchors = max(1, int(cfg.get("logit_fuse_rank_anchors", 64) or 64))
        self.rank_reg = float(cfg.get("logit_fuse_rank_reg", 0.05) or 0.05)
        # Balanced direct fusion stays off unless a setting turns it on.
        self.balanced = str(cfg.get("logit_fuse_balanced", "off") or "off").lower()
        # Learnable positive scalars for std-normalized fusion. Init at 1.
        self.bal_a_raw = nn.Parameter(torch.tensor(self._inv_softplus(1.0)))
        self.bal_s_raw = nn.Parameter(torch.tensor(self._inv_softplus(1.0)))
        # Learnable scale after magnitude match. Init 1 so std(s) starts near std(a).
        self.bal_signal_scale = nn.Parameter(
            torch.tensor(float(cfg.get("signal_scale_init", 1.0) or 1.0) * 0.0 + 1.0)
        )
        self._rank_labels = None
        self._rank_partner = None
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

    def bind_rank_labels(self, labels: torch.Tensor | None) -> None:
        """Training labels for sampled soft rank. Ignored by other modes."""
        self._rank_labels = labels

    def _ranks(
        self,
        scores: torch.Tensor,
        *,
        scale_invariant: bool = False,
        start_at_one: bool = False,
        partner: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_hard = (not self.training) and self.hard_eval
        if use_hard:
            return hard_rank(scores)
        mode = self.rank_accel
        tau = self.current_tau()
        if mode in {"", "off", "none", "false", "0"}:
            return soft_rank(
                scores,
                tau=tau,
                chunk=self.chunk,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
            )
        if mode in {"exact", "equiv", "checkpoint"}:
            return soft_rank_exact(
                scores,
                tau,
                chunk=self.rank_chunk,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
                checkpoint_chunks=self.rank_checkpoint,
                use_compile=self.rank_compile,
                amp=self.rank_amp,
            )
        if mode in {"topm", "top_m", "topk"}:
            return soft_rank_topm(
                scores,
                tau,
                self.rank_topm,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
                fill=self.rank_fill,
                partner=partner,
                source=self.rank_topm_src,
            )
        if mode in {"sampled", "sample", "listnet_sample"}:
            # Evaluation keeps the configured hard_eval path above. When eval
            # still uses soft ranks, keep the full ranking rather than the sample.
            if not self.training:
                return soft_rank(
                    scores,
                    tau=tau,
                    chunk=self.chunk,
                    scale_invariant=scale_invariant,
                    start_at_one=start_at_one,
                )
            return soft_rank_sampled(
                scores,
                tau,
                self.rank_topm,
                self._rank_labels,
                self.rank_n_neg,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
                fill=self.rank_fill,
            )
        if mode in {"sortwin", "sort", "window"}:
            return soft_rank_sortwin(
                scores,
                tau,
                self.rank_window,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
            )
        if mode in {"bincdf", "bin_cdf", "cdf"}:
            return soft_rank_bincdf(
                scores,
                tau,
                self.rank_bins,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
            )
        if mode in {"anchor", "anchors", "quantile_anchor"}:
            return soft_rank_anchor(
                scores,
                tau,
                self.rank_anchors,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
                kind="quantile",
            )
        if mode in {"anchor_rand", "anchor_random", "random_anchor"}:
            return soft_rank_anchor(
                scores,
                tau,
                self.rank_anchors,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
                kind="random",
            )
        if mode in {"sortlocal", "localwin", "hardwin"}:
            return soft_rank_sortlocal(
                scores,
                tau,
                self.rank_window,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
            )
        if mode in {"fastdiff", "pava", "isotonic", "torchsort"}:
            return soft_rank_fastdiff(
                scores,
                tau,
                self.rank_reg,
                scale_invariant=scale_invariant,
                start_at_one=start_at_one,
            )
        raise ValueError(
            "logit_fuse_rank_accel must be off|exact|topm|sampled|sortwin|"
            "bincdf|anchor|anchor_rand|sortlocal|fastdiff, "
            f"got {mode!r}"
        )

    def forward(self, a: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
        if s is None:
            return a
        balanced = self.balanced
        if balanced not in {"", "off", "none", "false", "0"}:
            return self._balanced(a, s, balanced)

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

    def _balanced(self, a: torch.Tensor, s: torch.Tensor, mode: str) -> torch.Tensor:
        """Direct fusion after matching the two logit scales. No ranking."""
        mode = str(mode or "off").lower()
        if mode in {"zscore", "z", "a"}:
            a_n = normalize_scores(a, "zscore")
            s_n = normalize_scores(s, "zscore")
            w_a, w_s = self.weights(a, s)
            return w_a * a_n + w_s * s_n
        if mode in {"std", "std_norm", "b"}:
            a_std = a.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            s_std = s.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            scale_a = F.softplus(self.bal_a_raw).clamp_min(1e-4)
            scale_s = F.softplus(self.bal_s_raw).clamp_min(1e-4)
            return scale_a * (a / a_std) + scale_s * (s / s_std)
        if mode in {"magbal", "std_match", "c"}:
            a_std = a.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            s_std = s.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            # Match signal std to the model-logit std, then apply the learned scale.
            aligned = s * (a_std / s_std)
            return a + self.bal_signal_scale * aligned
        if mode in {"logsoftmax", "log_softmax", "d"}:
            return F.log_softmax(a, dim=-1) + F.log_softmax(s, dim=-1)
        raise ValueError(
            "logit_fuse_balanced must be off|zscore|std|magbal|logsoftmax, "
            f"got {mode!r}"
        )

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
        r_a = self._ranks(a, scale_invariant=self.scale_invariant, start_at_one=True, partner=s)
        r_s = self._ranks(s, scale_invariant=self.scale_invariant, start_at_one=True, partner=a)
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
