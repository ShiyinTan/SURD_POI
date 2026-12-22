"""Vectorized 26-component snapshot calculation for the city sweeps."""

import numpy as np

from src.data.surd import SINGLE_AXES, MULTI_AXES, smoothing_alpha_from_cfg


def information(y, state, support, alpha):
    """KL(r_y || m) with the unobserved cells included analytically."""
    n = len(support)
    size = int(state.max()) + 1
    key, count = np.unique(y * size + state, return_counts=True)
    p, s = np.divmod(key, size)
    prob = np.bincount(state, minlength=size) / len(y)
    freq = support / len(y)
    den = np.maximum(support + alpha, 1)
    beta = alpha / den
    m = (freq @ beta) * prob + np.bincount(s, weights=freq[p] * count / den[p], minlength=size)
    bg = beta[p] * prob[s]
    obs = bg + count / den[p]
    delta = obs * np.log2(obs / m[s])
    base = np.zeros(n)
    if alpha:
        valid = prob > 0
        base = beta * (np.log2(beta) + prob[valid] @ np.log2(prob[valid] / m[valid]))
        delta -= bg * np.log2(bg / m[s])
    result = np.maximum(0, base + np.bincount(p, weights=delta, minlength=n))
    result[support == 0] = 0
    return result


def compact_prior(y, codes, n, cfg, *, return_global=False):
    """Return teacher times weight. Columns match src.data.surd.allocate_26."""
    support = np.bincount(y, minlength=n)
    cols = []
    for axes in SINGLE_AXES + MULTI_AXES:
        state = codes[:, axes[0]].copy()
        for axis in axes[1:]:
            state = state * cfg["n_clusters"] + codes[:, axis]
        cols.append(information(y, state, support, smoothing_alpha_from_cfg(cfg)))
    info = np.stack(cols, 1)
    rows = np.arange(n)
    atoms = np.zeros((n, 26))
    col = np.zeros(16, dtype=int)
    for i, axes in enumerate(SINGLE_AXES + MULTI_AXES):
        col[sum(1 << j for j in axes)] = i
    live = np.full(n, 15, dtype=int)
    order = np.argsort(info[:, :4], kind="stable", axis=1)
    last = 0
    for idx in order.T:
        nxt = info[rows, idx]
        atoms[rows, col[live]] = nxt - last
        live -= 1 << idx
        last = nxt
    for lo, hi in ((4, 10), (10, 14), (14, 15)):
        for idx in np.argsort(info[:, lo:hi], kind="stable", axis=1).T + lo:
            nxt = info[rows, idx]
            atoms[rows, idx + 11] = np.maximum(0, nxt - last)
            last = np.maximum(last, nxt)
        last = info[:, lo:hi].max(1)
    total = atoms.sum(1)
    ok = (support > 0) & (info[:, -1] > 0) & (total > 0)
    avg = (support * ok) @ atoms
    avg /= max(avg.sum(), 1e-30)
    shrink = support / (support + cfg["kappa_n"])
    weight = shrink * info[:, -1] / (info[:, -1] + cfg["kappa_I"])
    raw = atoms / np.where(ok, total, 1)[:, None]
    teacher = shrink[:, None] * raw + (1 - shrink[:, None]) * avg
    weighted = (teacher * (weight * ok)[:, None]).astype(np.float32)
    return (weighted, avg.astype(np.float32)) if return_global else weighted
