"""Causal SURD snapshots for a raw event tape. No split-end quantiles."""

from pathlib import Path
import numpy as np
from src.data.surd import hash_embed, kmeans
from src.city_branch.compact_surd import compact_prior

CFG = dict(n_clusters=8, kappa_n=10.0, kappa_I=0.5, surd_prior_improved=True)


def sources(a):
    # Match prefix_arrays: local time and coordinate-only step features.
    t = a["t"]
    same = a["slot"] > 0
    for raw, index, seed in [(a["raw_poi"], a["p"], 0), (a["raw_cat"][a["c"]], a["c"], 1)]:
        keys, first = np.unique(index, return_index=True)
        z = np.empty((keys.max() + 1, 8))
        for k, i in zip(keys, first):
            key = raw[i] if seed == 0 or raw[i] else "UNK"
            z[k] = hash_embed(key, 8, seed)
        yield z[index]
    hour = t % 86400 * (2 * np.pi / 86400)
    dow = (t // 86400 + 3) % 7 * (2 * np.pi / 7)
    gap = np.where(same, t - np.roll(t, 1), 0)
    yield np.column_stack(
        (np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow), np.log1p(gap / 3600), same)
    )
    xyz = a["xyz"]
    good = np.isfinite(xyz[:, 0])
    last = np.roll(xyz, 1, axis=0)
    use = same & good & np.roll(good, 1)
    d = np.linalg.norm(xyz - last, axis=1)
    km = 12742 * np.arcsin(np.clip(d / 2, 0, 1))
    east = last[:, 0] * xyz[:, 1] - last[:, 1] * xyz[:, 0]
    north = xyz[:, 2] - last[:, 2] * (last * xyz).sum(1)
    hyp = np.hypot(east, north)
    live = use & (d > 0) & (hyp > 0)
    inv = np.divide(1.0, hyp, out=np.zeros_like(hyp), where=live)
    yield np.nan_to_num(
        np.column_stack((xyz, np.where(use, np.log1p(km), 0), east * inv, north * inv, good, use))
    )


def summary(x, slot, idx, step):
    # Last, exponentially weighted mean, ordinary mean and log length.
    # idx is an ARRIVAL, so the latest allowed prefix row is idx - 1.
    count = np.minimum(slot[idx], 50)
    total = np.zeros((len(idx), x.shape[1]))
    decayed = np.zeros_like(total)
    for age in range(int(count.max())):
        j = np.flatnonzero(count > age)
        z = x[idx[j] - age - 1].copy()
        if step:
            z[count[j] == age + 1, 4 if step == 1 else 3 : 6] = 0.0
            if step == 2:
                z[count[j] == age + 1, 7] = 0.0
        total[j] += z
        decayed[j] += z * (0.5**age)
    last = x[idx - 1].copy()
    if step:
        last[count == 1, 4 if step == 1 else 3 : 6] = 0.0
        if step == 2:
            last[count == 1, 7] = 0.0
    return np.column_stack(
        (last, decayed / (2 - 2 * 0.5 ** count[:, None]), total / count[:, None], np.log1p(count))
    )


def codes_for_history(a, idx, warmup):
    result = np.empty((len(idx), 4), dtype=np.int64)
    for d, x in enumerate(sources(a)):
        z = summary(x, a["slot"], idx, max(0, d - 1))
        sample = z[:warmup]
        mu = sample.mean(0)
        std = np.maximum(sample.std(0), 1e-6)
        centers, _ = kmeans((sample - mu) / std, CFG["n_clusters"], 15, d)
        for j in range(0, len(idx), 10000):
            batch = (z[j : j + 10000] - mu) / std
            dist = ((batch[:, None, :] - centers[None, :, :]) ** 2).sum(2)
            result[j : j + len(batch), d] = dist.argmin(1)
        del z
    return result


def priors(a, include_all, start=256, *, retain_atoms=False, return_global=False):
    # No use of the eventual stream size to schedule a release. Each snapshot
    # includes every earlier transition through a WHOLE timestamp bucket.
    eligible = a["valid"] & a["edge"]
    if not include_all:
        eligible &= a["part"] == 0
    idx = np.flatnonzero(eligible)
    idx = idx[np.argsort(a["t"][idx], kind="stable")]
    t = a["t"][idx]
    if len(idx) < start:
        return
    warmup = np.searchsorted(t, t[start - 1], side="right")
    codes = codes_for_history(a, idx, warmup)
    y = a["p"][idx]
    n = int(a["n_train_poi"])
    while start <= len(t):
        end = np.searchsorted(t, t[start - 1], side="right")
        teacher, fallback = compact_prior(
            y[:end], codes[:end], int(y[:end].max()) + 1, CFG, return_global=True
        )
        vals = np.zeros((n, 8), np.float32)
        v = teacher[:n]
        vals[: len(v)] = np.column_stack(
            [v.sum(1), v[:, :4].sum(1), v[:, 4:15].sum(1), v[:, 15:].sum(1), v[:, :4]]
        )
        row = (int(t[end - 1]), int(end), vals)
        if retain_atoms:
            # Same release as the 8 tree statistics. Preserve all 26 weighted atoms for XAttn.
            atoms = np.zeros((n, 26), np.float32)
            atoms[:len(v)] = v
            yield (*row, atoms, fallback) if return_global else (*row, atoms)
        else:
            yield row
        start = (end * 3 + 1) // 2


def save_priors(a, path, scopes=("all", "train")):
    path = Path(path)
    for scope in scopes:
        table = list(priors(a, scope == "all"))
        np.savez(
            path / f"{scope}_prior.npz",
            cut=np.array([z[0] for z in table], dtype="i8"),
            count=np.array([z[1] for z in table], dtype="i8"),
            values=np.array([z[2] for z in table], dtype="f").reshape(
                len(table), int(a["n_train_poi"]), 8
            ),
        )
