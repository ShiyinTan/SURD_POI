"""Audit for indirect future-label influence. Independent per-city online ranker."""

from pathlib import Path
import json
import numpy as np
from src.city_branch.global_history import NAMES, batches, metrics, read_events

# A compact log-linear head with fixed initial coefficients. The batch tree
# model and previous fusion results are deliberately not used here.
INIT = dict(
    u_seen=1.0,
    u_last=0.85,
    u_prior=1.5,
    u_prior_stop=0.6,
    u_recent=0.5,
    direct=0.6,
    back=0.2,
    trip=0.45,
    last_direct=0.6,
    last_ratio=0.5,
    u_match=0.3,
    u_direct=0.5,
    u_dow=0.1,
    u_now=0.2,
    same=-2.0,
    history=-0.3,
    local=0.1,
    distance=-0.85,
    u_owner=0.5,
    u_cat=0.16,
    u_last_local=0.3,
    pop=0.05,
    same_cat=-0.15,
    u_commute=0.2,
    u_arrive=0.3,
    u_start=-0.1,
    geo_known=0.0,
    u_last_age=0.0,
    u_age=0.0,
    geo_first=-0.1,
    surd_strength=0.0,
    surd_u=0.0,
    surd_s=0.0,
    surd_r=0.0,
)
COLUMNS = [NAMES.index(k) for k in INIT]


def transform(x):
    z = np.ascontiguousarray(x[:, COLUMNS])
    for k, v in (("distance", 4.0), ("geo_first", 4.0), ("u_age", 90.0), ("u_last_age", 90.0)):
        j = list(INIT).index(k)
        z[~np.isfinite(z[:, j]), j] = v
    return np.log1p(np.maximum(z, 0))


class Online:
    """Publish accumulated train-only gradients at the next civil day."""

    def __init__(self):
        self.w = np.array(list(INIT.values()), dtype=np.float64)
        self.history = np.ones_like(self.w)
        self.grad = np.zeros_like(self.w)
        self.day = None
        self.last_update = -1
        self.pending = -1
        self.n = 0

    def predict(self, t, x):
        day = int(t) // 86400
        if self.day is not None and day < self.day:
            raise ValueError("stream out of order")
        if day != self.day:
            if self.n:
                g = self.grad / np.sqrt(self.n)
                self.history += g * g
                self.w -= 0.17 * g / np.sqrt(self.history)
                self.last_update = self.pending
                self.grad.fill(0.0)
                self.n = 0
            self.day = day
        if self.last_update >= t:
            raise RuntimeError("future training update")
        return x @ self.w

    def observe(self, t, x, z, correct, split):
        if split != 0 or t // 86400 != self.day:
            raise ValueError("only train labels from the active day may update the model")
        prob = np.exp(z - z.max())
        self.grad += (prob / prob.sum() - correct) @ x
        self.n += 1
        self.pending = max(self.pending, int(t))


def prequential(path, out, mode):
    if mode not in ("train_target", "all_target"):
        raise ValueError("expected a target-time policy")
    a = read_events(path)
    # Deterministic thinning using only the previous check-in. Never select
    # the final training step retrospectively. Every observation still enters
    # the index. An open prefix can be a supervised example at each arrival.
    j = np.flatnonzero((a["part"] == 0) & a["valid"])
    h = a["raw_poi"][j - 1] * 1000003 + a["t"][j - 1] // 60 * 17 + a["slot"][j] * 89
    train = j[h % 16 == 0]
    test = a["q"][a["part"][a["q"]] == 2]
    q = np.concatenate((test, train))
    top = np.full((len(test), 5), -1, dtype="i")
    last = np.full(len(test), -1, dtype="i8")
    head = Online()
    used = 0
    for r, ids, g, x in batches(a, path, q, mode, 1024):
        feats = transform(x)
        offset = 0
        for m, k in enumerate(g):
            sel = slice(offset, offset + k)
            offset = sel.stop
            node = q[r[m]]
            t = int(a["t"][node])
            xx = feats[sel]
            z = head.predict(t, xx)
            if r[m] < len(test):
                top[r[m], : min(k, 5)] = ids[sel][np.argsort(-z, kind="stable")[:5]]
                last[r[m]] = head.last_update
            else:
                correct = ids[sel] == a["p"][node]
                if correct.any() and k > 1:
                    head.observe(t, xx, z, correct, a["part"][node])
                    used += 1
    if np.any(last >= a["t"][test]):
        raise RuntimeError("invalid publication time")
    result = metrics(a["p"][test], top)
    result.update(
        train_eligible=len(j),
        train_sampled=len(train),
        train_used=used,
        test_before_first_update=int((last < 0).sum()),
    )
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    np.savez(out / f"online_{mode}.npz", top=top, y=a["p"][test], last_update=last)
    (out / f"online_{mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
