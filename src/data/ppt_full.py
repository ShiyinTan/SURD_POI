"""Full-vocabulary PPT on a fixed STHGCN train dictionary and an unfiltered event tape."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os

import numpy as np
import torch

from src.data.attention_cache import PrefixRows, snapshot_ids
from src.city_branch.global_history import read_events
from src.data.sthgcn_filter import visibility
from src.data.global_prior import CFG, priors
from src.data.global_replay import PARTS, REVISIONS, prepare


def fingerprint(city, raw, through=2):
    if through not in (0, 1, 2):
        raise ValueError("invalid history phase")
    return dict(
        version=2,
        city=city,
        revision=REVISIONS[city],
        surd=CFG,
        data=[
            hashlib.sha256((Path(raw) / f"tab_{city}_{s}.parquet").read_bytes()).hexdigest()
            for s in PARTS[: through + 1]
        ],
    )


def build_city(city, raw, cache, through=2):
    meta = fingerprint(city, raw, through)
    tag = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
    dest = Path(cache) / city / tag
    stamp = dest / "meta.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != meta:
            raise ValueError("PPT cache metadata mismatch")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "build"
        if through == 2:
            a = prepare(city, path, raw, verbose=False)
        else:
            # Physically omit held-out files from counts, class IDs, GPS, k-means and SURD.
            import pandas as pd
            from src.data.global_replay import ledger, FIELDS

            frames = [
                pd.read_parquet(Path(raw) / f"tab_{city}_{s}.parquet", columns=FIELDS)
                for s in PARTS[: through + 1]
            ]
            a = ledger(city, frames)
            path.mkdir()
            np.savez(path / "events.npz", **a)
        table = list(priors(a, True, retain_atoms=True, return_global=True))
        np.save(
            path / "fallback.npy", np.asarray([r[4] for r in table], np.float32).reshape(-1, 26)
        )
        np.save(path / "cut.npy", np.asarray([r[0] for r in table], np.int64))
        np.save(
            path / "atoms.npy",
            np.asarray([r[3] for r in table], np.float32).reshape(
                len(table), int(a["n_train_poi"]), 26
            ),
        )
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        try:
            os.rename(path, dest)
        except OSError:
            if not stamp.is_file() or json.loads(stamp.read_text()) != meta:
                raise
    return dest


class HistorySignals:
    """Stream all splits once. Materialize the seven signals only for the current batch."""

    stride = 512

    def __init__(self, a, q, output_ids, max_history, device):
        def tensor(x):
            return torch.as_tensor(x, device=device)

        t, p, u, c = (a[k] for k in ("t", "p", "u", "c"))
        v = len(output_ids)
        self.v = v
        # Index v is a sink for visits outside the fixed output dictionary.
        column = np.full(int(p.max()) + 1, v, dtype=np.int64)
        column[output_ids] = np.arange(v)
        self.column = tensor(column)
        order = np.argsort(t, kind="stable")
        stop = np.searchsorted(t[order], t[q], side="left")
        self.stop = tensor(stop)
        self.time = tensor(t[q])
        tape = column[p[order]]
        self.tape = tensor(np.pad(tape, (0, self.stride), constant_values=v))
        # An exact prefix count = one shared checkpoint + at most stride - 1 visits.
        pop = np.zeros((len(tape) // self.stride + 1, v + 1), np.int32)
        n = (len(pop) - 1) * self.stride
        np.add.at(pop, (np.arange(n) // self.stride + 1, tape[:n]), 1)
        self.pop = tensor(pop.cumsum(0, dtype=np.int32))
        self.offset = torch.arange(self.stride, device=device)

        # For each user keep visits in time order and remember only the causal length.
        nu, nc = int(u.max()) + 1, int(c.max()) + 1
        uc = np.zeros((nu, nc), np.int32)
        cc = np.zeros((nc, nc), np.int32)
        cat_stats = np.empty((len(q), 2, nc), np.float32)
        visits = np.zeros(nu, np.int64)
        prefix = np.empty(len(q), np.int64)
        j = 0
        edge = a["edge"]
        for i in np.argsort(stop, kind="stable"):
            while j < stop[i]:
                e = order[j]
                visits[u[e]] += 1
                uc[u[e], c[e]] += 1
                if edge[e]:
                    cc[c[e - 1], c[e]] += 1
                j += 1
            last = q[i] - 1
            prefix[i] = visits[u[last]]
            cat_stats[i, 0] = uc[u[last]]
            cat_stats[i, 1] = cc[c[last]]
        self.cat_stats = tensor(np.log1p(cat_stats, out=cat_stats))
        self.prefix = prefix
        self.count = tensor(prefix)
        counts = np.bincount(u, minlength=nu)
        self.start = tensor((counts.cumsum() - counts)[u[q - 1]])
        self.by_user = tensor(np.r_[tape[np.argsort(u[order], kind="stable")], v])

        # First observed metadata only, with independent release times for category and GPS.
        first = np.full(v + 1, len(t), np.int64)
        np.minimum.at(first, tape, np.arange(len(t)))
        first = order[first[:v]]
        self.category = tensor(c[first])
        self.category_time = tensor(t[first])
        xyz = a["xyz"]
        ok = np.isfinite(xyz).all(1)
        geo = np.full(v + 1, len(t), np.int64)
        valid = np.flatnonzero(ok[order])
        np.minimum.at(geo, tape[valid], valid)
        latest = np.iinfo(np.int64).max
        self.geo_time = tensor(np.r_[t[order], latest][geo[:v]])
        self.xyz = tensor(np.vstack([xyz[order], np.zeros(3)])[geo[:v]].astype("f"))
        prev = np.maximum.accumulate(np.where(ok, np.arange(len(t)), -1))[q - 1]
        found = prev >= q - np.minimum(max_history, a["slot"][q])
        self.anchor_valid = tensor(found)
        self.anchor = tensor(np.where(found[:, None], xyz[prev], 0).astype("f"))

    def features(self, ix, batch, width, signals):
        v, end = self.v, self.stop[ix, None]
        base = end // self.stride
        pos = base * self.stride + self.offset
        pop = self.pop[base.flatten()].float()
        pop.scatter_add_(1, self.tape[pos], (pos < end).float())
        yield "popularity", pop[:, :v].log1p_()

        def zeros():
            return pop.new_zeros((len(ix), v + 1))

        idx = torch.arange(width, device=ix.device)
        pos = self.start[ix, None] + idx
        col = self.by_user[pos.masked_fill(idx >= self.count[ix, None], -1)]
        user = zeros().scatter_add_(1, col, torch.ones_like(col, dtype=pop.dtype))
        yield "user_popularity", user[:, :v].log1p_()
        known = self.category_time < self.time[ix, None]
        stats = self.cat_stats[ix]
        yield "user_category", stats[:, 0].index_select(1, self.category).masked_fill_(~known, 0)
        yield "cat_cat_transition", stats[:, 1].index_select(1, self.category).masked_fill_(
            ~known, 0
        )
        col = self.column[(batch.poi - 2).clamp_min(0)].masked_fill(batch.poi < 2, v)
        age = torch.arange(col.shape[1] - 1, -1, -1, device=ix.device)
        repeats = zeros().scatter_add_(1, col, (signals.repeat_decay ** age.float()).expand_as(col))
        yield "repeat", repeats[:, :v].log1p_()

        # Use differences in unit-sphere coordinates to avoid cancellation at short ranges.
        dist = (self.anchor[ix, 0:1] - self.xyz[:, 0]).square_()
        for k in (1, 2):
            delta = self.anchor[ix, k : k + 1] - self.xyz[:, k]
            dist.addcmul_(delta, delta)
        dist.sqrt_().mul_(0.5).clamp_max_(1).asin_().mul_(12742.0)
        dist.masked_fill_(
            ~self.anchor_valid[ix, None] | (self.geo_time >= self.time[ix, None]), torch.inf
        )
        near, ids = dist.topk(min(signals.knn_m, v), largest=False, sorted=False)
        yield "knn", torch.zeros_like(dist).scatter_(1, ids, near.isfinite().float())
        yield "distance", dist.div_(-signals.distance_km).exp_()


class FullRows(PrefixRows):
    def __init__(self, path, city, device, max_history, *, phase=None):
        a = read_events(path)
        keep, allowed, first, self.audit = visibility(a)
        q = a["q"][keep[a["q"]]]
        if phase is not None:
            q = q[a["part"][q] == phase]
        self.load_prefix(path, a, q, city, device, max_history, phase=phase)
        self.train = np.flatnonzero(self.part == 0)
        ids = np.flatnonzero(allowed)
        self.output_ids = torch.as_tensor(ids, device=device)
        self.sizes["n_poi"] = len(ids)
        self.signals = HistorySignals(a, q, ids, max_history, device)
        self.labels = self.signals.column[self.y]
        if (self.labels >= len(ids)).any() or len(ids) < 5:
            raise ValueError("invalid STHGCN target dictionary")
        self.cold = first[a["p"][q]] >= self.time
        self.sid_np = snapshot_ids(np.load(path / "cut.npy"), self.time)
        self.sid = torch.as_tensor(self.sid_np, device=device)
        self.fallback = torch.as_tensor(np.load(path / "fallback.npy"), device=device)
        for k in (1, 2):
            if phase is not None and phase != k:
                continue
            if int((self.part == k).sum()) != self.audit[PARTS[k]]["kept"]:
                raise ValueError("query denominator mismatch")

    def batches(self, rows, size, training=False):
        # One shared candidate-side router pass for each minibatch. Never mix releases.
        order = np.argsort(self.time[rows], kind="stable")
        ordered = rows[order]
        changes = np.flatnonzero(np.diff(self.sid_np[ordered])) + 1
        for group in np.split(order, changes):
            if not len(group):
                continue
            sid = int(self.sid_np[rows[group[0]]])
            # One short-lived cache per release and iterator, never shared between passes.
            inference_cache = {}
            for sub, ix, batch in super().batches(rows[group], size, training):
                batch.inference_cache = inference_cache
                local = group[sub]
                width = int(self.signals.prefix[rows[local]].max())
                yield local, ix, batch, sid, width
