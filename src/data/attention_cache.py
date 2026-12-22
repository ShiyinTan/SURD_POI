"""Build the frozen all_target candidate ledger once, independent of attention epochs."""

from pathlib import Path
import tempfile
import hashlib
import json
import os

import numpy as np

from src.data.global_replay import PARTS, REVISIONS, prepare
from src.data.global_prior import priors, CFG
from src.data.sthgcn_filter import visibility, scored_positions
from src.city_branch.global_history import NAMES, batches, training_queries, read_events

# These are position-independent, time-causal candidate features from the same stream.
FEATURES = (
    "u_seen",
    "direct",
    "back",
    "pair",
    "pop",
    "same",
    "same_cat",
    "u_recent",
    "u_hour",
    "geo_known",
    "distance",
    "u_age",
)
VERSION = 2


def snapshot_ids(released, target):
    return np.searchsorted(released, target, side="left") - 1


def fingerprint(city, raw, model, limit, seed, k):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    files = [raw / f"tab_{city}_{part}.parquet" for part in PARTS]
    return dict(
        version=VERSION,
        city=city,
        revision=REVISIONS[city],
        tree=sha(model),
        data=[sha(p) for p in files],
        k=k,
        limit=limit,
        seed=seed,
        features=list(FEATURES),
        surd=CFG,
    )


def retrieve(a, path, q, tree, k):
    cols = [NAMES.index(f) for f in FEATURES]
    ids = np.full((len(q), k), -1, np.int32)
    score = np.full(ids.shape, -np.inf, np.float32)
    context = np.zeros((*ids.shape, len(cols)), np.float32)
    _, allowed, first, audit = visibility(a)
    rejected = 0
    for r, candidates, g, x in batches(a, path, q, "all_target", 1024):
        owner = np.repeat(np.arange(len(g)), g)
        visible = scored_positions(candidates, owner, a["t"][q[r]], allowed, first)
        rejected += int(((candidates >= 0) & ~visible).sum())
        if not visible.any():
            continue
        owner, candidates, x = owner[visible], candidates[visible], x[visible]
        g = np.bincount(owner, minlength=len(r))
        z = tree.predict(x, raw_score=True, num_threads=1)
        ix = np.lexsort((candidates, -z, owner))
        pos = np.arange(len(ix)) - (g.cumsum() - g)[owner]
        keep = (pos < k) & (candidates[ix] >= 0)
        dst = (r[owner[keep]], pos[keep])
        ids[dst] = candidates[ix[keep]]
        score[dst] = z[ix[keep]]
        values = np.nan_to_num(x[np.ix_(ix[keep], cols)], nan=0.0, posinf=0.0, neginf=0.0)
        context[dst] = np.sign(values) * np.log1p(np.abs(values))
    score[ids < 0] = -np.inf
    audit["rejected_candidate_rows"] = rejected
    return ids, score, context, audit


def build_city(city, raw, tree_file, cache, limit=0, seed=0, k=32):
    import lightgbm as lgb

    raw, tree_file, cache = map(Path, (raw, tree_file, cache))
    meta = fingerprint(city, raw, tree_file, limit, seed, k)
    dest = cache / city / hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:20]
    stamp = dest / "meta.json"
    if stamp.exists():
        if json.loads(stamp.read_text()) != meta:
            raise ValueError("cache metadata mismatch")
        print(city, "cached STHGCN rows", dest, flush=True)
        return dest
    print(city, "building CPU event index, SURD and candidates", flush=True)
    dest.parent.mkdir(exist_ok=True, parents=True)
    tree = lgb.Booster(model_file=str(tree_file))
    if tree.feature_name() != NAMES:
        raise ValueError("wrong route tree")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "build"
        a = prepare(city, path, raw, verbose=False)
        v = int(a["n_train_poi"])
        table = list(priors(a, True, retain_atoms=True))
        cut = np.asarray([x[0] for x in table], np.int64)
        np.savez(
            path / "all_prior.npz",
            cut=cut,
            values=np.asarray([x[2] for x in table], np.float32).reshape(len(cut), v, 8),
        )
        np.save(
            path / "atoms.npy",
            np.asarray([x[3] for x in table], np.float32).reshape(len(cut), v, 26),
        )
        del table
        q = a["q"]
        q = np.concatenate([training_queries(a, limit, seed), q[a["part"][q] != 0]])
        keep, _, _, _ = visibility(a)
        q = q[keep[q]]
        ids, z, context, audit = retrieve(a, path, q, tree, k)
        (path / "filter.json").write_text(json.dumps(audit, indent=2) + "\n")
        sid = snapshot_ids(cut, a["t"][q])
        np.savez(path / "rows.npz", q=q, ids=ids, z=z, context=context, sid=sid, cut=cut)
        (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        try:
            os.rename(path, dest)
        except OSError:
            if not stamp.is_file() or json.loads(stamp.read_text()) != meta:
                raise
    return dest


def prefix_features(a):
    """Vectorized equivalent of prefix_arrays in local civil time, before left padding."""
    t, xyz = a["t"], a["xyz"]
    hour = t % 86400 * (2 * np.pi / 86400)
    dow = (t // 86400 + 3) % 7 * (2 * np.pi / 7)
    same = a["slot"] > 0
    gap = np.where(same, t - np.roll(t, 1), 0)
    clock = np.column_stack(
        [np.sin(hour), np.cos(hour), np.sin(dow), np.cos(dow), np.log1p(gap / 3600), same]
    )
    prev = np.roll(xyz, 1, axis=0)
    good = np.isfinite(xyz).all(1)
    use = same & good & np.roll(good, 1)
    chord = np.linalg.norm(xyz - prev, axis=1)
    km = 12742 * np.arcsin(np.clip(chord / 2, 0, 1))
    east = prev[:, 0] * xyz[:, 1] - prev[:, 1] * xyz[:, 0]
    north = xyz[:, 2] - prev[:, 2] * (prev * xyz).sum(1)
    norm = np.hypot(east, north)
    inv = np.divide(1.0, norm, out=np.zeros_like(norm), where=use & (norm > 0) & (chord > 0))
    loc = np.column_stack([xyz, np.where(use, np.log1p(km), 0), east * inv, north * inv, good, use])
    return np.nan_to_num(np.column_stack([clock, loc])).astype("f")


class PrefixRows:
    """Shared histories and prior tensors, independent of the output vocabulary."""

    def load_prefix(self, path, a, q, city, device, max_history, *, phase=None):
        import torch

        self.city, self.device, self.max_history = city, device, max_history
        self.q = torch.as_tensor(q, device=device)
        self.part = a["part"][q]
        self.length = np.minimum(a["slot"][q], max_history)
        self.time = a["t"][q]
        self.q_np = q
        self.val = np.flatnonzero(self.part == 1)
        self.test = np.flatnonzero(self.part == 2)
        if (
            not np.any(self.part == (0 if phase is None else phase))
            or np.any(self.length < 1)
            or np.any(a["t"][q - 1] >= self.time)
        ):
            raise ValueError("empty phase or invalid history")
        self.y = torch.as_tensor(a["p"][q], device=device)
        v = int(a["n_train_poi"])
        users = int(a["n_train_user"])
        self.sizes = dict(
            n_poi_in=v + 2, n_poi=v, n_users=users + 1, n_category_in=int(a["c"].max()) + 3
        )
        # Input 0=pad, 1=unknown. Output and tree IDs are both zero-based.
        self.poi = torch.as_tensor(np.where(a["p"] < v, a["p"] + 2, 1), device=device)
        self.cat = torch.as_tensor(a["c"] + 2, device=device)
        self.uid = torch.as_tensor(
            np.where(a["u"][q - 1] < users, a["u"][q - 1] + 1, 0), device=device
        )
        self.features = torch.as_tensor(prefix_features(a), device=device)
        self.lengths = torch.as_tensor(self.length, device=device)
        self.stamps = torch.as_tensor(a["t"], device=device)
        self.keys = {
            p: hashlib.sha256(
                str(a[p + "_hash"]).encode() + q[self.part == k].astype("<i8").tobytes()
            ).hexdigest()
            for k, p in enumerate(PARTS)
            if k > 0
        }
        table = np.load(path / "atoms.npy", mmap_mode="r")
        self.atoms = torch.zeros((len(table) + 1, v, 26), device=device)
        self.atoms[1:].copy_(torch.from_numpy(np.array(table)))

    def batches(self, rows, size, training=False):
        # Keep Train chronological. Evaluation can bucket by length, restoring original order.
        import torch
        from src.data.features import Batch

        order = np.argsort((self.time if training else self.length)[rows], kind="stable")
        for start in range(0, len(order), size):
            local = order[start : start + size]
            r = rows[local]
            width = int(self.length[r].max())
            ix = torch.as_tensor(r, device=self.device)
            age = torch.arange(width, 0, -1, device=self.device)[None, :]
            valid = age <= self.lengths[ix, None]
            idx = (self.q[ix, None] - age).masked_fill(~valid, 0)
            poi = self.poi[idx].masked_fill(~valid, 0)
            cat = self.cat[idx].masked_fill(~valid, 0)
            data = self.features[idx].masked_fill(~valid[..., None], 0)
            # Clear step features on the first retained event even after truncation.
            first = age == self.lengths[ix, None]
            data[:, :, 4:6].masked_fill_(first[..., None], 0)
            data[:, :, 9:12].masked_fill_(first[..., None], 0)
            data[:, :, 13].masked_fill_(first, 0)
            batch = Batch(
                poi,
                cat,
                data[:, :, :6],
                data[:, :, 6:],
                valid,
                self.uid[ix],
                [None] * len(r),
                self.stamps[self.q[ix] - 1],
                None,
                self.city,
                origin=torch.zeros_like(poi),
            )
            yield local, ix, batch


class CityRows(PrefixRows):
    """Resident tensors per city. The NN sees no field of the target except its cutoff."""

    def __init__(self, path, city, device, max_history):
        import torch

        path = Path(path)
        a = read_events(path)
        with np.load(path / "rows.npz") as z:
            q = z["q"]
            sid = z["sid"]
            if not np.array_equal(sid, snapshot_ids(z["cut"], a["t"][q])):
                raise ValueError("snapshot mismatch")
            ids = z["ids"].astype(np.int64)
            for name in ["z", "context", "sid"]:
                setattr(self, name, torch.as_tensor(z[name], device=device))
        keep, allowed, first, audit = visibility(a)
        if not np.all(keep[q]):
            raise ValueError("unseen user or target passed the STHGCN filter")
        for start in range(0, len(q), 4096):
            block = ids[start : start + 4096]
            row, col = np.nonzero(block >= 0)
            cand = block[row, col]
            if not np.all(allowed[cand] & (first[cand] < a["t"][q[start + row]])):
                raise ValueError("unseen candidate in cache")
        self.audit = json.loads((path / "filter.json").read_text())
        for k in (1, 2):
            if audit[PARTS[k]]["kept"] != int((a["part"][q] == k).sum()):
                raise ValueError("query count mismatch")
        self.ids = torch.as_tensor(ids, device=device)
        self.load_prefix(path, a, q, city, device, max_history)
        self.hit = (ids == a["p"][q, None]).any(1)
        self.train = np.flatnonzero((self.part == 0) & self.hit & (ids[:, 1] >= 0))
        if len(self.train) == 0:
            raise ValueError("empty training set")
