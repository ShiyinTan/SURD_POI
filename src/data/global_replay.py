"""Create an unfiltered event tape and a separate, closed-world query ledger.

The POI output indices match CityVocab. Unknown users and unknown venues get
their own distinct indices in the observation tape. They never share UNK.
"""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
REVISIONS = json.loads((ROOT / "configs/global_revisions.json").read_text())
PARTS = ("train", "validation", "test")
FIELDS = ["user_id", "trail_id", "venue_id", "timestamp", "venue_category_id", "latitude", "longitude"]


def read_city(city, raw=None):
    if city not in REVISIONS:
        raise ValueError("unknown city")
    cfg = yaml.safe_load((ROOT / "configs" / city / "base.yaml").read_text())
    if raw:
        return [pd.read_parquet(Path(raw) / f"tab_{city}_{s}.parquet", columns=FIELDS) for s in PARTS]
    from datasets import load_dataset

    ds = load_dataset(cfg["dataset_id"], "tabular", revision=REVISIONS[city])
    return [ds[s].select_columns(FIELDS).to_pandas() for s in PARTS]


def encode(values, train):
    known = np.unique(values[train])
    other = np.setdiff1d(np.unique(values), known, assume_unique=True)
    ids = pd.Index(np.concatenate([known, other])).get_indexer(values)
    return ids, len(known)


def ledger(city, frames):
    # Time is recorded as local civil seconds. The offset is constant per city.
    df = pd.concat([f[FIELDS].assign(part=k) for k, f in enumerate(frames)], ignore_index=True)
    df.timestamp = pd.to_datetime(df.timestamp)
    df.trail_id = df.trail_id.astype(str)
    df.venue_category_id = df.venue_category_id.fillna("").astype(str)
    keys = ["user_id", "trail_id"]
    if df.groupby(keys, sort=False).part.nunique().max() > 1:
        raise ValueError("ambiguous trail shared by multiple partitions")
    df = (
        df.sort_values(keys + ["timestamp"], kind="stable")
        .drop_duplicates(FIELDS)
        .reset_index(drop=True)
    )
    part = df.part.to_numpy()
    p, n = encode(df.venue_id.to_numpy(), part == 0)
    u, nu = encode(df.user_id.to_numpy(), part == 0)
    cat, category = pd.factorize(df.venue_category_id, sort=True)
    t = df.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")
    trail = df.groupby(keys, sort=False).ngroup().to_numpy()
    # The test/validation ledger follows massive_steps.build_split(last_only).
    # Every valid train prefix is available. Fit on a uniform sample of terminal transfers.
    i = np.arange(len(df))
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(trail) != 0], i, 0))
    slot = i - start
    end = np.r_[np.diff(trail) != 0, True]
    tie = (slot > 0) & (t == np.roll(t, 1))
    ambiguous = tie | np.r_[tie[1:], False]
    last_tie = np.maximum.accumulate(np.where(ambiguous, i, -1))
    valid = (slot > 0) & (last_tie < np.maximum(start, i - 50))
    selected = valid & end & (p < n) & (u < nu)
    # Exclude ambiguous transitions from the joint table, not from the observation tape.
    edge = (slot > 0) & ~ambiguous & ~np.roll(ambiguous, 1)
    lat, lon = [df[key].to_numpy(dtype=float) for key in ("latitude", "longitude")]
    ok = (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    a, b = np.radians(lat), np.radians(lon)
    xyz = np.column_stack((np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)))
    xyz[~ok] = np.nan
    q = i[selected]
    uid = df.user_id.to_numpy()
    tr = df.trail_id.to_numpy()
    event_keys = np.asarray([f"{city}|{PARTS[part[j]]}|{uid[j]}|{tr[j]}|{slot[j]}" for j in q])
    # Canonical evaluation order also matches the previous route experiment.
    order = np.lexsort((event_keys, t[q - 1], part[q]))
    q, event_keys = q[order], event_keys[order]
    output = dict(
        p=p,
        u=u,
        c=cat,
        t=t,
        trip=trail,
        slot=slot,
        edge=edge,
        part=part,
        xyz=xyz,
        q=q,
        n_train_poi=n,
        n_train_user=nu,
        raw_poi=df.venue_id.to_numpy(),
        raw_cat=np.asarray(category, dtype=str),
        valid=valid,
        ambiguous=ambiguous,
    )
    for k, name in enumerate(PARTS):
        data = "\n".join(event_keys[part[q] == k])
        output[name + "_hash"] = hashlib.sha256(data.encode()).hexdigest()
    return output


def prepare(city, out, raw=None, *, verbose=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    a = ledger(city, read_city(city, raw))
    np.savez(out / "events.npz", **a)
    if verbose:
        print(city, len(a["p"]), np.bincount(a["part"][a["q"]], minlength=3), flush=True)
    return a


def audit(a):
    """Coverage of the timing contract. No filtering of the observation tape by query eligibility."""
    t, part, u, q = (a[k] for k in ("t", "part", "u", "q"))
    stats = {}
    for k, name in enumerate(PARTS):
        r = q[part[q] == k]
        if not len(r):
            continue
        cut = t[r]
        windows = []
        user_min = []
        for s in range(3):
            order = np.sort(t[part == s])
            windows.append(np.searchsorted(order, cut, side="left"))
            earliest = np.full(int(u.max()) + 1, np.iinfo(np.int64).max, dtype="i8")
            np.minimum.at(earliest, u[part == s], t[part == s])
            user_min.append(earliest[u[r]] < cut)
        vals = np.stack(windows)
        visible = np.searchsorted(np.sort(t), cut, side="left")
        if not np.array_equal(visible, vals.sum(0)):
            raise RuntimeError("partition audit mismatch")
        train = np.sort(t[part == 0])
        previous = np.searchsorted(train, t[r - 1], side="right")
        stats[name] = dict(
            n=int(len(r)),
            prior_event_mean=visible.mean().item(),
            prior_val_mean=windows[1].mean().item(),
            prior_test_mean=windows[2].mean().item(),
            prior_train_mean=windows[0].mean().item(),
            excluded_train_mean=(len(train) - windows[0]).mean().item(),
            with_later_or_tied_train=int(np.sum(len(train) > windows[0])),
            train_added_in_gap_mean=(windows[0] - previous).mean().item(),
            gap_median_minutes=float(np.median(cut - t[r - 1]) / 60),
            with_prior_heldout_user=int((user_min[1] | user_min[2]).sum()),
            with_prior_heldout=int(((windows[1] + windows[2]) > 0).sum()),
            with_prior_test=int((windows[2] > 0).sum()),
        )
    return stats
