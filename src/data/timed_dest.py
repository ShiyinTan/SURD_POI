"""Personal timed-destination index (train-prefix next hops).

Each train example contributes one directed record (u, i, j, t_d, t_a):
  i / t_d = true last history check-in and its time (as_of)
  j / t_a = label y and target_time

Query at (u, as_of, hour): count destinations j with t_a <= as_of and
circular hour distance d24(h(t_d), hour) <= window. Feature H_j = log1p(count).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.data.signals import civil_hour


def _true_last_output_id(poi_ids) -> int:
    """Output-id of the last history step, or -1 if PAD/UNK/empty."""
    if poi_ids is None or len(poi_ids) == 0:
        return -1
    venue = int(poi_ids[-1])
    return venue - 2 if venue >= 2 else -1


def build_timed_dest_records(examples_train, offset_hours: float):
    """Build parallel arrays from train prefix examples (order preserved for sort)."""
    uids = []
    t_arrive = []
    t_depart = []
    dest = []
    depart_hour = []
    for ex in examples_train:
        y = int(ex["y"])
        if y < 0:
            continue
        uids.append(int(ex["uid"]))
        t_arrive.append(int(ex["target_time"]))
        td = int(ex["as_of"])
        t_depart.append(td)
        dest.append(y)
        depart_hour.append(civil_hour(td, offset_hours))
    if not uids:
        empty = np.zeros(0, dtype=np.int64)
        return {
            "uid": empty,
            "t_arrive": empty,
            "t_depart": empty,
            "dest": empty,
            "depart_hour": empty.astype(np.int16),
            "offset_hours": float(offset_hours),
            "n_records": 0,
        }
    uid = np.asarray(uids, dtype=np.int64)
    ta = np.asarray(t_arrive, dtype=np.int64)
    td = np.asarray(t_depart, dtype=np.int64)
    dst = np.asarray(dest, dtype=np.int64)
    dh = np.asarray(depart_hour, dtype=np.int16)
    order = np.lexsort((ta, uid))
    return {
        "uid": uid[order],
        "t_arrive": ta[order],
        "t_depart": td[order],
        "dest": dst[order],
        "depart_hour": dh[order],
        "offset_hours": float(offset_hours),
        "n_records": int(uid.size),
    }


def save_timed_dest(path, payload):
    path = Path(path)
    np.savez_compressed(
        path,
        uid=payload["uid"],
        t_arrive=payload["t_arrive"],
        t_depart=payload["t_depart"],
        dest=payload["dest"],
        depart_hour=payload["depart_hour"],
        offset_hours=np.float64(payload["offset_hours"]),
        n_records=np.int64(payload["n_records"]),
    )


def load_timed_dest(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as blob:
        uid = blob["uid"]
        return TimedDestIndex(
            uid=uid,
            t_arrive=blob["t_arrive"],
            t_depart=blob["t_depart"],
            dest=blob["dest"],
            depart_hour=blob["depart_hour"],
            offset_hours=float(blob["offset_hours"]),
        )


def _hour_dist(a, b) -> int:
    d = abs(int(a) - int(b)) % 24
    return min(d, 24 - d)


class TimedDestIndex:
    """Per-user sorted (by t_arrive) personal next-hop table."""

    def __init__(self, uid, t_arrive, t_depart, dest, depart_hour, offset_hours):
        self.uid = np.asarray(uid, dtype=np.int64)
        self.t_arrive = np.asarray(t_arrive, dtype=np.int64)
        self.t_depart = np.asarray(t_depart, dtype=np.int64)
        self.dest = np.asarray(dest, dtype=np.int64)
        self.depart_hour = np.asarray(depart_hour, dtype=np.int16)
        self.offset_hours = float(offset_hours)
        self._user_ranges = self._build_ranges()

    def _build_ranges(self):
        ranges = {}
        if self.uid.size == 0:
            return ranges
        starts = np.flatnonzero(np.r_[True, self.uid[1:] != self.uid[:-1]])
        ends = np.r_[starts[1:], self.uid.size]
        for s, e in zip(starts, ends):
            ranges[int(self.uid[s])] = (int(s), int(e))
        return ranges

    def log1p_counts(self, uid: int, as_of: int, query_hour: int, n_poi: int, window: int = 2):
        """Dense float32 log1p destination counts for one query."""
        out = np.zeros(int(n_poi), dtype=np.float32)
        span = self._user_ranges.get(int(uid))
        if span is None:
            return out
        start, end = span
        # Records with t_arrive <= as_of (sorted by t_arrive within user).
        k = int(np.searchsorted(self.t_arrive[start:end], int(as_of), side="right"))
        if k <= 0:
            return out
        hours = self.depart_hour[start : start + k]
        dests = self.dest[start : start + k]
        qh = int(query_hour) % 24
        w = int(window)
        for h, j in zip(hours, dests):
            if _hour_dist(int(h), qh) <= w and 0 <= int(j) < n_poi:
                out[int(j)] += 1.0
        return np.log1p(out).astype(np.float32)


def timed_dest_path(data_dir) -> Path:
    return Path(data_dir) / "timed_dest.npz"
