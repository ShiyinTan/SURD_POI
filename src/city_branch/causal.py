"""Train-only, timestamped inputs to Depart and Pref. Query cutoffs are inclusive."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from src.city_branch.departure import DepartEvent, DepartModel, tokyo_hour_bin
from src.city_branch.events import _last_step
from src.city_branch.user_preference import PrefEvent, UserPreference

TIME_POLICY = "train_as_of_v1"
_VISIT = np.dtype([
    ("time", "<i8"), ("uid", "<i8"), ("y", "<i8"), ("start", "?"),
    ("origin", "<i8"), ("cat", "<i8"), ("hour", "<i8"),
    ("xyz", "<f4", (3,)), ("valid", "?"),
])


def validate_history(cfg: dict) -> None:
    """A clamped as_of cannot make a prefix containing future events safe."""
    if cfg.get("test_context") == "causal_all" and cfg.get("causal_widen_history", True) and (
        cfg.get("causal_train_val_mode", "include_all") != "strict_time"
    ):
        raise ValueError("unbounded merged history is unsafe for Depart/Pref; prepare with test_context=train")


def train_visits(examples: list[dict], n_poi: int, utc_offset_hours: float) -> np.ndarray:
    """Keep trail order for the independent Pref fits. Store each arrival only once.

    An example observes its origin at as_of but does not reveal y until target_time.
    Never infer an end-of-trail flag or use a complete-data coordinate table.
    """
    trails = defaultdict(list)
    for ex in examples:
        if ex.get("split", "train") != "train" or np.any(np.asarray(ex.get("hist_origin", 0)) != 0):
            raise ValueError("Depart/Pref require train-only, unmerged training histories")
        if "target_time" not in ex or "as_of" not in ex or int(ex["target_time"]) < int(ex["as_of"]):
            raise ValueError("Depart/Pref require valid as_of and target_time")
        trails[int(ex["uid"]), str(ex["trail_id"])].append(ex)

    rows = []
    for (uid, _), group in sorted(trails.items()):
        group.sort(key=lambda ex: int(ex.get("target_index", len(ex["poi"]))))
        for i, ex in enumerate(group):
            src, cat, xyz = _last_step(ex)
            t = int(ex["as_of"])
            hour = tokyo_hour_bin(t, utc_offset_hours)
            coords = xyz if xyz is not None else (0., 0., 0.)
            # Only a genuine first prefix dates the trail start. A truncated or
            # last-only prefix does not tell us when its first POI was visited.
            if i == 0 and len(ex["poi"]) == 1 and int(ex.get("target_index", 1)) <= 1 and src >= 0:
                rows.append((t, uid, src, True, -1, 0, hour, coords, xyz is not None))
            rows.append((int(ex["target_time"]), uid, int(ex["y"]), False,
                         src, cat, hour, coords, xyz is not None))
    visits = np.array(rows, dtype=_VISIT)
    if np.any((visits["y"] < 0) | (visits["y"] >= n_poi) | (visits["origin"] >= n_poi)):
        raise ValueError("training POI outside the output vocabulary")
    return visits


def _read(path: Path, kind: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        if str(z.get("time_policy", "")) != TIME_POLICY or str(z.get("kind", "")) != kind:
            raise ValueError(f"stale {kind} artifact {path}; rerun scripts/fit_city_branch.py --depart --pref")
        data = {}
        for key in z.files:
            if key not in ("time_policy", "kind"):
                a = z[key]
                data[key] = a.item() if a.ndim == 0 else a
        return data


class CausalPreference:
    """A user's SGD row is independent of every other row. Refit just the visible visits."""

    def __init__(self, visits: np.ndarray, n_user: int, n_poi: int):
        self.n_user, self.n_poi = n_user, n_poi
        self.visits = visits[["time", "uid", "y"]].astype(
            np.dtype([("time", "<i8"), ("uid", "<i8"), ("y", "<i8")])
        )
        self.by_user = defaultdict(list)
        for t, u, y in self.visits:
            self.by_user[int(u)].append((int(t), PrefEvent(1, int(y))))

    def scores(self, uids: np.ndarray, as_of: np.ndarray) -> np.ndarray:
        out = np.zeros((len(uids), self.n_poi), dtype=np.float32)
        for i, uid in enumerate(uids):
            if 0 < int(uid) < self.n_user:
                events = [e for t, e in self.by_user.get(int(uid), ()) if t <= int(as_of[i])]
                if events:
                    model = UserPreference(2, self.n_poi)
                    model.fit(events)
                    out[i] = model.M[1]
        return out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, time_policy=TIME_POLICY, kind="pref", visits=self.visits,
                            n_poi=self.n_poi, n_user=self.n_user)

    @classmethod
    def load(cls, path: Path):
        return cls(**_read(path, "pref"))


class CausalDepart:
    """A single chronological AdaGrad pass. Rewind all parameters when the cutoff moves back."""

    def __init__(self, visits: np.ndarray, n_user: int, n_poi: int, n_cat_in: int,
                 utc_offset_hours: float):
        self.n_user, self.n_poi = n_user, n_poi
        self.n_cat_in, self.utc_offset_hours = n_cat_in, utc_offset_hours
        self.visits = visits[np.argsort(visits["time"], kind="stable")]
        self.times = self.visits["time"].copy()
        self.model = None
        self.acc = None
        self.cursor = 0
        self._pending = deque()
        self._ready = {}

    @staticmethod
    def _key(t, uid, src, cat, xyz):
        pos = None if xyz is None else np.asarray(xyz, dtype=np.float32).tobytes()
        return int(t), int(uid), int(src), int(cat), pos

    def plan(self, examples: list[dict]) -> None:
        """Schedule only input fields. Keep PPT batching and output order unchanged.

        Batches are sorted by target_time, which can differ from as_of. Score
        earlier pending queries before advancing past them, releasing rows as
        they are consumed. A cache miss always falls back to causal replay.
        """
        self._ready.clear()
        keys = (self._key(ex["as_of"], ex["uid"], *_last_step(ex)) for ex in examples)
        self._pending = deque(sorted(keys, key=lambda k: k[0]))

    def _advance(self, cutoff: int) -> DepartModel:
        end = int(np.searchsorted(self.times, cutoff, side="right"))
        if self.model is None or end < self.cursor:
            # Drop both large tables before allocating a new replay state.
            self.model = None
            self.acc = None
            self.model = DepartModel(self.n_poi, self.n_user, self.n_cat_in,
                                     utc_offset_hours=self.utc_offset_hours, epochs=1)
            self.acc = self.model.new_accumulators()
            self.cursor = 0
        model = self.model
        for row in self.visits[self.cursor:end]:
            start, src, y = bool(row["start"]), int(row["origin"]), int(row["y"])
            xyz = row["xyz"] if row["valid"] else None
            # A start supplies its own coordinate. For a transfer release the
            # origin coordinate only when the transfer has actually completed.
            poi = y if start else src
            if poi >= 0 and xyz is not None:
                model.poi_xyz[poi] = xyz
                model.poi_xyz_valid[poi] = True
            ev = DepartEvent(int(row["uid"]), y, 0.35 if start else 1.0, src,
                             int(row["cat"]), int(row["hour"]), xyz, src >= 0)
            model.update_event(ev, self.acc, model.eta0)
            self.cursor += 1
        return model

    def _score(self, key):
        t, uid, src, cat, pos = key
        xyz = None if pos is None else np.frombuffer(pos, dtype=np.float32)
        query = DepartEvent(uid, 0, 1.0, src, cat, tokyo_hour_bin(t, self.utc_offset_hours),
                            xyz, src >= 0)
        return self._advance(t)._logits_one(query)

    def predict_queries(self, uids, last_poi, last_cat, as_of, last_xyz, last_xyz_valid):
        out = np.empty((len(uids), self.n_poi), dtype=np.float32)
        for i in np.argsort(as_of, kind="stable"):
            xyz = last_xyz[i] if last_xyz_valid[i] else None
            key = self._key(as_of[i], uids[i], last_poi[i], last_cat[i], xyz)
            while self._pending and self._pending[0][0] <= key[0]:
                earlier = self._pending.popleft()
                if len(self._ready) * out.strides[0] < 32 * 1024**2:
                    self._ready[earlier] = self._score(earlier)
            scores = self._ready.pop(key, None)
            out[i] = self._score(key) if scores is None else scores
        return out

    def save(self, path: Path) -> None:
        np.savez_compressed(path, time_policy=TIME_POLICY, kind="depart", visits=self.visits,
                            n_poi=self.n_poi, n_user=self.n_user, n_cat_in=self.n_cat_in,
                            utc_offset_hours=self.utc_offset_hours)

    @classmethod
    def load(cls, path: Path):
        return cls(**_read(path, "depart"))
