"""Beijing place-evidence features φ(x,j) ∈ R^{50} and helpers.

Rebuilds train check-ins / transitions with as_of causality, excluding the
current trail. Used by the LightGBM branch F(x,j).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURE_NAMES = (
    # query–cand relation (8)
    "same",
    "hist_count",
    "same_cat",
    "prefix_len",
    "origin_known",
    "depart_hour",
    "is_weekend",
    "history_size",
    # personal visit / transition (9)
    "user_visit",
    "user_visit_share",
    "user_cat",
    "user_cat_share",
    "user_last",
    "user_arrive",
    "user_depart",
    "user_direct",
    "user_return",
    # time preference (7)
    "last_visit_days",
    "recent10",
    "hour_arrive",
    "min_hour_gap",
    "same_dow",
    "visit_soon",
    "hour_match",
    # space / peers (5)
    "dist_km",
    "min_hist_dist",
    "near_dest",
    "near_hour",
    "peers",
    # global (8)
    "global_pop",
    "indeg",
    "outdeg",
    "last_count",
    "last_share",
    "recent30",
    "depart_hour_g",
    "arrive_hour",
    # direct / reverse / cat→poi (3)
    "direct",
    "back",
    "from_cat",
    # category / origin stats (10)
    "cat_freq",
    "cat_n_poi",
    "cat_avg",
    "cat_to_poi",
    "poi_to_cat",
    "cat_pop_ratio",
    "origin_out",
    "origin_pop",
    "personal_origin",
    "personal_cat_to_cat",
)
assert len(FEATURE_NAMES) == 50

EARTH_RADIUS_KM = 6371.0


def _civil_hour(as_of: int, offset: float) -> float:
    return ((int(as_of) / 3600.0) + float(offset)) % 24.0


def _civil_dow(as_of: int, offset: float) -> int:
    # days since epoch shifted by offset hours
    return int(((int(as_of) + int(offset) * 3600) // 86400) + 4) % 7  # 1970-01-01 Thu


def _xyz_valid(loc_row: np.ndarray) -> bool:
    return bool(loc_row is not None and len(loc_row) >= 7 and float(loc_row[6]) > 0.5)


def _chord_km(a: np.ndarray, b: np.ndarray) -> float:
    return float(EARTH_RADIUS_KM * np.linalg.norm(a[:3] - b[:3]))


@dataclass
class Checkin:
    uid: int
    poi: int
    cat: int
    t: int
    trail_id: str
    xyz: np.ndarray | None
    hour: float
    dow: int


@dataclass
class EvidenceIndex:
    n_poi: int
    n_cat_in: int
    utc_offset_hours: float = 8.0
    checkins: list[Checkin] = field(default_factory=list)
    poi_xyz: np.ndarray | None = None
    poi_xyz_valid: np.ndarray | None = None
    poi_cat: np.ndarray | None = None  # output-id → category input id

    # aggregates filled by rebuild()
    global_pop: np.ndarray | None = None
    indeg: np.ndarray | None = None
    outdeg: np.ndarray | None = None
    cat_freq: np.ndarray | None = None
    cat_n_poi: np.ndarray | None = None

    def rebuild_aggregates(self) -> None:
        self.global_pop = np.zeros(self.n_poi, dtype=np.float32)
        self.indeg = np.zeros(self.n_poi, dtype=np.float32)
        self.outdeg = np.zeros(self.n_poi, dtype=np.float32)
        self.cat_freq = np.zeros(self.n_cat_in, dtype=np.float32)
        poi_of_cat: dict[int, set[int]] = defaultdict(set)
        # sort by time for transitions
        ordered = sorted(self.checkins, key=lambda c: (c.trail_id, c.t))
        prev: dict[str, Checkin] = {}
        for c in ordered:
            if 0 <= c.poi < self.n_poi:
                self.global_pop[c.poi] += 1.0
            if 0 <= c.cat < self.n_cat_in:
                self.cat_freq[c.cat] += 1.0
                if 0 <= c.poi < self.n_poi:
                    poi_of_cat[c.cat].add(c.poi)
            p = prev.get(c.trail_id)
            if p is not None and 0 <= p.poi < self.n_poi and 0 <= c.poi < self.n_poi:
                self.outdeg[p.poi] += 1.0
                self.indeg[c.poi] += 1.0
            prev[c.trail_id] = c
        self.cat_n_poi = np.zeros(self.n_cat_in, dtype=np.float32)
        for cat, pois in poi_of_cat.items():
            self.cat_n_poi[cat] = float(len(pois))

    def visible(self, uid: int, as_of: int, trail_id: str) -> list[Checkin]:
        """Train check-ins with t <= as_of, excluding same user+trail."""
        out = []
        for c in self.checkins:
            if c.t > int(as_of):
                continue
            if c.uid == int(uid) and c.trail_id == str(trail_id):
                continue
            out.append(c)
        return out

    def feature_matrix(
        self,
        *,
        uid: int,
        as_of: int,
        trail_id: str,
        prefix_poi: np.ndarray,
        prefix_cat: np.ndarray,
        prefix_loc: np.ndarray,
        prefix_valid: np.ndarray,
    ) -> np.ndarray:
        """Return [V, 50] features for one query."""
        V = self.n_poi
        feats = np.zeros((V, 50), dtype=np.float32)
        steps = np.where(prefix_valid)[0]
        prefix_len = int(steps.size)
        last_poi = -1
        last_cat = 0
        last_xyz = None
        if prefix_len:
            last = int(steps[-1])
            raw = int(prefix_poi[last])
            last_poi = raw - 2 if raw >= 2 else -1
            last_cat = int(prefix_cat[last])
            if _xyz_valid(prefix_loc[last]):
                last_xyz = prefix_loc[last, :3].astype(np.float32)

        hour = _civil_hour(as_of, self.utc_offset_hours)
        dow = _civil_dow(as_of, self.utc_offset_hours)
        is_weekend = 1.0 if dow >= 5 else 0.0

        vis = self.visible(uid, as_of, trail_id)
        # personal / global caches
        user_visit = np.zeros(V, dtype=np.float32)
        user_cat = np.zeros(self.n_cat_in, dtype=np.float32)
        user_arrive = np.zeros(V, dtype=np.float32)
        user_depart = np.zeros(V, dtype=np.float32)
        user_direct = np.zeros((V, V), dtype=np.float32)
        last_visit_t = np.full(V, -1, dtype=np.int64)
        recent10 = np.zeros(V, dtype=np.float32)
        recent30 = np.zeros(V, dtype=np.float32)
        hour_arrive = np.zeros(V, dtype=np.float32)
        same_dow = np.zeros(V, dtype=np.float32)
        visit_soon = np.zeros(V, dtype=np.float32)
        peers = np.zeros(V, dtype=np.float32)
        last_count = np.zeros(V, dtype=np.float32)
        depart_hour_g = np.zeros(V, dtype=np.float32)
        arrive_hour_g = np.zeros(V, dtype=np.float32)
        direct_g = np.zeros((V, V), dtype=np.float32)
        from_cat = np.zeros((self.n_cat_in, V), dtype=np.float32)
        cat_to_cat = np.zeros((self.n_cat_in, self.n_cat_in), dtype=np.float32)
        personal_cat_to_cat = np.zeros((self.n_cat_in, self.n_cat_in), dtype=np.float32)

        # trail-last markers among visible (approx: last check-in per trail)
        trail_last: dict[str, Checkin] = {}
        for c in sorted(vis, key=lambda x: x.t):
            trail_last[c.trail_id] = c

        for c in vis:
            if 0 <= c.poi < V:
                if c.uid == uid:
                    user_visit[c.poi] += 1.0
                    last_visit_t[c.poi] = max(int(last_visit_t[c.poi]), int(c.t))
                    age = max(0, int(as_of) - int(c.t))
                    recent10[c.poi] += np.exp(-age / (10 * 86400))
                    if abs(c.hour - hour) <= 2.0 or abs(c.hour - hour) >= 22.0:
                        hour_arrive[c.poi] += 1.0
                    if int(c.dow) == int(dow):
                        same_dow[c.poi] += 1.0
                    # visit_soon: historical clock within 3h of current
                    dh = min(abs(c.hour - hour), 24 - abs(c.hour - hour))
                    if dh <= 3.0:
                        visit_soon[c.poi] += 1.0
                recent30[c.poi] += np.exp(-max(0, int(as_of) - int(c.t)) / (30 * 86400))
            if c.uid == uid and 0 <= c.cat < self.n_cat_in:
                user_cat[c.cat] += 1.0

        # transitions from visible
        by_trail: dict[str, list[Checkin]] = defaultdict(list)
        for c in vis:
            by_trail[c.trail_id].append(c)
        for tid, rows in by_trail.items():
            rows = sorted(rows, key=lambda x: x.t)
            for a, b in zip(rows, rows[1:]):
                if 0 <= a.poi < V and 0 <= b.poi < V:
                    direct_g[a.poi, b.poi] += 1.0
                    if a.uid == uid:
                        user_direct[a.poi, b.poi] += 1.0
                        user_depart[a.poi] += 1.0
                        user_arrive[b.poi] += 1.0
                    if abs(a.hour - hour) <= 2.0 or abs(a.hour - hour) >= 22.0:
                        depart_hour_g[b.poi] += 1.0
                    if abs(b.hour - hour) <= 2.0 or abs(b.hour - hour) >= 22.0:
                        arrive_hour_g[b.poi] += 1.0
                if 0 <= a.cat < self.n_cat_in and 0 <= b.poi < V:
                    from_cat[a.cat, b.poi] += 1.0
                if 0 <= a.cat < self.n_cat_in and 0 <= b.cat < self.n_cat_in:
                    cat_to_cat[a.cat, b.cat] += 1.0
                    if a.uid == uid:
                        personal_cat_to_cat[a.cat, b.cat] += 1.0

        for c in trail_last.values():
            if 0 <= c.poi < V:
                last_count[c.poi] += 1.0

        # peers: other users who visited last_poi and also j
        if last_poi >= 0:
            users_at_origin = {c.uid for c in vis if c.poi == last_poi and c.uid != uid}
            user_pois: dict[int, set[int]] = defaultdict(set)
            for c in vis:
                if c.uid in users_at_origin and 0 <= c.poi < V:
                    user_pois[c.uid].add(c.poi)
            for pois in user_pois.values():
                for j in pois:
                    peers[j] += 1.0

        # near destinations from other origins within 1km of last
        near_dest = np.zeros(V, dtype=np.float32)
        near_hour = np.zeros(V, dtype=np.float32)
        if last_xyz is not None and self.poi_xyz is not None:
            for c in vis:
                if c.uid == uid or c.xyz is None or c.poi == last_poi:
                    continue
                if float(np.linalg.norm(c.xyz - last_xyz)) * EARTH_RADIUS_KM <= 1.0:
                    # count their next? approximate: count their visits as dest affinity
                    near_dest[c.poi] += 1.0
                    if abs(c.hour - hour) <= 2.0 or abs(c.hour - hour) >= 22.0:
                        near_hour[c.poi] += 1.0

        # prefix hist counts
        hist_count = np.zeros(V, dtype=np.float32)
        for idx in steps:
            raw = int(prefix_poi[idx])
            if raw >= 2:
                hist_count[raw - 2] += 1.0

        user_visit_sum = float(user_visit.sum()) + 1e-6
        user_cat_sum = float(user_cat.sum()) + 1e-6
        last_sum = float(last_count.sum()) + 1e-6
        # Dynamic counts use the same visible set as other features (no full-train leak).
        gpop = np.zeros(V, dtype=np.float32)
        indeg = np.zeros(V, dtype=np.float32)
        outdeg = np.zeros(V, dtype=np.float32)
        cat_freq = np.zeros(self.n_cat_in, dtype=np.float32)
        for c in vis:
            if 0 <= c.poi < V:
                gpop[c.poi] += 1.0
            if 0 <= c.cat < self.n_cat_in:
                cat_freq[c.cat] += 1.0
        for rows in by_trail.values():
            ordered = sorted(rows, key=lambda x: x.t)
            for a, b in zip(ordered, ordered[1:]):
                if 0 <= a.poi < V and 0 <= b.poi < V:
                    outdeg[a.poi] += 1.0
                    indeg[b.poi] += 1.0
        # Static vocab size per category (not time-varying).
        cat_n_poi = self.cat_n_poi if self.cat_n_poi is not None else np.ones(self.n_cat_in, dtype=np.float32)

        for j in range(V):
            cj = int(self.poi_cat[j]) if self.poi_cat is not None else 0
            row = feats[j]
            # 0..7
            row[0] = 1.0 if j == last_poi else 0.0
            row[1] = hist_count[j]
            row[2] = 1.0 if cj == last_cat and last_cat > 0 else 0.0
            row[3] = float(prefix_len)
            row[4] = 1.0 if last_poi >= 0 else 0.0
            row[5] = hour
            row[6] = is_weekend
            row[7] = float(len(vis))
            # 8..16
            row[8] = user_visit[j]
            row[9] = user_visit[j] / user_visit_sum
            row[10] = user_cat[cj] if 0 <= cj < self.n_cat_in else 0.0
            row[11] = (user_cat[cj] / user_cat_sum) if 0 <= cj < self.n_cat_in else 0.0
            row[12] = 1.0 if last_poi >= 0 and user_direct[last_poi, j] > 0 else user_visit[j]  # last affinity
            row[13] = user_arrive[j]
            row[14] = user_depart[j]
            row[15] = user_direct[last_poi, j] if last_poi >= 0 else 0.0
            row[16] = user_direct[j, last_poi] if last_poi >= 0 else 0.0
            # 17..23
            if last_visit_t[j] >= 0:
                row[17] = (int(as_of) - int(last_visit_t[j])) / 86400.0
            else:
                row[17] = 365.0
            row[18] = recent10[j]
            row[19] = hour_arrive[j]
            row[20] = row[17]  # proxy min hour gap days
            row[21] = same_dow[j]
            row[22] = visit_soon[j]
            row[23] = hour_arrive[j]
            # 24..28
            if last_xyz is not None and self.poi_xyz is not None and self.poi_xyz_valid is not None and self.poi_xyz_valid[j]:
                row[24] = _chord_km(last_xyz, self.poi_xyz[j])
            else:
                row[24] = 5.0 if last_poi >= 0 else 0.0
            # min dist to personal history
            min_d = 1e3
            if self.poi_xyz is not None and self.poi_xyz_valid is not None:
                for i_poi, cnt in enumerate(user_visit):
                    if cnt <= 0 or not self.poi_xyz_valid[i_poi] or not self.poi_xyz_valid[j]:
                        continue
                    min_d = min(min_d, _chord_km(self.poi_xyz[i_poi], self.poi_xyz[j]))
            row[25] = min_d if min_d < 1e3 else 0.0
            row[26] = near_dest[j]
            row[27] = near_hour[j]
            row[28] = peers[j]
            # 29..36
            row[29] = gpop[j]
            row[30] = indeg[j]
            row[31] = outdeg[j]
            row[32] = last_count[j]
            row[33] = last_count[j] / last_sum
            row[34] = recent30[j]
            row[35] = depart_hour_g[j]
            row[36] = arrive_hour_g[j]
            # 37..39
            row[37] = direct_g[last_poi, j] if last_poi >= 0 else 0.0
            row[38] = direct_g[j, last_poi] if last_poi >= 0 else 0.0
            row[39] = from_cat[last_cat, j] if 0 <= last_cat < self.n_cat_in else 0.0
            # 40..49
            row[40] = cat_freq[cj] if 0 <= cj < self.n_cat_in else 0.0
            row[41] = cat_n_poi[cj] if 0 <= cj < self.n_cat_in else 0.0
            row[42] = (cat_freq[cj] / max(cat_n_poi[cj], 1.0)) if 0 <= cj < self.n_cat_in else 0.0
            row[43] = from_cat[last_cat, j] if 0 <= last_cat < self.n_cat_in else 0.0
            row[44] = 0.0
            if last_poi >= 0 and self.poi_cat is not None:
                row[44] = float(np.sum(from_cat[:, j]))  # coarse poi←cats
            row[45] = (gpop[j] / max(row[40], 1.0)) if row[40] > 0 else 0.0
            row[46] = outdeg[last_poi] if last_poi >= 0 else 0.0
            row[47] = gpop[last_poi] if last_poi >= 0 else 0.0
            row[48] = user_depart[last_poi] if last_poi >= 0 else 0.0
            row[49] = (
                personal_cat_to_cat[last_cat, cj]
                if 0 <= last_cat < self.n_cat_in and 0 <= cj < self.n_cat_in
                else 0.0
            )
        return feats


def build_evidence_from_examples(
    train_examples: list[dict],
    *,
    n_poi: int,
    n_cat_in: int,
    utc_offset_hours: float,
) -> EvidenceIndex:
    """Build check-ins once per trail: start + each target arrival (no prefix rewrite).

    Group by (uid, trail_id). Emit the first history POI at ``as_of`` of the first
    prefix, then each destination at ``target_time``. Do not copy full history for
    every prefix (that previously duplicated Tokyo/Beijing check-ins ~1.6×).
    Target category stays unknown (0) — do not fill with the departure category.
    """
    idx = EvidenceIndex(n_poi=n_poi, n_cat_in=n_cat_in, utc_offset_hours=utc_offset_hours)
    poi_xyz = np.zeros((n_poi, 3), dtype=np.float32)
    poi_xyz_valid = np.zeros((n_poi,), dtype=np.bool_)
    poi_cat = np.zeros((n_poi,), dtype=np.int64)

    def _maybe_xyz(loc, t_i):
        if loc.ndim != 2 or loc.shape[0] <= t_i or loc.shape[1] < 7:
            return None, False
        valid = bool(float(loc[t_i, 6]) > 0.5)
        xyz = loc[t_i, :3].astype(np.float32) if valid else None
        return xyz, valid

    def _note_poi(poi_out, cat_in, xyz, valid_xyz):
        if 0 <= poi_out < n_poi and valid_xyz and xyz is not None:
            poi_xyz[poi_out] = np.asarray(xyz, dtype=np.float32)
            poi_xyz_valid[poi_out] = True
        if 0 <= poi_out < n_poi and int(cat_in) > 0:
            poi_cat[poi_out] = int(cat_in)

    def _add_checkin(uid, poi_out, cat_in, t, trail_id, xyz, valid_xyz):
        hour = _civil_hour(t, utc_offset_hours)
        dow = _civil_dow(t, utc_offset_hours)
        idx.checkins.append(
            Checkin(
                uid=int(uid),
                poi=int(poi_out),
                cat=int(cat_in),
                t=int(t),
                trail_id=str(trail_id),
                xyz=None if not valid_xyz else np.asarray(xyz, dtype=np.float32),
                hour=hour,
                dow=dow,
            )
        )
        _note_poi(poi_out, cat_in, xyz, valid_xyz)

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for ex in train_examples:
        grouped[(int(ex["uid"]), str(ex["trail_id"]))].append(ex)

    for (uid, trail), rows in grouped.items():
        rows = sorted(rows, key=lambda e: int(e.get("target_index", 0)))
        first = rows[0]
        poi = np.asarray(first["poi"])
        cat = np.asarray(first["category"])
        loc = np.asarray(first["loc"])
        # Harvest static coords/cats from history without re-emitting every step.
        for t_i in range(len(poi)):
            raw = int(poi[t_i])
            if raw < 2:
                continue
            xyz, valid = _maybe_xyz(loc, t_i)
            _note_poi(raw - 2, int(cat[t_i]) if t_i < len(cat) else 0, xyz, valid)
        # One trail-start check-in (first history POI).
        if len(poi) and int(poi[0]) >= 2:
            xyz, valid = _maybe_xyz(loc, 0)
            _add_checkin(
                uid,
                int(poi[0]) - 2,
                int(cat[0]) if len(cat) else 0,
                int(first["as_of"]),
                trail,
                xyz,
                valid,
            )
        for e in rows:
            y = int(e["y"])
            tt = int(e.get("target_time", int(e["as_of"]) + 1))
            _add_checkin(uid, y, 0, tt, trail, None, False)

    idx.poi_xyz = poi_xyz
    idx.poi_xyz_valid = poi_xyz_valid
    idx.poi_cat = poi_cat
    idx.rebuild_aggregates()
    return idx


def save_evidence_meta(index: EvidenceIndex, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        n_poi=index.n_poi,
        n_cat_in=index.n_cat_in,
        utc_offset_hours=index.utc_offset_hours,
        poi_xyz=index.poi_xyz,
        poi_xyz_valid=index.poi_xyz_valid,
        poi_cat=index.poi_cat,
        global_pop=index.global_pop,
        indeg=index.indeg,
        outdeg=index.outdeg,
        cat_freq=index.cat_freq,
        cat_n_poi=index.cat_n_poi,
        # store checkins as parallel arrays
        c_uid=np.array([c.uid for c in index.checkins], dtype=np.int64),
        c_poi=np.array([c.poi for c in index.checkins], dtype=np.int64),
        c_cat=np.array([c.cat for c in index.checkins], dtype=np.int64),
        c_t=np.array([c.t for c in index.checkins], dtype=np.int64),
        c_trail=np.array([c.trail_id for c in index.checkins], dtype=object),
        c_hour=np.array([c.hour for c in index.checkins], dtype=np.float32),
        c_dow=np.array([c.dow for c in index.checkins], dtype=np.int64),
        c_xyz=np.stack(
            [c.xyz if c.xyz is not None else np.zeros(3, dtype=np.float32) for c in index.checkins],
            axis=0,
        )
        if index.checkins
        else np.zeros((0, 3), dtype=np.float32),
        c_xyz_valid=np.array([c.xyz is not None for c in index.checkins], dtype=np.bool_),
        feature_names=np.array(FEATURE_NAMES),
    )


def load_evidence_meta(path: Path) -> EvidenceIndex:
    blob = np.load(Path(path), allow_pickle=True)
    idx = EvidenceIndex(
        n_poi=int(blob["n_poi"]),
        n_cat_in=int(blob["n_cat_in"]),
        utc_offset_hours=float(blob["utc_offset_hours"]),
    )
    idx.poi_xyz = blob["poi_xyz"].astype(np.float32)
    idx.poi_xyz_valid = blob["poi_xyz_valid"].astype(np.bool_)
    idx.poi_cat = blob["poi_cat"].astype(np.int64)
    idx.global_pop = blob["global_pop"].astype(np.float32)
    idx.indeg = blob["indeg"].astype(np.float32)
    idx.outdeg = blob["outdeg"].astype(np.float32)
    idx.cat_freq = blob["cat_freq"].astype(np.float32)
    idx.cat_n_poi = blob["cat_n_poi"].astype(np.float32)
    trails = blob["c_trail"].tolist()
    xyz = blob["c_xyz"]
    valid = blob["c_xyz_valid"]
    for i in range(len(trails)):
        idx.checkins.append(
            Checkin(
                uid=int(blob["c_uid"][i]),
                poi=int(blob["c_poi"][i]),
                cat=int(blob["c_cat"][i]),
                t=int(blob["c_t"][i]),
                trail_id=str(trails[i]),
                xyz=xyz[i].astype(np.float32) if bool(valid[i]) else None,
                hour=float(blob["c_hour"][i]),
                dow=int(blob["c_dow"][i]),
            )
        )
    return idx
