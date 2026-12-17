"""Beijing place-evidence features φ(x,j) ∈ R^{50} and helpers.

Rebuilds train check-ins / transfers once per trail with real times, then
computes query features from the as_of-visible set (excluding the current
(uid, trail)). Used by the LightGBM branch F(x,j).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FEATURE_VERSION = 2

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
    "user_ends",
    "user_arrive",
    "user_depart",
    "user_direct",
    "user_return",
    # time preference (7)
    "last_visit_days",
    "recent10",
    "hour_depart_match",
    "min_depart_hour_gap",
    "min_arrive_hour_gap",
    "same_dow",
    "visit_soon",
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
    "cat_to_cat",
    "poi_to_cat",
    "cat_pop_ratio",
    "origin_out",
    "origin_pop",
    "personal_origin",
    "personal_cat_to_cat",
)
assert len(FEATURE_NAMES) == 50

EARTH_RADIUS_KM = 6371.0


def _hour_gap(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2))
    return float(min(d, 24.0 - d))


def _civil_hour(as_of: int, offset: float) -> float:
    return ((int(as_of) / 3600.0) + float(offset)) % 24.0


def _civil_dow(as_of: int, offset: float) -> int:
    """Local Monday=0 … Sunday=6 (weekend when >= 5)."""
    local = int(as_of) + int(round(float(offset) * 3600.0))
    # 1970-01-01 Thursday → weekday 3 with Monday=0
    return int((local // 86400) + 3) % 7


def _xyz_valid(loc_row: np.ndarray) -> bool:
    return bool(loc_row is not None and len(loc_row) >= 7 and float(loc_row[6]) > 0.5)


def _chord_km(a: np.ndarray, b: np.ndarray) -> float:
    return float(EARTH_RADIUS_KM * np.linalg.norm(a[:3] - b[:3]))


def _latlon_to_xyz(lat: float, lon: float) -> np.ndarray:
    phi = math.radians(float(lat))
    lam = math.radians(float(lon))
    return np.asarray(
        [math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)],
        dtype=np.float32,
    )


def trail_key(uid: int, trail_id: str) -> str:
    """Composite key shared by grouping, transfers, and current-trail exclusion."""
    return f"{int(uid)}\t{trail_id}"


def load_place_table(
    path: Path,
    *,
    n_poi: int,
    n_cat_in: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load mean lat/lon + majority category from ``signals_train.npz``.

    Returns ``(poi_xyz, poi_xyz_valid, poi_cat)`` where ``poi_cat`` uses the
    category *input* id space (PAD/UNK reserved; known cats are signal cat+2).
    """
    blob = np.load(Path(path), allow_pickle=False)
    lat = np.asarray(blob["poi_lat"], dtype=np.float64)
    lon = np.asarray(blob["poi_lon"], dtype=np.float64)
    cat_out = np.asarray(blob["poi_category"], dtype=np.int64)
    n = min(int(n_poi), int(lat.shape[0]))
    poi_xyz = np.zeros((n_poi, 3), dtype=np.float32)
    poi_xyz_valid = np.zeros((n_poi,), dtype=np.bool_)
    poi_cat = np.zeros((n_poi,), dtype=np.int64)
    for j in range(n):
        la, lo = float(lat[j]), float(lon[j])
        if math.isfinite(la) and math.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0:
            poi_xyz[j] = _latlon_to_xyz(la, lo)
            poi_xyz_valid[j] = True
        c = int(cat_out[j])
        if c >= 0:
            cin = c + 2
            if 2 <= cin < int(n_cat_in):
                poi_cat[j] = cin
    return poi_xyz, poi_xyz_valid, poi_cat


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
    is_start: bool = False
    is_end: bool = False


@dataclass
class Transfer:
    uid: int
    trail_id: str
    src: int
    dst: int
    src_cat: int
    dst_cat: int
    depart_time: int
    arrive_time: int
    depart_hour: float
    arrive_hour: float
    src_xyz: np.ndarray | None = None


@dataclass
class EvidenceIndex:
    n_poi: int
    n_cat_in: int
    utc_offset_hours: float = 8.0
    feature_version: int = FEATURE_VERSION
    checkins: list[Checkin] = field(default_factory=list)
    transfers: list[Transfer] = field(default_factory=list)
    poi_xyz: np.ndarray | None = None
    poi_xyz_valid: np.ndarray | None = None
    poi_cat: np.ndarray | None = None  # output-id → category input id

    # static aggregates (vocab / full-train reference; query path uses visible)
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
        for c in self.checkins:
            if 0 <= c.poi < self.n_poi:
                self.global_pop[c.poi] += 1.0
            if 0 <= c.cat < self.n_cat_in:
                self.cat_freq[c.cat] += 1.0
                if 0 <= c.poi < self.n_poi:
                    poi_of_cat[c.cat].add(c.poi)
        for tr in self.transfers:
            if 0 <= tr.src < self.n_poi:
                self.outdeg[tr.src] += 1.0
            if 0 <= tr.dst < self.n_poi:
                self.indeg[tr.dst] += 1.0
        self.cat_n_poi = np.zeros(self.n_cat_in, dtype=np.float32)
        for cat, pois in poi_of_cat.items():
            self.cat_n_poi[cat] = float(len(pois))

    def visible_checkins(self, uid: int, as_of: int, trail_id: str) -> list[Checkin]:
        """Train check-ins with t <= as_of, excluding same (uid, trail)."""
        out: list[Checkin] = []
        tid = str(trail_id)
        u = int(uid)
        t_max = int(as_of)
        for c in self.checkins:
            if c.t > t_max:
                continue
            if c.uid == u and c.trail_id == tid:
                continue
            out.append(c)
        return out

    def visible_transfers(self, uid: int, as_of: int, trail_id: str) -> list[Transfer]:
        """Transfers visible by *arrival* time; exclude current (uid, trail)."""
        out: list[Transfer] = []
        tid = str(trail_id)
        u = int(uid)
        t_max = int(as_of)
        for tr in self.transfers:
            if int(tr.arrive_time) > t_max:
                continue
            if tr.uid == u and tr.trail_id == tid:
                continue
            out.append(tr)
        return out

    # Back-compat alias used by older call sites / tests.
    def visible(self, uid: int, as_of: int, trail_id: str) -> list[Checkin]:
        return self.visible_checkins(uid, as_of, trail_id)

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
        """Return [V, 50] features for one query (train / val / infer layout)."""
        V = self.n_poi
        feats = np.full((V, 50), np.nan, dtype=np.float32)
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

        vis = self.visible_checkins(uid, as_of, trail_id)
        vtr = self.visible_transfers(uid, as_of, trail_id)

        user_visit = np.zeros(V, dtype=np.float32)
        user_cat = np.zeros(self.n_cat_in, dtype=np.float32)
        user_arrive = np.zeros(V, dtype=np.float32)
        user_depart = np.zeros(V, dtype=np.float32)
        user_direct = np.zeros((V, V), dtype=np.float32)
        user_ends = np.zeros(V, dtype=np.float32)
        last_visit_t = np.full(V, -1, dtype=np.int64)
        recent10 = np.zeros(V, dtype=np.float32)
        recent30 = np.zeros(V, dtype=np.float32)
        hour_depart_match = np.zeros(V, dtype=np.float32)
        min_depart_gap = np.full(V, np.nan, dtype=np.float32)
        min_arrive_gap = np.full(V, np.nan, dtype=np.float32)
        same_dow = np.zeros(V, dtype=np.float32)
        visit_soon = np.zeros(V, dtype=np.float32)
        peers = np.zeros(V, dtype=np.float32)
        last_count = np.zeros(V, dtype=np.float32)
        depart_hour_g = np.zeros(V, dtype=np.float32)
        arrive_hour_g = np.zeros(V, dtype=np.float32)
        direct_g = np.zeros((V, V), dtype=np.float32)
        from_cat = np.zeros((self.n_cat_in, V), dtype=np.float32)
        cat_to_cat = np.zeros((self.n_cat_in, self.n_cat_in), dtype=np.float32)
        poi_to_cat = np.zeros((V, self.n_cat_in), dtype=np.float32)
        personal_cat_to_cat = np.zeros((self.n_cat_in, self.n_cat_in), dtype=np.float32)
        personal_origin = 0.0
        user_hist_size = 0

        gpop = np.zeros(V, dtype=np.float32)
        indeg = np.zeros(V, dtype=np.float32)
        outdeg = np.zeros(V, dtype=np.float32)
        cat_freq = np.zeros(self.n_cat_in, dtype=np.float32)

        for c in vis:
            if c.uid == uid:
                user_hist_size += 1
            if 0 <= c.poi < V:
                gpop[c.poi] += 1.0
                if c.uid == uid:
                    user_visit[c.poi] += 1.0
                    last_visit_t[c.poi] = max(int(last_visit_t[c.poi]), int(c.t))
                    age_days = max(0.0, (int(as_of) - int(c.t)) / 86400.0)
                    recent10[c.poi] += float(np.exp(-age_days / 10.0))
                    if int(c.dow) == int(dow):
                        same_dow[c.poi] += 1.0
                    # directed window: (visit_hour - current_hour) % 24 < 3
                    if ((float(c.hour) - hour) % 24.0) < 3.0:
                        visit_soon[c.poi] += 1.0
                    gap = _hour_gap(c.hour, hour)
                    prev = min_arrive_gap[c.poi]
                    if not np.isfinite(prev) or gap < prev:
                        min_arrive_gap[c.poi] = gap
                recent30[c.poi] += float(
                    np.exp(-max(0.0, (int(as_of) - int(c.t)) / 86400.0) / 30.0)
                )
                if c.is_end:
                    last_count[c.poi] += 1.0
                    if c.uid == uid:
                        user_ends[c.poi] += 1.0
            if c.uid == uid and 0 <= c.cat < self.n_cat_in:
                user_cat[c.cat] += 1.0
            if 0 <= c.cat < self.n_cat_in:
                cat_freq[c.cat] += 1.0
            if _hour_gap(c.hour, hour) <= 2.0 and 0 <= c.poi < V:
                arrive_hour_g[c.poi] += 1.0

        for tr in vtr:
            if 0 <= tr.src < V:
                outdeg[tr.src] += 1.0
            if 0 <= tr.dst < V:
                indeg[tr.dst] += 1.0
            if 0 <= tr.src < V and 0 <= tr.dst < V:
                direct_g[tr.src, tr.dst] += 1.0
            if tr.uid == uid:
                if 0 <= tr.src < V and 0 <= tr.dst < V:
                    user_direct[tr.src, tr.dst] += 1.0
                if 0 <= tr.src < V:
                    user_depart[tr.src] += 1.0
                if 0 <= tr.dst < V:
                    user_arrive[tr.dst] += 1.0
                if 0 <= tr.dst < V and _hour_gap(tr.depart_hour, hour) <= 2.0:
                    hour_depart_match[tr.dst] += 1.0
                if 0 <= tr.dst < V:
                    gap = _hour_gap(tr.depart_hour, hour)
                    prev = min_depart_gap[tr.dst]
                    if not np.isfinite(prev) or gap < prev:
                        min_depart_gap[tr.dst] = gap
                if 0 <= tr.src_cat < self.n_cat_in and 0 <= tr.dst_cat < self.n_cat_in:
                    personal_cat_to_cat[tr.src_cat, tr.dst_cat] += 1.0
            if _hour_gap(tr.depart_hour, hour) <= 2.0 and 0 <= tr.dst < V:
                depart_hour_g[tr.dst] += 1.0
            if 0 <= tr.src_cat < self.n_cat_in and 0 <= tr.dst < V:
                from_cat[tr.src_cat, tr.dst] += 1.0
            if 0 <= tr.src_cat < self.n_cat_in and 0 <= tr.dst_cat < self.n_cat_in:
                cat_to_cat[tr.src_cat, tr.dst_cat] += 1.0
            if 0 <= tr.src < V and 0 <= tr.dst_cat < self.n_cat_in:
                poi_to_cat[tr.src, tr.dst_cat] += 1.0

        if last_poi >= 0 and 0 <= last_poi < V:
            personal_origin = float(user_visit[last_poi])

        # peers: other users who visited last_poi and also j (once per user)
        if last_poi >= 0:
            users_at_origin = {c.uid for c in vis if c.poi == last_poi and c.uid != uid}
            user_pois: dict[int, set[int]] = defaultdict(set)
            for c in vis:
                if c.uid in users_at_origin and 0 <= c.poi < V:
                    user_pois[c.uid].add(c.poi)
            for pois in user_pois.values():
                for j in pois:
                    peers[j] += 1.0

        # near: other users' transfers from origins within 1 km of current start
        near_dest = np.zeros(V, dtype=np.float32)
        near_hour = np.zeros(V, dtype=np.float32)
        if last_xyz is not None:
            for tr in vtr:
                if tr.uid == uid or tr.src == last_poi:
                    continue
                src_xyz = tr.src_xyz
                if src_xyz is None and self.poi_xyz is not None and self.poi_xyz_valid is not None:
                    if 0 <= tr.src < V and self.poi_xyz_valid[tr.src]:
                        src_xyz = self.poi_xyz[tr.src]
                if src_xyz is None:
                    continue
                if _chord_km(src_xyz, last_xyz) <= 1.0 and 0 <= tr.dst < V:
                    near_dest[tr.dst] += 1.0
                    if _hour_gap(tr.depart_hour, hour) <= 2.0:
                        near_hour[tr.dst] += 1.0

        # prefix hist counts: exclude the last (current) step
        hist_count = np.zeros(V, dtype=np.float32)
        hist_steps = steps[:-1] if prefix_len else steps
        for idx in hist_steps:
            raw = int(prefix_poi[idx])
            if raw >= 2:
                hist_count[raw - 2] += 1.0

        user_visit_sum = float(user_visit.sum()) + 1e-6
        user_cat_sum = float(user_cat.sum()) + 1e-6
        cat_n_poi = (
            self.cat_n_poi if self.cat_n_poi is not None else np.ones(self.n_cat_in, dtype=np.float32)
        )

        for j in range(V):
            cj = int(self.poi_cat[j]) if self.poi_cat is not None else 0
            row = feats[j]
            # 0..7
            row[0] = 1.0 if j == last_poi else 0.0
            row[1] = hist_count[j]
            row[2] = 1.0 if cj == last_cat and last_cat > 0 and cj > 0 else 0.0
            row[3] = float(prefix_len)
            row[4] = 1.0 if last_poi >= 0 else 0.0
            row[5] = hour
            row[6] = is_weekend
            row[7] = float(user_hist_size)
            # 8..16
            row[8] = user_visit[j]
            row[9] = user_visit[j] / user_visit_sum
            row[10] = user_cat[cj] if 0 <= cj < self.n_cat_in else 0.0
            row[11] = (user_cat[cj] / user_cat_sum) if 0 <= cj < self.n_cat_in else 0.0
            row[12] = user_ends[j]
            row[13] = user_arrive[j]
            row[14] = user_depart[j]
            row[15] = user_direct[last_poi, j] if last_poi >= 0 else 0.0
            row[16] = user_direct[j, last_poi] if last_poi >= 0 else 0.0
            # 17..23
            if last_visit_t[j] >= 0:
                row[17] = (int(as_of) - int(last_visit_t[j])) / 86400.0
            else:
                row[17] = np.nan
            row[18] = recent10[j]
            row[19] = hour_depart_match[j]
            row[20] = min_depart_gap[j]
            row[21] = min_arrive_gap[j]
            row[22] = same_dow[j]
            row[23] = visit_soon[j]
            # 24..28 distances: NaN when missing; identical origin→cand → 0
            if last_poi >= 0 and j == last_poi:
                row[24] = 0.0
            elif (
                last_xyz is not None
                and self.poi_xyz is not None
                and self.poi_xyz_valid is not None
                and self.poi_xyz_valid[j]
            ):
                row[24] = _chord_km(last_xyz, self.poi_xyz[j])
            else:
                row[24] = np.nan
            min_d = np.nan
            if self.poi_xyz is not None and self.poi_xyz_valid is not None and self.poi_xyz_valid[j]:
                for i_poi, cnt in enumerate(user_visit):
                    if cnt <= 0 or not self.poi_xyz_valid[i_poi]:
                        continue
                    d = _chord_km(self.poi_xyz[i_poi], self.poi_xyz[j])
                    if not np.isfinite(min_d) or d < min_d:
                        min_d = d
            row[25] = min_d
            row[26] = near_dest[j]
            row[27] = near_hour[j]
            row[28] = peers[j]
            # 29..36
            row[29] = gpop[j]
            row[30] = indeg[j]
            row[31] = outdeg[j]
            row[32] = last_count[j]
            row[33] = (last_count[j] + 0.5) / (gpop[j] + 1.0)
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
            row[43] = (
                cat_to_cat[last_cat, cj]
                if 0 <= last_cat < self.n_cat_in and 0 <= cj < self.n_cat_in
                else 0.0
            )
            row[44] = poi_to_cat[last_poi, cj] if last_poi >= 0 and 0 <= cj < self.n_cat_in else 0.0
            row[45] = (gpop[j] + 0.5) / (row[40] + 1.0) if 0 <= cj < self.n_cat_in else 0.0
            row[46] = outdeg[last_poi] if last_poi >= 0 else 0.0
            row[47] = gpop[last_poi] if last_poi >= 0 else 0.0
            row[48] = personal_origin
            row[49] = (
                personal_cat_to_cat[last_cat, cj]
                if 0 <= last_cat < self.n_cat_in and 0 <= cj < self.n_cat_in
                else 0.0
            )
        return feats


def _target_indices_contiguous(rows: list[dict]) -> bool:
    idxs = [int(e.get("target_index", 0)) for e in rows]
    if not idxs or idxs[0] != 1:
        return False
    return all(idxs[i] == idxs[i - 1] + 1 for i in range(1, len(idxs)))


def build_evidence_from_examples(
    train_examples: list[dict],
    *,
    n_poi: int,
    n_cat_in: int,
    utc_offset_hours: float,
    place_xyz: np.ndarray | None = None,
    place_xyz_valid: np.ndarray | None = None,
    place_cat: np.ndarray | None = None,
) -> EvidenceIndex:
    """Build check-ins / transfers once per trail with real times.

    Group by ``(uid, trail_id)``. Emit the first history POI once at the first
    prefix ``as_of``, then each destination at ``target_time``. Destination
    category/coords come from the static place table (never ``last_cat``).
    """
    idx = EvidenceIndex(n_poi=n_poi, n_cat_in=n_cat_in, utc_offset_hours=utc_offset_hours)
    poi_xyz = np.zeros((n_poi, 3), dtype=np.float32)
    poi_xyz_valid = np.zeros((n_poi,), dtype=np.bool_)
    poi_cat = np.zeros((n_poi,), dtype=np.int64)
    if place_xyz is not None:
        n = min(n_poi, int(place_xyz.shape[0]))
        poi_xyz[:n] = np.asarray(place_xyz[:n], dtype=np.float32)
    if place_xyz_valid is not None:
        n = min(n_poi, int(place_xyz_valid.shape[0]))
        poi_xyz_valid[:n] = np.asarray(place_xyz_valid[:n], dtype=np.bool_)
    if place_cat is not None:
        n = min(n_poi, int(place_cat.shape[0]))
        poi_cat[:n] = np.asarray(place_cat[:n], dtype=np.int64)

    def _lookup_xyz(poi_out: int) -> tuple[np.ndarray | None, bool]:
        if 0 <= poi_out < n_poi and poi_xyz_valid[poi_out]:
            return poi_xyz[poi_out].copy(), True
        return None, False

    def _lookup_cat(poi_out: int) -> int:
        if 0 <= poi_out < n_poi:
            return int(poi_cat[poi_out])
        return 0

    def _add_checkin(
        uid: int,
        poi_out: int,
        t: int,
        trail: str,
        *,
        is_start: bool = False,
        is_end: bool = False,
    ) -> None:
        xyz, valid = _lookup_xyz(poi_out)
        cat_in = _lookup_cat(poi_out)
        hour = _civil_hour(t, utc_offset_hours)
        dow = _civil_dow(t, utc_offset_hours)
        idx.checkins.append(
            Checkin(
                uid=int(uid),
                poi=int(poi_out),
                cat=int(cat_in),
                t=int(t),
                trail_id=str(trail),
                xyz=None if not valid else np.asarray(xyz, dtype=np.float32),
                hour=hour,
                dow=dow,
                is_start=bool(is_start),
                is_end=bool(is_end),
            )
        )

    def _add_transfer(
        uid: int,
        trail: str,
        src: int,
        dst: int,
        depart_time: int,
        arrive_time: int,
    ) -> None:
        src_xyz, src_ok = _lookup_xyz(src)
        idx.transfers.append(
            Transfer(
                uid=int(uid),
                trail_id=str(trail),
                src=int(src),
                dst=int(dst),
                src_cat=_lookup_cat(src),
                dst_cat=_lookup_cat(dst),
                depart_time=int(depart_time),
                arrive_time=int(arrive_time),
                depart_hour=_civil_hour(depart_time, utc_offset_hours),
                arrive_hour=_civil_hour(arrive_time, utc_offset_hours),
                src_xyz=None if not src_ok else np.asarray(src_xyz, dtype=np.float32),
            )
        )

    grouped: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for ex in train_examples:
        grouped[(int(ex["uid"]), str(ex["trail_id"]))].append(ex)

    for (uid, trail), rows in grouped.items():
        rows = sorted(rows, key=lambda e: int(e.get("target_index", 0)))
        if not rows:
            continue
        # Contiguous target_index path (normal prepared prefixes).
        # Non-contiguous: still emit start + each explicit arrival/transfer only
        # (no synthetic as_of-(n-1-i) history replay).
        _ = _target_indices_contiguous(rows)  # documented guard; emit path is safe either way
        first = rows[0]
        poi0 = np.asarray(first["poi"])
        if len(poi0) and int(poi0[0]) >= 2:
            _add_checkin(
                uid,
                int(poi0[0]) - 2,
                int(first["as_of"]),
                trail,
                is_start=True,
                is_end=False,
            )
        for i, e in enumerate(rows):
            src_raw = int(np.asarray(e["poi"])[-1]) if len(np.asarray(e["poi"])) else -1
            src = src_raw - 2 if src_raw >= 2 else -1
            dst = int(e["y"])
            depart = int(e["as_of"])
            arrive = int(e.get("target_time", depart + 1))
            final = i == len(rows) - 1
            _add_checkin(uid, dst, arrive, trail, is_start=False, is_end=final)
            if src >= 0 and 0 <= dst < n_poi:
                _add_transfer(uid, trail, src, dst, depart, arrive)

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
        feature_version=np.int32(index.feature_version),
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
        c_uid=np.array([c.uid for c in index.checkins], dtype=np.int64),
        c_poi=np.array([c.poi for c in index.checkins], dtype=np.int64),
        c_cat=np.array([c.cat for c in index.checkins], dtype=np.int64),
        c_t=np.array([c.t for c in index.checkins], dtype=np.int64),
        c_trail=np.array([c.trail_id for c in index.checkins], dtype=object),
        c_hour=np.array([c.hour for c in index.checkins], dtype=np.float32),
        c_dow=np.array([c.dow for c in index.checkins], dtype=np.int64),
        c_is_start=np.array([c.is_start for c in index.checkins], dtype=np.bool_),
        c_is_end=np.array([c.is_end for c in index.checkins], dtype=np.bool_),
        c_xyz=np.stack(
            [c.xyz if c.xyz is not None else np.zeros(3, dtype=np.float32) for c in index.checkins],
            axis=0,
        )
        if index.checkins
        else np.zeros((0, 3), dtype=np.float32),
        c_xyz_valid=np.array([c.xyz is not None for c in index.checkins], dtype=np.bool_),
        t_uid=np.array([t.uid for t in index.transfers], dtype=np.int64),
        t_trail=np.array([t.trail_id for t in index.transfers], dtype=object),
        t_src=np.array([t.src for t in index.transfers], dtype=np.int64),
        t_dst=np.array([t.dst for t in index.transfers], dtype=np.int64),
        t_src_cat=np.array([t.src_cat for t in index.transfers], dtype=np.int64),
        t_dst_cat=np.array([t.dst_cat for t in index.transfers], dtype=np.int64),
        t_depart=np.array([t.depart_time for t in index.transfers], dtype=np.int64),
        t_arrive=np.array([t.arrive_time for t in index.transfers], dtype=np.int64),
        t_depart_hour=np.array([t.depart_hour for t in index.transfers], dtype=np.float32),
        t_arrive_hour=np.array([t.arrive_hour for t in index.transfers], dtype=np.float32),
        feature_names=np.array(FEATURE_NAMES),
    )


def load_evidence_meta(path: Path, *, require_version: int | None = FEATURE_VERSION) -> EvidenceIndex:
    blob = np.load(Path(path), allow_pickle=True)
    ver = int(blob["feature_version"]) if "feature_version" in blob.files else 1
    if require_version is not None and ver != int(require_version):
        raise ValueError(
            f"evidence feature_version={ver} incompatible with required {require_version}; refit tree+evidence"
        )
    idx = EvidenceIndex(
        n_poi=int(blob["n_poi"]),
        n_cat_in=int(blob["n_cat_in"]),
        utc_offset_hours=float(blob["utc_offset_hours"]),
        feature_version=ver,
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
    is_start = blob["c_is_start"] if "c_is_start" in blob.files else np.zeros(len(trails), dtype=np.bool_)
    is_end = blob["c_is_end"] if "c_is_end" in blob.files else np.zeros(len(trails), dtype=np.bool_)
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
                is_start=bool(is_start[i]),
                is_end=bool(is_end[i]),
            )
        )
    if "t_uid" in blob.files:
        t_trails = blob["t_trail"].tolist()
        for i in range(len(t_trails)):
            src = int(blob["t_src"][i])
            src_xyz = None
            if 0 <= src < idx.n_poi and bool(idx.poi_xyz_valid[src]):
                src_xyz = idx.poi_xyz[src].copy()
            idx.transfers.append(
                Transfer(
                    uid=int(blob["t_uid"][i]),
                    trail_id=str(t_trails[i]),
                    src=src,
                    dst=int(blob["t_dst"][i]),
                    src_cat=int(blob["t_src_cat"][i]),
                    dst_cat=int(blob["t_dst_cat"][i]),
                    depart_time=int(blob["t_depart"][i]),
                    arrive_time=int(blob["t_arrive"][i]),
                    depart_hour=float(blob["t_depart_hour"][i]),
                    arrive_hour=float(blob["t_arrive_hour"][i]),
                    src_xyz=src_xyz,
                )
            )
    elif require_version is not None and require_version >= 2:
        raise ValueError("evidence.npz missing transfers; refit with FEATURE_VERSION>=2")
    return idx
