"""Causal tables for the optional candidate signals.

Each count at an as_of includes check-ins with unix time <= as_of. A sample's target
is later than as_of, so the label is not in the count. User id 0 stays empty.
POI coordinates are the mean of finite coordinates. POI category is the majority
category; a tie takes the smaller category index.

Transitions do not cross from one row group to the next, and they do not jump an
out-of-vocab venue. An edge is visible once the destination check-in has happened.
"""

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.features import _finite_pair, to_unix
from src.data.massive_steps import ordered_trails

SIGNAL_VERSION = "v2"
SIGNAL_FLAGS = (
    "use_popularity",
    "use_user_popularity",
    "use_user_category",
    "use_repeat",
    "use_distance",
    "use_hour_popularity",
    "use_category_transition",
    "use_user_category_transition",
    "use_transition",
    "use_multihop",
    "use_user_transition",
    "use_user_recency",
    "use_collab",
    "use_pair",
    "use_tfidf",
    "use_how",
    "use_session",
    "use_knn",
    "use_user_shrink",
    "use_ppr",
    "use_transition_decay",
    "use_cat_walk",
    "use_user_multihop",
    # Cat→cat then map to POIs of the destination category (causal on ctr edges / as_of).
    "use_cat_cat_transition",
)


def signals_enabled(cfg):
    return any(bool(cfg.get(flag, False)) for flag in SIGNAL_FLAGS)


def active_signal_names(cfg):
    return [flag[len("use_") :] for flag in SIGNAL_FLAGS if bool(cfg.get(flag, False))]


def civil_hour(as_of, offset_hours):
    """Civil hour in 0..23. as_of is the unix time from features.to_unix."""
    shift = int(round(float(offset_hours) * 3600.0))
    return int((int(as_of) + shift) % 86400 // 3600)


def civil_hour_of_week(as_of, offset_hours):
    """Civil hour-of-week in 0..167. Monday 0:00 is 0. as_of is unix from features.to_unix."""
    shift = int(round(float(offset_hours) * 3600.0))
    local = int(as_of) + shift
    # Unix day 0 is Thursday; Monday-based weekday is (day + 3) % 7.
    day = local // 86400
    weekday = (day + 3) % 7
    hour = (local % 86400) // 3600
    return int(weekday * 24 + hour)


def signal_index_path(data_dir, kind):
    if kind == "train":
        name = "signals_train.npz"
    elif kind == "train_val":
        name = "signals_train_val.npz"
    else:
        raise ValueError("signal index kind must be train or train_val")
    return Path(data_dir) / name


def _cat_index(vocab, category_id):
    if category_id is None or category_id == "":
        return -1
    found = vocab.cat_to_in.get(str(category_id))
    if found is None:
        return -1
    return int(found) - 2


def _empty_int(dtype=np.int64):
    return np.zeros(0, dtype)


class SignalIndex:
    def __init__(
        self,
        n_poi,
        n_users,
        n_categories,
        poi_category,
        poi_lat,
        poi_lon,
        time,
        poi,
        hour,
        user_ptr,
        user_time,
        user_poi,
        user_cat,
        user_src,
        ctr_time,
        ctr_cat,
        ctr_poi,
        tr_time,
        tr_src,
        tr_dst,
        kind="train",
    ):
        self.n_poi = int(n_poi)
        self.n_users = int(n_users)
        self.n_categories = int(n_categories)
        self.poi_category = np.asarray(poi_category, dtype=np.int64)
        self.poi_lat = np.asarray(poi_lat, dtype=np.float64)
        self.poi_lon = np.asarray(poi_lon, dtype=np.float64)
        self.time = np.asarray(time, dtype=np.int64)
        self.poi = np.asarray(poi, dtype=np.int64)
        self.hour = np.asarray(hour, dtype=np.int16)
        self.user_ptr = np.asarray(user_ptr, dtype=np.int64)
        self.user_time = np.asarray(user_time, dtype=np.int64)
        self.user_poi = np.asarray(user_poi, dtype=np.int64)
        self.user_cat = np.asarray(user_cat, dtype=np.int16)
        self.user_src = np.asarray(user_src, dtype=np.int64)
        self.ctr_time = np.asarray(ctr_time, dtype=np.int64)
        self.ctr_cat = np.asarray(ctr_cat, dtype=np.int16)
        self.ctr_poi = np.asarray(ctr_poi, dtype=np.int64)
        self.tr_time = np.asarray(tr_time, dtype=np.int64)
        self.tr_src = np.asarray(tr_src, dtype=np.int64)
        self.tr_dst = np.asarray(tr_dst, dtype=np.int64)
        self.kind = kind
        self.poi_lat_rad = np.radians(self.poi_lat)
        self.poi_lon_rad = np.radians(self.poi_lon)
        self.poi_coord_ok = np.isfinite(self.poi_lat) & np.isfinite(self.poi_lon)
        self._cache = {}
        self._adj = {}
        self._collab_cache = {}

    def _memo(self, key, build):
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        value = build()
        if len(self._cache) > 2048:
            self._cache.clear()
        self._cache[key] = value
        return value

    def _prefix(self, times, as_of):
        return int(np.searchsorted(times, int(as_of), side="right"))

    def log_popularity(self, as_of):
        def build():
            k = self._prefix(self.time, as_of)
            counts = np.bincount(self.poi[:k], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("pop", int(as_of)), build)

    def _user_stop(self, uid, as_of):
        uid = int(uid)
        if uid <= 0 or uid >= self.n_users:
            return 0, 0
        start = int(self.user_ptr[uid])
        end = int(self.user_ptr[uid + 1])
        if start == end:
            return start, start
        stop = start + int(np.searchsorted(self.user_time[start:end], int(as_of), side="right"))
        return start, stop

    def user_poi_counts(self, uid, as_of):
        def build():
            start, stop = self._user_stop(uid, as_of)
            return np.bincount(self.user_poi[start:stop], minlength=self.n_poi).astype(np.float32)

        return self._memo(("upc", int(uid), int(as_of)), build)

    def user_transition_counts(self, uid, as_of, source):
        """How often this user left `source` for each POI. The edge time is the arrival."""

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(source) < 0:
                return feat
            start, stop = self._user_stop(uid, as_of)
            take = self.user_src[start:stop] == int(source)
            if np.any(take):
                feat += np.bincount(self.user_poi[start:stop][take], minlength=self.n_poi)
            return feat

        return self._memo(("utr", int(uid), int(as_of), int(source)), build)

    def _user_adjacency(self, uid, as_of):
        """This user's one-hop trail graph: source POI -> (dests, raw counts)."""
        empty = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        rows = [empty] * self.n_poi
        start, stop = self._user_stop(uid, as_of)
        if start == stop:
            return rows
        weights = defaultdict(lambda: defaultdict(float))
        for src, dst in zip(self.user_src[start:stop].tolist(), self.user_poi[start:stop].tolist()):
            if int(src) < 0:
                continue
            weights[int(src)][int(dst)] += 1.0
        for src, dests in weights.items():
            items = sorted(dests.items())
            rows[src] = (
                np.asarray([dst for dst, _weight in items], dtype=np.int64),
                np.asarray([weight for _dst, weight in items], dtype=np.float32),
            )
        return rows

    def user_multihop_counts(self, uid, as_of, source, hops):
        """`hops`-step walk on this user's own trail transition graph from `source`."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(source) < 0 or int(hops) < 1 or int(uid) <= 0:
            return feat
        adj = self._user_adjacency(uid, as_of)
        mass = np.zeros(self.n_poi, np.float32)
        mass[int(source)] = 1.0
        for _step in range(int(hops)):
            nxt = np.zeros(self.n_poi, np.float32)
            for row in np.flatnonzero(mass):
                dest, weight = adj[int(row)]
                if dest.size == 0:
                    continue
                nxt[dest] += mass[int(row)] * weight
            mass = nxt
        return mass

    def user_recency(self, uid, as_of, decay):
        """decay ** steps since this user's last visit to each POI. The latest visit is 1."""

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            start, stop = self._user_stop(uid, as_of)
            pois = self.user_poi[start:stop]
            if pois.size == 0:
                return feat
            last = {}
            for step, poi in enumerate(pois.tolist()):
                last[int(poi)] = step
            span = len(pois)
            for poi, step in last.items():
                feat[poi] = float(decay) ** (span - 1 - step)
            return feat

        return self._memo(("urec", int(uid), int(as_of), float(decay)), build)

    def user_category_counts(self, uid, as_of):
        def build():
            start, stop = self._user_stop(uid, as_of)
            cats = self.user_cat[start:stop]
            cats = cats[cats >= 0]
            return np.bincount(cats, minlength=self.n_categories).astype(np.float32)

        return self._memo(("ucc", int(uid), int(as_of)), build)

    def log_user_category(self, uid, as_of, extra=None):
        counts = self.user_category_counts(uid, as_of)
        if extra is not None:
            counts = counts + np.asarray(extra, dtype=np.float32)
        feat = np.zeros(self.n_poi, np.float32)
        if self.n_categories == 0:
            return feat
        known = self.poi_category >= 0
        feat[known] = np.log1p(counts[self.poi_category[known]])
        return feat

    def log_hour(self, as_of, hour):
        def build():
            k = self._prefix(self.time, as_of)
            mask = self.hour[:k] == int(hour)
            counts = np.bincount(self.poi[:k][mask], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("hour", int(as_of), int(hour)), build)

    def log_category_transition(self, as_of, category):
        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(category) < 0:
                return feat
            k = self._prefix(self.ctr_time, as_of)
            mask = self.ctr_cat[:k] == int(category)
            counts = np.bincount(self.ctr_poi[:k][mask], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("ctr", int(as_of), int(category)), build)

    def log_cat_cat_transition(self, as_of, category):
        """Cat→cat mass from `category`, mapped onto POIs of each destination category.

        Built from causal category→POI arrival edges (`ctr_*`) with time <= as_of:
        group destinations by their majority `poi_category`, then broadcast the
        log1p(cat count) onto every POI of that category. No future edges.
        """

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(category) < 0 or self.n_categories == 0:
                return feat
            k = self._prefix(self.ctr_time, as_of)
            mask = self.ctr_cat[:k] == int(category)
            if not np.any(mask):
                return feat
            dst = self.ctr_poi[:k][mask]
            dst_cat = self.poi_category[dst]
            ok = dst_cat >= 0
            if not np.any(ok):
                return feat
            cat_counts = np.bincount(dst_cat[ok], minlength=self.n_categories).astype(np.float32)
            known = self.poi_category >= 0
            feat[known] = np.log1p(cat_counts[self.poi_category[known]])
            return feat

        return self._memo(("cctr", int(as_of), int(category)), build)

    def user_category_transition_counts(self, uid, as_of, category):
        """How often this user arrived at each POI after leaving a POI of `category`.

        The source category is that POI's majority category. An unknown source
        drops the edge. The count is raw, not log1p.
        """

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(category) < 0:
                return feat
            start, stop = self._user_stop(uid, as_of)
            src = self.user_src[start:stop]
            ok = src >= 0
            if not np.any(ok):
                return feat
            src_cat = np.full(src.shape, -1, np.int64)
            src_cat[ok] = self.poi_category[src[ok]]
            take = src_cat == int(category)
            if np.any(take):
                feat += np.bincount(self.user_poi[start:stop][take], minlength=self.n_poi)
            return feat

        return self._memo(("uctr", int(uid), int(as_of), int(category)), build)

    def collab_counts(self, uid, as_of, min_overlap=1):
        """Raw visit counts from other users who share at least `min_overlap` POIs.

        This user's own visits are not included. A shared POI counts only if that
        other user visited it at or before `as_of`. The result is cached per
        (user, as_of, min_overlap) and must not be mutated.
        """
        key = (int(uid), int(as_of), int(min_overlap))
        hit = self._collab_cache.get(key)
        if hit is not None:
            return hit
        feat = np.zeros(self.n_poi, np.float32)
        if int(min_overlap) < 1 or int(uid) <= 0 or int(uid) >= self.n_users:
            self._collab_cache[key] = feat
            return feat
        start, stop = self._user_stop(uid, as_of)
        mine = self.user_poi[start:stop]
        if mine.size == 0:
            self._collab_cache[key] = feat
            return feat
        mine_set = np.zeros(self.n_poi, np.bool_)
        mine_set[np.unique(mine)] = True
        need = int(min_overlap)
        for other in range(1, self.n_users):
            if other == int(uid):
                continue
            ostart, ostop = self._user_stop(other, as_of)
            if ostart == ostop:
                continue
            opois = self.user_poi[ostart:ostop]
            shared = mine_set[opois]
            if need <= 1:
                if not np.any(shared):
                    continue
            elif np.unique(opois[shared]).size < need:
                continue
            feat += np.bincount(opois, minlength=self.n_poi)
        self._collab_cache[key] = feat
        return feat

    def user_pair_counts(self, uid, as_of, src2, src1):
        """How often this user arrived at each POI after the ordered pair (src2, src1).

        src1 is the previous known POI and src2 is the one before that. The
        predecessor of src1 is the source stored on this user's most recent
        earlier arrival at src1. An unknown source drops the edge. Raw counts.
        """

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(src2) < 0 or int(src1) < 0:
                return feat
            start, stop = self._user_stop(uid, as_of)
            if start == stop:
                return feat
            last_src = {}
            want_src = int(src1)
            want_prev = int(src2)
            for poi, src in zip(self.user_poi[start:stop].tolist(), self.user_src[start:stop].tolist()):
                src = int(src)
                grand = last_src.get(src, -1) if src >= 0 else -1
                if src == want_src and grand == want_prev:
                    feat[int(poi)] += 1.0
                last_src[int(poi)] = src
            return feat

        return self._memo(("pair", int(uid), int(as_of), int(src2), int(src1)), build)

    def transition_counts(self, as_of, source):
        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(source) < 0:
                return feat
            k = self._prefix(self.tr_time, as_of)
            src = self.tr_src[:k]
            dst = self.tr_dst[:k]
            taken = src == int(source)
            feat += np.bincount(dst[taken], minlength=self.n_poi)
            return feat

        return self._memo(("tr", int(as_of), int(source)), build)

    def _adjacency(self, as_of):
        key = int(as_of)
        hit = self._adj.get(key)
        if hit is not None:
            return hit
        k = self._prefix(self.tr_time, as_of)
        weights = defaultdict(lambda: defaultdict(float))
        for src, dst in zip(self.tr_src[:k].tolist(), self.tr_dst[:k].tolist()):
            weights[int(src)][int(dst)] += 1.0
        empty = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        rows = [empty] * self.n_poi
        for src, dests in weights.items():
            items = sorted(dests.items())
            rows[src] = (
                np.asarray([dst for dst, _weight in items], dtype=np.int64),
                np.asarray([weight for _dst, weight in items], dtype=np.float32),
            )
        if len(self._adj) > 32:
            self._adj.clear()
        self._adj[key] = rows
        return rows

    def multihop_counts(self, as_of, source, hops):
        feat = np.zeros(self.n_poi, np.float32)
        if int(source) < 0 or int(hops) < 1:
            return feat
        adj = self._adjacency(as_of)
        mass = np.zeros(self.n_poi, np.float32)
        mass[int(source)] = 1.0
        for _step in range(int(hops)):
            nxt = np.zeros(self.n_poi, np.float32)
            for row in np.flatnonzero(mass):
                dest, weight = adj[int(row)]
                if dest.size == 0:
                    continue
                nxt[dest] += mass[int(row)] * weight
            mass = nxt
        return mass

    def _row_normalized_adjacency(self, as_of):
        rows = self._adjacency(as_of)
        out = []
        for dest, weight in rows:
            if dest.size == 0:
                out.append((dest, weight))
                continue
            total = float(weight.sum())
            if total <= 0.0:
                out.append((dest, np.zeros_like(weight)))
            else:
                out.append((dest, (weight / total).astype(np.float32)))
        return out

    def ppr_mass(self, as_of, source, ppr_alpha, ppr_iters):
        """Personalized PageRank mass from `source` on the causal one-hop graph."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(source) < 0 or int(ppr_iters) < 1:
            return feat
        alpha = float(ppr_alpha)
        alpha = min(max(alpha, 0.0), 1.0)
        adj = self._row_normalized_adjacency(as_of)
        restart = np.zeros(self.n_poi, np.float32)
        restart[int(source)] = 1.0
        mass = restart.copy()
        for _step in range(int(ppr_iters)):
            nxt = np.zeros(self.n_poi, np.float32)
            for row in np.flatnonzero(mass):
                dest, weight = adj[int(row)]
                if dest.size == 0:
                    continue
                nxt[dest] += mass[int(row)] * weight
            mass = alpha * restart + (1.0 - alpha) * nxt
        return mass

    def transition_decay_counts(self, as_of, source, decay_hours):
        """One-hop transitions from `source`, weighted by exp(-age_hours / decay_hours)."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(source) < 0 or float(decay_hours) <= 0.0:
            return feat
        k = self._prefix(self.tr_time, as_of)
        src = self.tr_src[:k]
        dst = self.tr_dst[:k]
        times = self.tr_time[:k]
        taken = src == int(source)
        if not np.any(taken):
            return feat
        age_hours = (float(as_of) - times[taken].astype(np.float64)) / 3600.0
        weights = np.exp(-age_hours / float(decay_hours)).astype(np.float32)
        np.add.at(feat, dst[taken], weights)
        return feat

    def cat_walk_counts(self, as_of, source, hops=2):
        """`hops`-step walk keeping only edges into the last POI's majority category."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(source) < 0 or int(hops) < 1:
            return feat
        want = int(self.poi_category[int(source)]) if 0 <= int(source) < self.n_poi else -1
        if want < 0:
            return feat
        adj = self._adjacency(as_of)
        mass = np.zeros(self.n_poi, np.float32)
        mass[int(source)] = 1.0
        for _step in range(int(hops)):
            nxt = np.zeros(self.n_poi, np.float32)
            for row in np.flatnonzero(mass):
                dest, weight = adj[int(row)]
                if dest.size == 0:
                    continue
                keep = self.poi_category[dest] == want
                if not np.any(keep):
                    continue
                nxt[dest[keep]] += mass[int(row)] * weight[keep]
            mass = nxt
        return mass

    def distance_kernel(self, lat_deg, lon_deg, bandwidth_km):
        """exp(-km / bandwidth). Missing coordinates are 0."""
        feat = np.zeros(self.n_poi, np.float32)
        if not np.isfinite(lat_deg) or not np.isfinite(lon_deg) or float(bandwidth_km) <= 0.0:
            return feat
        km = self._haversine_km(lat_deg, lon_deg)
        ok = self.poi_coord_ok & np.isfinite(km)
        feat[ok] = np.exp(-km[ok] / float(bandwidth_km)).astype(np.float32)
        return feat

    def _haversine_km(self, lat_deg, lon_deg):
        phi1 = np.radians(float(lat_deg))
        lam1 = np.radians(float(lon_deg))
        phi = self.poi_lat_rad
        lam = self.poi_lon_rad
        dphi = phi - phi1
        dlam = lam - lam1
        a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi) * np.sin(dlam / 2.0) ** 2
        a = np.clip(a, 0.0, 1.0)
        return 2.0 * 6371.0 * np.arcsin(np.sqrt(a))

    def popularity_counts(self, as_of):
        def build():
            k = self._prefix(self.time, as_of)
            return np.bincount(self.poi[:k], minlength=self.n_poi).astype(np.float32)

        return self._memo(("popc", int(as_of)), build)

    def user_how_counts(self, uid, as_of, how_bin, offset_hours):
        """This user's POI visits in civil hour-of-week bin `how_bin` (0..167)."""

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            start, stop = self._user_stop(uid, as_of)
            if start == stop:
                return feat
            times = self.user_time[start:stop]
            pois = self.user_poi[start:stop]
            bins = np.fromiter(
                (civil_hour_of_week(int(stamp), offset_hours) for stamp in times.tolist()),
                dtype=np.int64,
                count=times.size,
            )
            take = bins == int(how_bin)
            if np.any(take):
                feat += np.bincount(pois[take], minlength=self.n_poi)
            return feat

        return self._memo(("uhow", int(uid), int(as_of), int(how_bin)), build)

    def user_session_transition_counts(self, uid, as_of, source, gap_hours):
        """User transitions from `source` whose previous check-in is within `gap_hours`."""

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(source) < 0:
                return feat
            start, stop = self._user_stop(uid, as_of)
            if stop - start < 2:
                return feat
            times = self.user_time[start:stop]
            pois = self.user_poi[start:stop]
            srcs = self.user_src[start:stop]
            gap = float(gap_hours) * 3600.0
            for i in range(1, stop - start):
                if int(srcs[i]) != int(source):
                    continue
                prev_time = None
                for j in range(i - 1, -1, -1):
                    if int(pois[j]) == int(source):
                        prev_time = int(times[j])
                        break
                if prev_time is None:
                    continue
                if int(times[i]) - prev_time <= gap:
                    feat[int(pois[i])] += 1.0
            return feat

        return self._memo(("uses", int(uid), int(as_of), int(source), float(gap_hours)), build)

    def knn_mask(self, lat_deg, lon_deg, knn_m):
        """Hard top-m nearest POIs to (lat, lon). 1 inside the set, else 0."""
        feat = np.zeros(self.n_poi, np.float32)
        m = int(knn_m)
        if m < 1 or not np.isfinite(lat_deg) or not np.isfinite(lon_deg):
            return feat
        km = self._haversine_km(lat_deg, lon_deg)
        ok = np.flatnonzero(self.poi_coord_ok & np.isfinite(km))
        if ok.size == 0:
            return feat
        if ok.size <= m:
            feat[ok] = 1.0
            return feat
        choose = ok[np.argpartition(km[ok], m - 1)[:m]]
        feat[choose] = 1.0
        return feat


def _pack_group(rows, vocab, offset_hours, into):
    for _key, events, _dropped in ordered_trails(rows):
        prev = None
        for event in events:
            poi = vocab.poi_to_out.get(int(event["venue_id"]))
            if poi is None:
                prev = None
                continue
            stamp = event["time"]
            unix = int(to_unix(stamp, offset_hours))
            cat = _cat_index(vocab, event.get("category_id"))
            uid = int(vocab.uid(event["user_id"]))
            into["time"].append(unix)
            into["poi"].append(int(poi))
            into["hour"].append(int(stamp.hour))
            pair = _finite_pair(event.get("lat"), event.get("lon"))
            if pair is not None:
                into["lat_sum"][poi] += pair[0]
                into["lon_sum"][poi] += pair[1]
                into["coord_n"][poi] += 1.0
            if cat >= 0 and into["cat_votes"] is not None:
                into["cat_votes"][poi, cat] += 1
            if uid != 0:
                source = int(prev[0]) if prev is not None else -1
                into["users"][uid].append((unix, int(poi), int(cat), source))
            if prev is not None:
                prev_poi, prev_cat = prev
                into["tr_time"].append(unix)
                into["tr_src"].append(prev_poi)
                into["tr_dst"].append(int(poi))
                if prev_cat >= 0:
                    into["ctr_time"].append(unix)
                    into["ctr_cat"].append(prev_cat)
                    into["ctr_poi"].append(int(poi))
            prev = (int(poi), int(cat))


def build_signal_index(row_groups, vocab, offset_hours, kind="train"):
    """row_groups is a list of row lists. Edges do not cross groups."""
    n_categories = len(vocab.categories)
    into = {
        "time": [],
        "poi": [],
        "hour": [],
        "lat_sum": np.zeros(vocab.n_poi, np.float64),
        "lon_sum": np.zeros(vocab.n_poi, np.float64),
        "coord_n": np.zeros(vocab.n_poi, np.float64),
        "cat_votes": np.zeros((vocab.n_poi, n_categories), np.int64) if n_categories else None,
        "users": defaultdict(list),
        "tr_time": [],
        "tr_src": [],
        "tr_dst": [],
        "ctr_time": [],
        "ctr_cat": [],
        "ctr_poi": [],
    }
    for rows in row_groups:
        if rows:
            _pack_group(rows, vocab, offset_hours, into)
    time = np.asarray(into["time"], dtype=np.int64)
    poi = np.asarray(into["poi"], dtype=np.int64)
    hour = np.asarray(into["hour"], dtype=np.int16)
    if time.size:
        order = np.argsort(time, kind="mergesort")
        time, poi, hour = time[order], poi[order], hour[order]
    else:
        time, poi, hour = _empty_int(), _empty_int(), _empty_int(np.int16)

    def _sorted_edges(times, *columns):
        times = np.asarray(times, dtype=np.int64)
        columns = [np.asarray(column) for column in columns]
        if times.size == 0:
            return (times,) + tuple(column for column in columns)
        order = np.argsort(times, kind="mergesort")
        return (times[order],) + tuple(column[order] for column in columns)

    tr_time, tr_src, tr_dst = _sorted_edges(into["tr_time"], into["tr_src"], into["tr_dst"])
    ctr_time, ctr_cat, ctr_poi = _sorted_edges(into["ctr_time"], into["ctr_cat"], into["ctr_poi"])
    tr_src = tr_src.astype(np.int64, copy=False) if tr_time.size else _empty_int()
    tr_dst = tr_dst.astype(np.int64, copy=False) if tr_time.size else _empty_int()
    ctr_cat = ctr_cat.astype(np.int16, copy=False) if ctr_time.size else _empty_int(np.int16)
    ctr_poi = ctr_poi.astype(np.int64, copy=False) if ctr_time.size else _empty_int()

    user_ptr = np.zeros(vocab.n_users + 1, np.int64)
    user_time_parts = []
    user_poi_parts = []
    user_cat_parts = []
    user_src_parts = []
    cursor = 0
    users = into["users"]
    for uid in range(vocab.n_users):
        user_ptr[uid] = cursor
        rows = sorted(users.get(uid, ()), key=lambda item: item[0])
        if rows:
            user_time_parts.append(np.asarray([item[0] for item in rows], dtype=np.int64))
            user_poi_parts.append(np.asarray([item[1] for item in rows], dtype=np.int64))
            user_cat_parts.append(np.asarray([item[2] for item in rows], dtype=np.int16))
            user_src_parts.append(np.asarray([item[3] for item in rows], dtype=np.int64))
            cursor += len(rows)
    user_ptr[vocab.n_users] = cursor
    user_time = np.concatenate(user_time_parts) if user_time_parts else _empty_int()
    user_poi = np.concatenate(user_poi_parts) if user_poi_parts else _empty_int()
    user_cat = np.concatenate(user_cat_parts) if user_cat_parts else _empty_int(np.int16)
    user_src = np.concatenate(user_src_parts) if user_src_parts else _empty_int()

    poi_lat = np.full(vocab.n_poi, np.nan, np.float64)
    poi_lon = np.full(vocab.n_poi, np.nan, np.float64)
    ok = into["coord_n"] > 0
    poi_lat[ok] = into["lat_sum"][ok] / into["coord_n"][ok]
    poi_lon[ok] = into["lon_sum"][ok] / into["coord_n"][ok]
    poi_category = np.full(vocab.n_poi, -1, np.int64)
    if n_categories:
        totals = into["cat_votes"].sum(axis=1)
        poi_category = into["cat_votes"].argmax(axis=1).astype(np.int64)
        poi_category[totals == 0] = -1

    return SignalIndex(
        vocab.n_poi,
        vocab.n_users,
        n_categories,
        poi_category,
        poi_lat,
        poi_lon,
        time,
        poi,
        hour,
        user_ptr,
        user_time,
        user_poi,
        user_cat,
        user_src,
        ctr_time.astype(np.int64, copy=False),
        ctr_cat,
        ctr_poi,
        tr_time.astype(np.int64, copy=False),
        tr_src,
        tr_dst,
        kind=kind,
    )


def save_signal_index(path, index):
    np.savez_compressed(
        path,
        version=np.asarray([SIGNAL_VERSION]),
        n_poi=np.int64(index.n_poi),
        n_users=np.int64(index.n_users),
        n_categories=np.int64(index.n_categories),
        poi_category=index.poi_category,
        poi_lat=index.poi_lat,
        poi_lon=index.poi_lon,
        time=index.time,
        poi=index.poi,
        hour=index.hour,
        user_ptr=index.user_ptr,
        user_time=index.user_time,
        user_poi=index.user_poi,
        user_cat=index.user_cat,
        user_src=index.user_src,
        ctr_time=index.ctr_time,
        ctr_cat=index.ctr_cat,
        ctr_poi=index.ctr_poi,
        tr_time=index.tr_time,
        tr_src=index.tr_src,
        tr_dst=index.tr_dst,
    )


def load_signal_index(path, kind=None):
    blob = np.load(path, allow_pickle=False)
    version = str(blob["version"][0])
    if version != SIGNAL_VERSION:
        raise ValueError(f"signal version {version} != {SIGNAL_VERSION}; run prepare.py again")
    if kind is None:
        kind = "train_val" if "train_val" in Path(path).name else "train"
    return SignalIndex(
        int(blob["n_poi"]),
        int(blob["n_users"]),
        int(blob["n_categories"]),
        blob["poi_category"],
        blob["poi_lat"],
        blob["poi_lon"],
        blob["time"],
        blob["poi"],
        blob["hour"],
        blob["user_ptr"],
        blob["user_time"],
        blob["user_poi"],
        blob["user_cat"],
        blob["user_src"],
        blob["ctr_time"],
        blob["ctr_cat"],
        blob["ctr_poi"],
        blob["tr_time"],
        blob["tr_src"],
        blob["tr_dst"],
        kind=kind,
    )
