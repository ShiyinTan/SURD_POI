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

SIGNAL_VERSION = "v4"
# Split codes stored on causal_all indexes (train/val always visible under include_all).
SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2
SPLIT_NAME = {"train": SPLIT_TRAIN, "validation": SPLIT_VAL, "test": SPLIT_TEST}
# Remapped query time for train/val rows under causal_train_val_mode=include_all.
_INCLUDE_ALL_TV_TIME = np.int64(-10**15)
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
    # Principled k-hop (row-normalized + per-hop gamma). Separate from 1-hop and legacy use_multihop.
    "use_multihop_norm",
    "use_cat_multihop_norm",
    "use_loc_multihop_norm",
    # User CF via bipartite walk user→POI→user→POI (3 steps); degree-normalized, gamma-damped.
    "use_user_cf_multihop",
    # Time-based popularity: Bayesian prior + cumulative counts with time <= as_of,
    # normalized by total events up to t (share scale) so early/late queries stay comparable.
    "use_time_popularity",
)

# Optional transition→embedding fusion (encoder / gate path). Default off; not logit biases.
EMBED_FUSION_FLAGS = (
    "use_embed_poi_transition",   # poi→poi into P input embeds
    "use_embed_cat_transition",   # cat→cat into C input embeds
    "use_embed_loc_transition",   # loc→loc into L input embeds
    "use_embed_poi_cat_synergy",  # poi→cat→… into PC gate block
    "use_embed_poi_loc_synergy",  # poi→loc→… into PL gate block
)

LOC_CELL_MOD = 4096
DEFAULT_LOC_CELL_DEG = 0.05
DEFAULT_EMBED_TOPK = 8


def signals_enabled(cfg):
    return any(bool(cfg.get(flag, False)) for flag in SIGNAL_FLAGS)


def embed_fusion_enabled(cfg):
    return any(bool(cfg.get(flag, False)) for flag in EMBED_FUSION_FLAGS)


def user_graph_embed_enabled(cfg):
    return bool(cfg.get("use_user_graph_embed", False))


def signal_index_needed(cfg):
    if signals_enabled(cfg) or embed_fusion_enabled(cfg) or user_graph_embed_enabled(cfg):
        return True
    # Multitask cat/loc heads read poi_category / poi_cell from the train signal index.
    if float(cfg.get("aux_cat_weight", 0.0) or 0.0) > 0.0:
        return True
    if float(cfg.get("aux_loc_weight", 0.0) or 0.0) > 0.0:
        return True
    return False


def active_signal_names(cfg):
    return [flag[len("use_") :] for flag in SIGNAL_FLAGS if bool(cfg.get(flag, False))]


def loc_cell_id(lat, lon, deg=DEFAULT_LOC_CELL_DEG, mod=LOC_CELL_MOD):
    """Hash a lat/lon into a fixed cell id in [0, mod), or -1 if missing."""
    import math

    if lat is None or lon is None:
        return -1
    lat = float(lat)
    lon = float(lon)
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return -1
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return -1
    i = int(math.floor((lat + 90.0) / float(deg)))
    j = int(math.floor((lon + 180.0) / float(deg)))
    return int((i * 1000003 + j) % int(mod))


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
    elif kind == "causal_all":
        name = "signals_causal_all.npz"
    else:
        raise ValueError("signal index kind must be train, train_val, or causal_all")
    return Path(data_dir) / name


def resolve_signal_kind(cfg, split):
    """Which prepared signal table a split should attach.

    When test_context=causal_all, *every* split (train/val/test) attaches
    signals_causal_all.npz. causal_apply_to_train only widens example history;
    it does not switch the NPZ. Counts still differ by as_of / query_policy
    (include_all always exposes train+val rows → larger log1p mass than train-only).
    """
    context = cfg.get("test_context", "train")
    if context == "causal_all":
        return "causal_all"
    if split == "test" and context == "train_val":
        return "train_val"
    return "train"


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
        poi_cell=None,
        lr_time=None,
        lr_src=None,
        lr_dst=None,
        loc_cell_deg=DEFAULT_LOC_CELL_DEG,
        kind="train",
        split=None,
        user_split=None,
        tr_split=None,
        ctr_split=None,
        lr_split=None,
        train_val_max_time=None,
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
        self.loc_cell_deg = float(loc_cell_deg)
        self.kind = kind
        self.query_policy = "strict_time"
        self.poi_lat_rad = np.radians(self.poi_lat)
        self.poi_lon_rad = np.radians(self.poi_lon)
        self.poi_coord_ok = np.isfinite(self.poi_lat) & np.isfinite(self.poi_lon)
        if poi_cell is None:
            poi_cell = np.full(self.n_poi, -1, np.int64)
            for poi_id in range(self.n_poi):
                if self.poi_coord_ok[poi_id]:
                    poi_cell[poi_id] = loc_cell_id(
                        self.poi_lat[poi_id], self.poi_lon[poi_id], deg=self.loc_cell_deg
                    )
        self.poi_cell = np.asarray(poi_cell, dtype=np.int64)
        if lr_time is None:
            lr_time, lr_src, lr_dst = _empty_int(), _empty_int(), _empty_int()
        self.lr_time = np.asarray(lr_time, dtype=np.int64)
        self.lr_src = np.asarray(lr_src, dtype=np.int64)
        self.lr_dst = np.asarray(lr_dst, dtype=np.int64)
        self.split = None if split is None else np.asarray(split, dtype=np.int8)
        self.user_split = None if user_split is None else np.asarray(user_split, dtype=np.int8)
        if train_val_max_time is None and self.split is not None and self.time.size:
            tv = self.split < SPLIT_TEST
            train_val_max_time = int(self.time[tv].max()) if np.any(tv) else None
        self.train_val_max_time = None if train_val_max_time is None else int(train_val_max_time)
        self.tr_split = None if tr_split is None else np.asarray(tr_split, dtype=np.int8)
        self.ctr_split = None if ctr_split is None else np.asarray(ctr_split, dtype=np.int8)
        self.lr_split = None if lr_split is None else np.asarray(lr_split, dtype=np.int8)
        self.n_cells = LOC_CELL_MOD
        self._cache = {}
        self._adj = {}
        self._cat_adj = {}
        self._loc_adj = {}
        self._collab_cache = {}
        self._poi_users = {}
        self._user_poi_sets = {}

    def _memo(self, key, build):
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        value = build()
        if len(self._cache) > 2048:
            self._cache.clear()
        self._cache[key] = value
        return value

    def set_query_policy(self, policy):
        """strict_time | include_all (causal_all only; train/val always visible)."""
        policy = "strict_time" if policy in (None, "", "strict_time") else str(policy)
        if policy not in ("strict_time", "include_all"):
            raise ValueError("query_policy must be strict_time or include_all")
        if policy != self.query_policy:
            self._cache.clear()
            self._adj.clear()
            self._cat_adj.clear()
            self._loc_adj.clear()
            self._collab_cache.clear()
            self._poi_users.clear()
            self._user_poi_sets.clear()
        self.query_policy = policy

    def _use_include_all(self):
        return self.kind == "causal_all" and self.query_policy == "include_all" and self.split is not None

    def _prefix(self, times, as_of):
        return int(np.searchsorted(times, int(as_of), side="right"))

    def _global_visible(self, as_of):
        """Indices of city-wide check-ins visible at as_of under the active policy."""
        if self._use_include_all():
            return np.flatnonzero((self.split < SPLIT_TEST) | (self.time <= int(as_of)))
        k = self._prefix(self.time, as_of)
        return np.arange(k, dtype=np.int64)

    def _edge_visible(self, times, splits, as_of):
        if splits is None or not self._use_include_all():
            k = self._prefix(times, as_of)
            return np.arange(k, dtype=np.int64)
        return np.flatnonzero((splits < SPLIT_TEST) | (times <= int(as_of)))

    def log_popularity(self, as_of):
        def build():
            idx = self._global_visible(as_of)
            counts = np.bincount(self.poi[idx], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("pop", self.query_policy, int(as_of)), build)

    def log_time_popularity(self, as_of, alpha=1.0):
        """Bayesian-smoothed share of visits with time <= as_of (strict prefix).

        feature_i = log( (alpha + count_i) / (alpha * n_poi + N_t) * n_poi + eps )
        so a uniform prior yields ~0 regardless of how large N_t is. Never includes
        future check-ins. Monotone in as_of for raw counts; share is scale-stable.
        """

        def build():
            alpha_f = max(float(alpha), 0.0)
            # Always strict time prefix for this feature (no include_all inflation).
            k = self._prefix(self.time, as_of)
            counts = np.bincount(self.poi[:k], minlength=self.n_poi).astype(np.float64)
            total = float(counts.sum())
            denom = alpha_f * float(self.n_poi) + total
            if denom <= 0.0:
                share = np.full(self.n_poi, 1.0 / max(self.n_poi, 1), dtype=np.float64)
            else:
                share = (alpha_f + counts) / denom
            # Rescale by n_poi so uniform → ~1 before log → ~0 after log.
            feat = np.log(share * float(max(self.n_poi, 1)) + 1e-12)
            return feat.astype(np.float32)

        return self._memo(("tpop", float(alpha), int(as_of)), build)

    def time_popularity_counts(self, as_of):
        """Raw cumulative POI counts with time <= as_of (for tests / diagnostics)."""

        def build():
            k = self._prefix(self.time, as_of)
            return np.bincount(self.poi[:k], minlength=self.n_poi).astype(np.float32)

        return self._memo(("tpopc", int(as_of)), build)

    def _user_stop(self, uid, as_of):
        uid = int(uid)
        if uid <= 0 or uid >= self.n_users:
            return 0, 0
        start = int(self.user_ptr[uid])
        end = int(self.user_ptr[uid + 1])
        if start == end:
            return start, start
        query = int(as_of)
        if self._use_include_all() and self.train_val_max_time is not None:
            query = max(query, self.train_val_max_time)
        stop = start + int(np.searchsorted(self.user_time[start:end], query, side="right"))
        return start, stop

    def _user_visible(self, start, stop, as_of):
        if start == stop:
            return np.zeros(0, dtype=bool)
        if not self._use_include_all() or self.user_split is None:
            return np.ones(stop - start, dtype=bool)
        times = self.user_time[start:stop]
        splits = self.user_split[start:stop]
        return (splits < SPLIT_TEST) | (times <= int(as_of))

    def user_poi_counts(self, uid, as_of):
        def build():
            start, stop = self._user_stop(uid, as_of)
            mask = self._user_visible(start, stop, as_of)
            return np.bincount(self.user_poi[start:stop][mask], minlength=self.n_poi).astype(np.float32)

        return self._memo(("upc", self.query_policy, int(uid), int(as_of)), build)

    def user_transition_counts(self, uid, as_of, source):
        """How often this user left `source` for each POI. The edge time is the arrival."""

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(source) < 0:
                return feat
            start, stop = self._user_stop(uid, as_of)
            mask = self._user_visible(start, stop, as_of)
            take = (self.user_src[start:stop] == int(source)) & mask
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
            mask = self._user_visible(start, stop, as_of)
            pois = self.user_poi[start:stop][mask]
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
            mask = self._user_visible(start, stop, as_of)
            cats = self.user_cat[start:stop][mask]
            cats = cats[cats >= 0]
            return np.bincount(cats, minlength=self.n_categories).astype(np.float32)

        return self._memo(("ucc", self.query_policy, int(uid), int(as_of)), build)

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
            idx = self._global_visible(as_of)
            mask = self.hour[idx] == int(hour)
            counts = np.bincount(self.poi[idx][mask], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("hour", self.query_policy, int(as_of), int(hour)), build)

    def log_category_transition(self, as_of, category):
        def build():
            feat = np.zeros(self.n_poi, np.float32)
            if int(category) < 0:
                return feat
            idx = self._edge_visible(self.ctr_time, self.ctr_split, as_of)
            mask = self.ctr_cat[idx] == int(category)
            counts = np.bincount(self.ctr_poi[idx][mask], minlength=self.n_poi)
            return np.log1p(counts.astype(np.float32))

        return self._memo(("ctr", self.query_policy, int(as_of), int(category)), build)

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
            idx = self._edge_visible(self.ctr_time, self.ctr_split, as_of)
            mask = self.ctr_cat[idx] == int(category)
            if not np.any(mask):
                return feat
            dst = self.ctr_poi[idx][mask]
            dst_cat = self.poi_category[dst]
            ok = dst_cat >= 0
            if not np.any(ok):
                return feat
            cat_counts = np.bincount(dst_cat[ok], minlength=self.n_categories).astype(np.float32)
            known = self.poi_category >= 0
            feat[known] = np.log1p(cat_counts[self.poi_category[known]])
            return feat

        return self._memo(("cctr", self.query_policy, int(as_of), int(category)), build)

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

    def user_cf_multihop(self, uid, as_of, gamma):
        """User-based CF via bipartite walk user→POI→user→POI (3 hops).

        Step 1: current user's causal POI visits (degree-normalized).
        Step 2: for each visited POI, spread to users who also visited it,
                weighted 1/sqrt(deg_poi) × 1/sqrt(deg_user) (symmetric
                degree normalization damps hubs on both sides).
        Step 3: from each reached user, collect their POI visits with the
                same degree normalization.

        Self-visits are excluded (the walk never returns mass to uid).
        gamma is applied per hop (mass × gamma^3 total). Causal: only
        history with time ≤ as_of.
        """

        def build():
            feat = np.zeros(self.n_poi, np.float32)
            uid_int = int(uid)
            if uid_int <= 0 or uid_int >= self.n_users or float(gamma) <= 0.0:
                return feat
            g = float(gamma)

            my_start, my_stop = self._user_stop(uid_int, as_of)
            if my_start == my_stop:
                return feat
            my_pois = self.user_poi[my_start:my_stop]
            my_counts = np.bincount(my_pois, minlength=self.n_poi).astype(np.float64)
            my_degree = float(my_counts.sum())
            if my_degree <= 0.0:
                return feat

            poi_user_degree = np.zeros(self.n_poi, np.float64)
            user_poi_degree = np.zeros(self.n_users, np.float64)
            user_counts = {}
            for other in range(1, self.n_users):
                ostart, ostop = self._user_stop(other, as_of)
                if ostart == ostop:
                    continue
                opois = self.user_poi[ostart:ostop]
                oc = np.bincount(opois, minlength=self.n_poi).astype(np.float64)
                deg = float(oc.sum())
                user_poi_degree[other] = deg
                user_counts[other] = oc
                poi_user_degree += (oc > 0).astype(np.float64)

            # Step 1: user→POI (degree-norm by user activity)
            poi_mass = my_counts / my_degree  # row-normalized

            # Step 2: POI→user (degree-norm by poi popularity among users)
            user_mass = np.zeros(self.n_users, np.float64)
            for other, oc in user_counts.items():
                if other == uid_int:
                    continue
                o_deg = user_poi_degree[other]
                if o_deg <= 0.0:
                    continue
                shared_pois = np.flatnonzero((my_counts > 0) & (oc > 0))
                if shared_pois.size == 0:
                    continue
                for p in shared_pois:
                    pd = poi_user_degree[p]
                    if pd > 0.0:
                        user_mass[other] += poi_mass[p] / pd

            # Step 3: user→POI (collect POIs from similar users, degree-norm)
            result = np.zeros(self.n_poi, np.float64)
            for other in np.flatnonzero(user_mass):
                other = int(other)
                oc = user_counts.get(other)
                if oc is None:
                    continue
                o_deg = user_poi_degree[other]
                if o_deg <= 0.0:
                    continue
                result += user_mass[other] * (oc / o_deg)

            feat = (g ** 3 * result).astype(np.float32)
            return feat

        return self._memo(("ucfmh", int(uid), int(as_of), float(gamma)), build)

    def _asof_poi_users(self, as_of):
        """Inverted index: for each POI, users who visited it with time <= as_of."""
        key = int(as_of)
        hit = self._poi_users.get(key)
        if hit is not None:
            return hit
        buckets = [[] for _ in range(self.n_poi)]
        for other in range(1, self.n_users):
            ostart, ostop = self._user_stop(other, as_of)
            if ostart == ostop:
                continue
            for poi in np.unique(self.user_poi[ostart:ostop]).tolist():
                buckets[int(poi)].append(other)
        rows = [np.asarray(users, dtype=np.int64) for users in buckets]
        if len(self._poi_users) > 8:
            self._poi_users.clear()
            self._user_poi_sets.clear()
        self._poi_users[key] = rows
        return rows

    def _asof_user_poi_set(self, uid, as_of):
        """Unique POIs visited by uid with time <= as_of (set of ints)."""
        key = (int(uid), int(as_of))
        hit = self._user_poi_sets.get(key)
        if hit is not None:
            return hit
        start, stop = self._user_stop(uid, as_of)
        if start == stop:
            pois = frozenset()
        else:
            pois = frozenset(int(p) for p in np.unique(self.user_poi[start:stop]).tolist())
        if len(self._user_poi_sets) > 4096:
            self._user_poi_sets.clear()
        self._user_poi_sets[key] = pois
        return pois

    def user_cf_neighbors(self, uid, as_of, top_k=8, min_shared=2, soft=False, soft_temp=1.0):
        """Similar users via causal co-visit cosine; self excluded.

        Weight = |P_i ∩ P_j| / sqrt(|P_i|·|P_j|) (same form as train-only user_gnn).
        Keep only neighbors with |∩| >= min_shared.
        Default: hard top-k then L1-normalize.
        soft=True: keep all qualifying neighbors; softmax(weight / soft_temp) (k=∞).
        Returns (ids, weights); empty arrays when cold / unknown.
        """

        def build():
            empty = (np.zeros(0, np.int64), np.zeros(0, np.float32))
            uid_int = int(uid)
            k = int(top_k)
            need = int(min_shared)
            use_soft = bool(soft)
            if uid_int <= 0 or uid_int >= self.n_users or need < 1:
                return empty
            if not use_soft and k < 1:
                return empty
            mine = self._asof_user_poi_set(uid_int, as_of)
            if not mine:
                return empty
            mine_size = float(len(mine))
            candidates = {}
            poi_users = self._asof_poi_users(as_of)
            for poi in mine:
                for other in poi_users[int(poi)].tolist():
                    if other == uid_int:
                        continue
                    candidates[int(other)] = candidates.get(int(other), 0) + 1
            scored = []
            for other, inter in candidates.items():
                if inter < need:
                    continue
                other_set = self._asof_user_poi_set(other, as_of)
                if not other_set:
                    continue
                # Recompute exact intersection (candidate count is upper bound).
                exact = len(mine & other_set)
                if exact < need:
                    continue
                weight = exact / float(np.sqrt(mine_size * len(other_set)))
                if weight <= 0.0:
                    continue
                scored.append((weight, int(other)))
            if not scored:
                return empty
            scored.sort(key=lambda item: (-item[0], item[1]))
            if not use_soft:
                scored = scored[:k]
            ids = np.asarray([other for _w, other in scored], dtype=np.int64)
            weights = np.asarray([w for w, _other in scored], dtype=np.float32)
            if use_soft:
                t = max(float(soft_temp), 1e-6)
                logits = weights.astype(np.float64) / t
                logits = logits - float(np.max(logits))
                w = np.exp(logits)
                total = float(w.sum())
                if total <= 0.0:
                    return empty
                return ids, (w / total).astype(np.float32)
            total = float(weights.sum())
            if total <= 0.0:
                return empty
            return ids, (weights / total).astype(np.float32)

        soft_key = 1 if soft else 0
        return self._memo(
            ("ucfnb", int(uid), int(as_of), int(top_k), int(min_shared), soft_key, float(soft_temp)),
            build,
        )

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
            idx = self._edge_visible(self.tr_time, self.tr_split, as_of)
            src = self.tr_src[idx]
            dst = self.tr_dst[idx]
            taken = src == int(source)
            feat += np.bincount(dst[taken], minlength=self.n_poi)
            return feat

        return self._memo(("tr", self.query_policy, int(as_of), int(source)), build)

    def _topk_ids(self, counts, k, soft=False, soft_temp=1.0):
        """Return (ids, probs) for positive counts.

        Default: hard top-k then L1-normalize.
        soft=True: keep all positive (k=∞) with softmax(log(count+eps)/temp).
        """
        counts = np.asarray(counts, dtype=np.float64)
        k = int(k)
        if counts.size == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        positive = np.flatnonzero(counts > 0)
        if positive.size == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        if soft:
            ids = positive.astype(np.int64, copy=False)
            t = max(float(soft_temp), 1e-6)
            logits = np.log(counts[ids] + 1e-8) / t
            logits = logits - float(np.max(logits))
            w = np.exp(logits)
            total = float(w.sum())
            if total <= 0.0:
                return np.zeros(0, np.int64), np.zeros(0, np.float32)
            order = np.argsort(-w)
            return ids[order], (w[order] / total).astype(np.float32, copy=False)
        if k <= 0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        if positive.size > k:
            part = np.argpartition(counts[positive], -k)[-k:]
            positive = positive[part]
        order = np.argsort(-counts[positive])
        ids = positive[order].astype(np.int64, copy=False)
        weights = counts[ids].astype(np.float32, copy=False)
        total = float(weights.sum())
        if total <= 0.0:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        return ids, (weights / total).astype(np.float32, copy=False)

    def topk_poi_transition(self, as_of, source, k=DEFAULT_EMBED_TOPK, soft=False, soft_temp=1.0):
        return self._topk_ids(self.transition_counts(as_of, source), k, soft=soft, soft_temp=soft_temp)

    def cat_cat_counts(self, as_of, category):
        def build():
            feat = np.zeros(self.n_categories, np.float32)
            if int(category) < 0 or self.n_categories == 0:
                return feat
            idx = self._edge_visible(self.ctr_time, self.ctr_split, as_of)
            mask = self.ctr_cat[idx] == int(category)
            if not np.any(mask):
                return feat
            dst = self.ctr_poi[idx][mask]
            dst_cat = self.poi_category[dst]
            ok = dst_cat >= 0
            if not np.any(ok):
                return feat
            return np.bincount(dst_cat[ok], minlength=self.n_categories).astype(np.float32)

        return self._memo(("ccat", int(as_of), int(category)), build)

    def topk_cat_cat(self, as_of, category, k=DEFAULT_EMBED_TOPK, soft=False, soft_temp=1.0):
        return self._topk_ids(self.cat_cat_counts(as_of, category), k, soft=soft, soft_temp=soft_temp)

    def loc_transition_counts(self, as_of, cell):
        def build():
            feat = np.zeros(self.n_cells, np.float32)
            if int(cell) < 0:
                return feat
            k = self._prefix(self.lr_time, as_of)
            mask = self.lr_src[:k] == int(cell)
            if np.any(mask):
                counts = np.bincount(self.lr_dst[:k][mask], minlength=self.n_cells)
                feat = counts.astype(np.float32)
            return feat

        return self._memo(("lr", int(as_of), int(cell)), build)

    def topk_loc_loc(self, as_of, cell, k=DEFAULT_EMBED_TOPK, soft=False, soft_temp=1.0):
        return self._topk_ids(self.loc_transition_counts(as_of, cell), k, soft=soft, soft_temp=soft_temp)

    def poi_cat_counts(self, as_of, source):
        def build():
            feat = np.zeros(self.n_categories, np.float32)
            if int(source) < 0 or self.n_categories == 0:
                return feat
            k = self._prefix(self.tr_time, as_of)
            mask = self.tr_src[:k] == int(source)
            if not np.any(mask):
                return feat
            dst = self.tr_dst[:k][mask]
            dst_cat = self.poi_category[dst]
            ok = dst_cat >= 0
            if not np.any(ok):
                return feat
            return np.bincount(dst_cat[ok], minlength=self.n_categories).astype(np.float32)

        return self._memo(("pcat", int(as_of), int(source)), build)

    def topk_poi_cat(self, as_of, source, k=DEFAULT_EMBED_TOPK, soft=False, soft_temp=1.0):
        return self._topk_ids(self.poi_cat_counts(as_of, source), k, soft=soft, soft_temp=soft_temp)

    def poi_loc_counts(self, as_of, source):
        def build():
            feat = np.zeros(self.n_cells, np.float32)
            if int(source) < 0:
                return feat
            k = self._prefix(self.tr_time, as_of)
            mask = self.tr_src[:k] == int(source)
            if not np.any(mask):
                return feat
            dst = self.tr_dst[:k][mask]
            cells = self.poi_cell[dst]
            ok = cells >= 0
            if not np.any(ok):
                return feat
            return np.bincount(cells[ok], minlength=self.n_cells).astype(np.float32)

        return self._memo(("ploc", int(as_of), int(source)), build)

    def topk_poi_loc(self, as_of, source, k=DEFAULT_EMBED_TOPK, soft=False, soft_temp=1.0):
        return self._topk_ids(self.poi_loc_counts(as_of, source), k, soft=soft, soft_temp=soft_temp)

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
        return self._normalize_rows(self._adjacency(as_of))

    @staticmethod
    def _normalize_rows(rows):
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

    @staticmethod
    def _walk_mass(adj, n, source, hops, gamma):
        """k-hop mass on a row-stochastic sparse adj: gamma^h * P^h e_source (h=hops)."""
        feat = np.zeros(int(n), np.float32)
        if int(source) < 0 or int(hops) < 1 or int(source) >= int(n):
            return feat
        g = float(gamma)
        if g <= 0.0:
            return feat
        mass = np.zeros(int(n), np.float32)
        mass[int(source)] = 1.0
        for _step in range(int(hops)):
            nxt = np.zeros(int(n), np.float32)
            for row in np.flatnonzero(mass):
                dest, weight = adj[int(row)]
                if dest.size == 0:
                    continue
                nxt[dest] += mass[int(row)] * weight
            mass = (g * nxt).astype(np.float32, copy=False)
        return mass

    def _cat_adjacency(self, as_of):
        """Sparse cat→cat count rows from causal ctr edges (src cat → dst majority cat)."""
        key = int(as_of)
        hit = self._cat_adj.get(key)
        if hit is not None:
            return hit
        empty = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        rows = [empty] * self.n_categories
        if self.n_categories == 0:
            self._cat_adj[key] = rows
            return rows
        k = self._prefix(self.ctr_time, as_of)
        weights = defaultdict(lambda: defaultdict(float))
        for src_cat, dst_poi in zip(self.ctr_cat[:k].tolist(), self.ctr_poi[:k].tolist()):
            src_cat = int(src_cat)
            dst_cat = int(self.poi_category[int(dst_poi)])
            if src_cat < 0 or dst_cat < 0:
                continue
            weights[src_cat][dst_cat] += 1.0
        for src, dests in weights.items():
            items = sorted(dests.items())
            rows[src] = (
                np.asarray([dst for dst, _weight in items], dtype=np.int64),
                np.asarray([weight for _dst, weight in items], dtype=np.float32),
            )
        if len(self._cat_adj) > 32:
            self._cat_adj.clear()
        self._cat_adj[key] = rows
        return rows

    def _loc_adjacency(self, as_of):
        """Sparse loc-cell→loc-cell count rows from causal lr_* edges."""
        key = int(as_of)
        hit = self._loc_adj.get(key)
        if hit is not None:
            return hit
        empty = (np.zeros(0, np.int64), np.zeros(0, np.float32))
        rows = [empty] * self.n_cells
        k = self._prefix(self.lr_time, as_of)
        weights = defaultdict(lambda: defaultdict(float))
        for src, dst in zip(self.lr_src[:k].tolist(), self.lr_dst[:k].tolist()):
            src = int(src)
            dst = int(dst)
            if src < 0 or dst < 0:
                continue
            weights[src][dst] += 1.0
        for src, dests in weights.items():
            items = sorted(dests.items())
            rows[src] = (
                np.asarray([dst for dst, _weight in items], dtype=np.int64),
                np.asarray([weight for _dst, weight in items], dtype=np.float32),
            )
        if len(self._loc_adj) > 32:
            self._loc_adj.clear()
        self._loc_adj[key] = rows
        return rows

    def multihop_norm_mass(self, as_of, source, hops, gamma):
        """POI→POI k-hop mass: row-normalized transition probs × per-hop gamma.

        Separate from 1-hop `transition_counts` and from raw `multihop_counts`.
        After `hops` steps the mass is gamma^hops * P^hops e_source (no 1-hop mix-in).
        """
        adj = self._row_normalized_adjacency(as_of)
        return self._walk_mass(adj, self.n_poi, source, hops, gamma)

    def cat_multihop_norm_mass(self, as_of, category, hops, gamma):
        """Cat→cat k-hop mass, broadcast onto POIs of each destination category."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(category) < 0 or self.n_categories == 0:
            return feat
        adj = self._normalize_rows(self._cat_adjacency(as_of))
        mass = self._walk_mass(adj, self.n_categories, category, hops, gamma)
        known = self.poi_category >= 0
        feat[known] = mass[self.poi_category[known]]
        return feat

    def loc_multihop_norm_mass(self, as_of, cell, hops, gamma):
        """Loc-cell→loc-cell k-hop mass, mapped onto POIs in each destination cell."""
        feat = np.zeros(self.n_poi, np.float32)
        if int(cell) < 0:
            return feat
        adj = self._normalize_rows(self._loc_adjacency(as_of))
        mass = self._walk_mass(adj, self.n_cells, cell, hops, gamma)
        known = self.poi_cell >= 0
        feat[known] = mass[self.poi_cell[known]]
        return feat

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

    def distance_kernel(
        self,
        lat_deg,
        lon_deg,
        bandwidth_km,
        mode="exp",
        tau=None,
        temp=None,
    ):
        """Smooth distance features. Missing coordinates are 0.

        mode:
          - exp: exp(-km / bandwidth)  (default; already soft, not a hard radius cut)
          - gaussian: exp(-(km / bandwidth)^2)
          - sigmoid: sigmoid((tau - km) / temp)
        """
        feat = np.zeros(self.n_poi, np.float32)
        if not np.isfinite(lat_deg) or not np.isfinite(lon_deg) or float(bandwidth_km) <= 0.0:
            return feat
        km = self._haversine_km(lat_deg, lon_deg)
        ok = self.poi_coord_ok & np.isfinite(km)
        mode = str(mode or "exp").lower()
        if mode in {"", "exp", "exponential"}:
            feat[ok] = np.exp(-km[ok] / float(bandwidth_km)).astype(np.float32)
        elif mode in {"gaussian", "gauss", "rbf"}:
            z = km[ok] / float(bandwidth_km)
            feat[ok] = np.exp(-(z * z)).astype(np.float32)
        elif mode == "sigmoid":
            t = float(temp if temp is not None else 1.0)
            thr = float(tau if tau is not None else bandwidth_km)
            t = max(t, 1e-6)
            feat[ok] = (1.0 / (1.0 + np.exp(-(thr - km[ok]) / t))).astype(np.float32)
        else:
            raise ValueError(f"unknown distance kernel mode: {mode}")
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

    def knn_soft(self, lat_deg, lon_deg, temp=1.0, mode="softmax", tau=5.0):
        """Soft neighborhood over all coordinate-valid POIs (k=∞).

        mode:
          - softmax: softmax(-km / temp) over valid POIs
          - sigmoid: sigmoid((tau - km) / temp) per POI (not normalized)
        """
        feat = np.zeros(self.n_poi, np.float32)
        if not np.isfinite(lat_deg) or not np.isfinite(lon_deg):
            return feat
        km = self._haversine_km(lat_deg, lon_deg)
        ok = np.flatnonzero(self.poi_coord_ok & np.isfinite(km))
        if ok.size == 0:
            return feat
        t = max(float(temp), 1e-6)
        mode = str(mode or "softmax").lower()
        if mode in {"softmax", "full_softmax", "sm"}:
            x = -km[ok] / t
            x = x - float(np.max(x))
            w = np.exp(x)
            denom = float(w.sum())
            if denom > 0.0:
                feat[ok] = (w / denom).astype(np.float32)
        elif mode == "sigmoid":
            feat[ok] = (1.0 / (1.0 + np.exp(-(float(tau) - km[ok]) / t))).astype(np.float32)
        else:
            raise ValueError(f"unknown knn_soft mode: {mode}")
        return feat


def _pack_group(rows, vocab, offset_hours, into, split_id=SPLIT_TRAIN):
    split_id = int(split_id)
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
            into["split"].append(split_id)
            pair = _finite_pair(event.get("lat"), event.get("lon"))
            if pair is not None:
                into["lat_sum"][poi] += pair[0]
                into["lon_sum"][poi] += pair[1]
                into["coord_n"][poi] += 1.0
            if cat >= 0 and into["cat_votes"] is not None:
                into["cat_votes"][poi, cat] += 1
            if uid != 0:
                source = int(prev[0]) if prev is not None else -1
                into["users"][uid].append((unix, int(poi), int(cat), source, split_id))
            if prev is not None:
                prev_poi, prev_cat = prev
                into["tr_time"].append(unix)
                into["tr_src"].append(prev_poi)
                into["tr_dst"].append(int(poi))
                into["tr_split"].append(split_id)
                if prev_cat >= 0:
                    into["ctr_time"].append(unix)
                    into["ctr_cat"].append(prev_cat)
                    into["ctr_poi"].append(int(poi))
                    into["ctr_split"].append(split_id)
            prev = (int(poi), int(cat))


def build_signal_index(row_groups, vocab, offset_hours, kind="train", split_ids=None):
    """row_groups is a list of row lists. Edges do not cross groups.

    split_ids (optional) parallels row_groups with SPLIT_* codes; required for causal_all
    include_all queries that must keep all train/val visible.
    """
    n_categories = len(vocab.categories)
    into = {
        "time": [],
        "poi": [],
        "hour": [],
        "split": [],
        "lat_sum": np.zeros(vocab.n_poi, np.float64),
        "lon_sum": np.zeros(vocab.n_poi, np.float64),
        "coord_n": np.zeros(vocab.n_poi, np.float64),
        "cat_votes": np.zeros((vocab.n_poi, n_categories), np.int64) if n_categories else None,
        "users": defaultdict(list),
        "tr_time": [],
        "tr_src": [],
        "tr_dst": [],
        "tr_split": [],
        "ctr_time": [],
        "ctr_cat": [],
        "ctr_poi": [],
        "ctr_split": [],
    }
    if split_ids is None:
        split_ids = [SPLIT_TRAIN] * len(row_groups)
    if len(split_ids) != len(row_groups):
        raise ValueError("split_ids must parallel row_groups")
    for rows, split_id in zip(row_groups, split_ids):
        if rows:
            _pack_group(rows, vocab, offset_hours, into, split_id=split_id)
    time = np.asarray(into["time"], dtype=np.int64)
    poi = np.asarray(into["poi"], dtype=np.int64)
    hour = np.asarray(into["hour"], dtype=np.int16)
    split = np.asarray(into["split"], dtype=np.int8)
    if time.size:
        order = np.argsort(time, kind="mergesort")
        time, poi, hour, split = time[order], poi[order], hour[order], split[order]
    else:
        time, poi, hour = _empty_int(), _empty_int(), _empty_int(np.int16)
        split = np.zeros(0, np.int8)

    def _sorted_edges(times, *columns):
        times = np.asarray(times, dtype=np.int64)
        columns = [np.asarray(column) for column in columns]
        if times.size == 0:
            return (times,) + tuple(column for column in columns)
        order = np.argsort(times, kind="mergesort")
        return (times[order],) + tuple(column[order] for column in columns)

    tr_time, tr_src, tr_dst, tr_split = _sorted_edges(
        into["tr_time"], into["tr_src"], into["tr_dst"], into["tr_split"]
    )
    ctr_time, ctr_cat, ctr_poi, ctr_split = _sorted_edges(
        into["ctr_time"], into["ctr_cat"], into["ctr_poi"], into["ctr_split"]
    )
    tr_src = tr_src.astype(np.int64, copy=False) if tr_time.size else _empty_int()
    tr_dst = tr_dst.astype(np.int64, copy=False) if tr_time.size else _empty_int()
    tr_split = tr_split.astype(np.int8, copy=False) if tr_time.size else np.zeros(0, np.int8)
    ctr_cat = ctr_cat.astype(np.int16, copy=False) if ctr_time.size else _empty_int(np.int16)
    ctr_poi = ctr_poi.astype(np.int64, copy=False) if ctr_time.size else _empty_int()
    ctr_split = ctr_split.astype(np.int8, copy=False) if ctr_time.size else np.zeros(0, np.int8)

    user_ptr = np.zeros(vocab.n_users + 1, np.int64)
    user_time_parts = []
    user_poi_parts = []
    user_cat_parts = []
    user_src_parts = []
    user_split_parts = []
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
            user_split_parts.append(np.asarray([item[4] for item in rows], dtype=np.int8))
            cursor += len(rows)
    user_ptr[vocab.n_users] = cursor
    user_time = np.concatenate(user_time_parts) if user_time_parts else _empty_int()
    user_poi = np.concatenate(user_poi_parts) if user_poi_parts else _empty_int()
    user_cat = np.concatenate(user_cat_parts) if user_cat_parts else _empty_int(np.int16)
    user_src = np.concatenate(user_src_parts) if user_src_parts else _empty_int()
    user_split = np.concatenate(user_split_parts) if user_split_parts else np.zeros(0, np.int8)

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

    cell_deg = float(DEFAULT_LOC_CELL_DEG)
    poi_cell = np.full(vocab.n_poi, -1, np.int64)
    for poi_id in range(vocab.n_poi):
        if ok[poi_id]:
            poi_cell[poi_id] = loc_cell_id(poi_lat[poi_id], poi_lon[poi_id], deg=cell_deg)
    lr_times = []
    lr_srcs = []
    lr_dsts = []
    if tr_time.size:
        for stamp, src, dst in zip(tr_time.tolist(), tr_src.tolist(), tr_dst.tolist()):
            src_cell = int(poi_cell[int(src)])
            dst_cell = int(poi_cell[int(dst)])
            if src_cell >= 0 and dst_cell >= 0:
                lr_times.append(int(stamp))
                lr_srcs.append(src_cell)
                lr_dsts.append(dst_cell)
    lr_time, lr_src, lr_dst = _sorted_edges(lr_times, lr_srcs, lr_dsts)
    lr_src = lr_src.astype(np.int64, copy=False) if lr_time.size else _empty_int()
    lr_dst = lr_dst.astype(np.int64, copy=False) if lr_time.size else _empty_int()

    tv = split < SPLIT_TEST
    train_val_max_time = int(time[tv].max()) if time.size and np.any(tv) else None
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
        poi_cell=poi_cell,
        lr_time=lr_time.astype(np.int64, copy=False),
        lr_src=lr_src,
        lr_dst=lr_dst,
        loc_cell_deg=cell_deg,
        kind=kind,
        split=split,
        user_split=user_split,
        tr_split=tr_split,
        ctr_split=ctr_split,
        train_val_max_time=train_val_max_time,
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
        poi_cell=index.poi_cell,
        lr_time=index.lr_time,
        lr_src=index.lr_src,
        lr_dst=index.lr_dst,
        loc_cell_deg=np.asarray([float(index.loc_cell_deg)]),
        split=np.asarray([] if index.split is None else index.split, dtype=np.int8),
        user_split=np.asarray([] if index.user_split is None else index.user_split, dtype=np.int8),
        tr_split=np.asarray([] if index.tr_split is None else index.tr_split, dtype=np.int8),
        ctr_split=np.asarray([] if index.ctr_split is None else index.ctr_split, dtype=np.int8),
        train_val_max_time=np.asarray(
            [-1 if index.train_val_max_time is None else int(index.train_val_max_time)], dtype=np.int64
        ),
    )


def load_signal_index(path, kind=None):
    blob = np.load(path, allow_pickle=False)
    version = str(blob["version"][0])
    if version != SIGNAL_VERSION:
        raise ValueError(f"signal version {version} != {SIGNAL_VERSION}; run prepare.py again")
    if kind is None:
        name = Path(path).name
        if "causal_all" in name:
            kind = "causal_all"
        elif "train_val" in name:
            kind = "train_val"
        else:
            kind = "train"
    loc_cell_deg = float(blob["loc_cell_deg"][0]) if "loc_cell_deg" in blob.files else DEFAULT_LOC_CELL_DEG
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
        poi_cell=blob["poi_cell"] if "poi_cell" in blob.files else None,
        lr_time=blob["lr_time"] if "lr_time" in blob.files else None,
        lr_src=blob["lr_src"] if "lr_src" in blob.files else None,
        lr_dst=blob["lr_dst"] if "lr_dst" in blob.files else None,
        loc_cell_deg=loc_cell_deg,
        kind=kind,
        split=blob["split"] if "split" in blob.files and blob["split"].size else None,
        user_split=blob["user_split"] if "user_split" in blob.files and blob["user_split"].size else None,
        tr_split=blob["tr_split"] if "tr_split" in blob.files and blob["tr_split"].size else None,
        ctr_split=blob["ctr_split"] if "ctr_split" in blob.files and blob["ctr_split"].size else None,
        train_val_max_time=(
            None
            if "train_val_max_time" not in blob.files or int(blob["train_val_max_time"][0]) < 0
            else int(blob["train_val_max_time"][0])
        ),
    )
