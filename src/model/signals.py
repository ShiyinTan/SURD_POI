"""Optional candidate logits. Each flag is one learned scale.

The feature is the raw log1p count, recency weight, or distance kernel, multiplied
by a scale that starts at 1. Flags that are off register no parameter and add
nothing. Counts come from the attached SignalIndex. The current window is added
only for visits that are not already in that index (see hist_origin).
"""

import numpy as np
import torch
import torch.nn as nn

from src.data.features import ORIGIN_CURRENT, ORIGIN_TRAIN
from src.data.signals import SIGNAL_FLAGS, civil_hour, civil_hour_of_week


def scale_name(flag):
    return "scale_" + flag[len("use_") :]


def _add_origin(origin, kind):
    # The train index already stores train visits. train_val also stores validation.
    # causal_all stores every split; window rows must not be double-counted.
    if kind == "causal_all":
        return False
    if kind == "train_val":
        return int(origin) == ORIGIN_CURRENT
    return int(origin) != ORIGIN_TRAIN


def _how_from_time_features(hour_sin, hour_cos, dow_sin, dow_cos):
    hour = int(round((np.arctan2(hour_sin, hour_cos) % (2.0 * np.pi)) * 24.0 / (2.0 * np.pi))) % 24
    weekday = int(round((np.arctan2(dow_sin, dow_cos) % (2.0 * np.pi)) * 7.0 / (2.0 * np.pi))) % 7
    return int(weekday * 24 + hour)


def _window(batch, index, decay):
    poi = batch.poi.detach().cpu().numpy()
    category = batch.category.detach().cpu().numpy()
    valid = batch.valid.detach().cpu().numpy()
    origin = batch.origin.detach().cpu().numpy()
    loc = batch.loc.detach().cpu().numpy()
    time = batch.time.detach().cpu().numpy()
    batch_size = poi.shape[0]
    kind = getattr(index, "kind", "train")
    poi_add = np.zeros((batch_size, index.n_poi), np.float32)
    cat_add = np.zeros((batch_size, index.n_categories), np.float32)
    how_add = np.zeros((batch_size, index.n_poi), np.float32)
    how_bin = np.full(batch_size, -1, np.int64)
    repeat = np.zeros((batch_size, index.n_poi), np.float32)
    last_poi = np.full(batch_size, -1, np.int64)
    last_poi2 = np.full(batch_size, -1, np.int64)
    last_cat = np.full(batch_size, -1, np.int64)
    added_pois = [[] for _ in range(batch_size)]
    added_edges = [[] for _ in range(batch_size)]
    lat = np.full(batch_size, np.nan, np.float64)
    lon = np.full(batch_size, np.nan, np.float64)
    for row in range(batch_size):
        steps = np.flatnonzero(valid[row])
        if steps.size == 0:
            continue
        last = int(steps[-1])
        how_bin[row] = _how_from_time_features(
            float(time[row, last, 0]),
            float(time[row, last, 1]),
            float(time[row, last, 2]),
            float(time[row, last, 3]),
        )
        prev_poi = -1
        prev_cat = -1
        prev2 = -1
        for step in steps:
            step = int(step)
            venue = int(poi[row, step])
            target = venue - 2 if venue >= 2 else -1
            if not (0 <= target < index.n_poi):
                target = -1
            gap_hours = float(np.exp(float(time[row, step, 4]))) if float(time[row, step, 5]) >= 0.5 else None
            step_how = _how_from_time_features(
                float(time[row, step, 0]),
                float(time[row, step, 1]),
                float(time[row, step, 2]),
                float(time[row, step, 3]),
            )
            if _add_origin(origin[row, step], kind):
                if target >= 0:
                    poi_add[row, target] += 1.0
                    added_pois[row].append(target)
                    if step_how == int(how_bin[row]):
                        how_add[row, target] += 1.0
                    if prev_poi >= 0:
                        added_edges[row].append((prev_poi, target, prev_cat, prev2, gap_hours))
                cat = int(category[row, step])
                if cat >= 2:
                    cat_index = cat - 2
                    if 0 <= cat_index < index.n_categories:
                        cat_add[row, cat_index] += 1.0
            cat = int(category[row, step])
            cat_index = -1
            if cat >= 2:
                found = cat - 2
                if 0 <= found < index.n_categories:
                    cat_index = found
                    last_cat[row] = cat_index
            if target >= 0:
                repeat[row, target] += float(decay) ** (last - step)
                last_poi2[row] = prev_poi
                last_poi[row] = target
                prev2 = prev_poi
                prev_poi = target
                prev_cat = cat_index
            else:
                prev_poi = -1
                prev_cat = -1
                prev2 = -1
                last_poi2[row] = -1
            if loc[row, step, 6] >= 0.5:
                x, y, z = loc[row, step, :3]
                z = float(np.clip(z, -1.0, 1.0))
                lat[row] = np.degrees(np.arcsin(z))
                lon[row] = np.degrees(np.arctan2(y, x))
    repeat = np.log1p(repeat)
    return {
        "poi_add": poi_add,
        "cat_add": cat_add,
        "how_add": how_add,
        "how_bin": how_bin,
        "repeat": repeat,
        "last_poi": last_poi,
        "last_poi2": last_poi2,
        "last_cat": last_cat,
        "added_pois": added_pois,
        "added_edges": added_edges,
        "lat": lat,
        "lon": lon,
    }


def _tensor(rows, device):
    array = np.stack([np.asarray(row, dtype=np.float32) for row in rows])
    return torch.from_numpy(array).to(device)


class CandidateSignals(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.use = {flag: bool(cfg.get(flag, False)) for flag in SIGNAL_FLAGS}
        if not any(self.use.values()):
            raise ValueError("CandidateSignals needs a flag set")
        self.repeat_decay = float(cfg.get("repeat_decay", 0.5))
        self.distance_km = float(cfg.get("distance_km", 5.0))
        self.multihop_hops = int(cfg.get("multihop_hops", 2))
        self.multihop_norm_hops = int(cfg.get("multihop_norm_hops", 2))
        self.multihop_norm_gamma = float(cfg.get("multihop_norm_gamma", 0.5))
        self.collab_min_overlap = int(cfg.get("collab_min_overlap", 1))
        self.session_gap_hours = float(cfg.get("session_gap_hours", 6))
        self.knn_m = int(cfg.get("knn_m", 20))
        self.shrink_alpha = float(cfg.get("shrink_alpha", 5))
        self.ppr_alpha = float(cfg.get("ppr_alpha", 0.5))
        self.ppr_iters = int(cfg.get("ppr_iters", 10))
        self.trans_decay_hours = float(cfg.get("trans_decay_hours", 24))
        self.user_multihop_hops = int(cfg.get("user_multihop_hops", 2))
        self.offset_hours = float(cfg["utc_offset_hours"])
        self.time_popularity_alpha = float(cfg.get("time_popularity_alpha", 1.0))
        inits = cfg.get("scale_init") or {}
        for flag, enabled in self.use.items():
            if enabled:
                init = float(inits.get(flag, 1.0))
                self.register_parameter(scale_name(flag), nn.Parameter(torch.tensor(float(init))))

    def parts(self, batch, index):
        """Flag name -> raw [batch, n_poi] feature, before the learned scale."""
        device = batch.poi.device
        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        uid = batch.uid.detach().cpu().numpy().astype(np.int64)
        window = _window(batch, index, self.repeat_decay)
        out = {}
        if self.use["use_popularity"]:
            out["use_popularity"] = _tensor([index.log_popularity(int(stamp)) for stamp in as_of], device)
        if self.use.get("use_time_popularity"):
            alpha = self.time_popularity_alpha
            out["use_time_popularity"] = _tensor(
                [index.log_time_popularity(int(stamp), alpha=alpha) for stamp in as_of], device
            )
        if self.use["use_user_popularity"]:
            rows = []
            for row, stamp, user in zip(range(len(as_of)), as_of, uid):
                counts = index.user_poi_counts(int(user), int(stamp)) + window["poi_add"][row]
                rows.append(np.log1p(counts))
            out["use_user_popularity"] = _tensor(rows, device)
        if self.use["use_user_transition"]:
            rows = []
            for row, stamp, user, src in zip(range(len(as_of)), as_of, uid, window["last_poi"]):
                counts = index.user_transition_counts(int(user), int(stamp), int(src)).copy()
                for edge_src, edge_dst, _edge_cat, _edge_prev2, _gap in window["added_edges"][row]:
                    if edge_src == int(src):
                        counts[edge_dst] += 1.0
                rows.append(np.log1p(counts))
            out["use_user_transition"] = _tensor(rows, device)
        if self.use["use_user_recency"]:
            rows = []
            for row, stamp, user in zip(range(len(as_of)), as_of, uid):
                recency = index.user_recency(int(user), int(stamp), self.repeat_decay).copy()
                for poi_id in window["added_pois"][row]:
                    recency *= self.repeat_decay
                    recency[poi_id] = 1.0
                rows.append(np.log1p(recency))
            out["use_user_recency"] = _tensor(rows, device)
        if self.use["use_user_category"]:
            rows = [
                index.log_user_category(int(user), int(stamp), window["cat_add"][row])
                for row, stamp, user in zip(range(len(as_of)), as_of, uid)
            ]
            out["use_user_category"] = _tensor(rows, device)
        if self.use["use_repeat"]:
            out["use_repeat"] = _tensor(window["repeat"], device)
        if self.use["use_distance"]:
            rows = [
                index.distance_kernel(lat, lon, self.distance_km)
                for lat, lon in zip(window["lat"], window["lon"])
            ]
            out["use_distance"] = _tensor(rows, device)
        if self.use["use_hour_popularity"]:
            rows = [
                index.log_hour(int(stamp), civil_hour(int(stamp), self.offset_hours)) for stamp in as_of
            ]
            out["use_hour_popularity"] = _tensor(rows, device)
        if self.use["use_category_transition"]:
            rows = [
                index.log_category_transition(int(stamp), int(cat))
                for stamp, cat in zip(as_of, window["last_cat"])
            ]
            out["use_category_transition"] = _tensor(rows, device)
        if self.use["use_cat_cat_transition"]:
            rows = [
                index.log_cat_cat_transition(int(stamp), int(cat))
                for stamp, cat in zip(as_of, window["last_cat"])
            ]
            out["use_cat_cat_transition"] = _tensor(rows, device)
        if self.use["use_user_category_transition"]:
            rows = []
            for row, stamp, user, cat in zip(range(len(as_of)), as_of, uid, window["last_cat"]):
                counts = index.user_category_transition_counts(int(user), int(stamp), int(cat)).copy()
                for _edge_src, edge_dst, edge_cat, _edge_prev2, _gap in window["added_edges"][row]:
                    if edge_cat == int(cat):
                        counts[edge_dst] += 1.0
                rows.append(np.log1p(counts))
            out["use_user_category_transition"] = _tensor(rows, device)
        if self.use["use_transition"]:
            rows = [
                np.log1p(index.transition_counts(int(stamp), int(src)))
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_transition"] = _tensor(rows, device)
        if self.use["use_multihop"]:
            rows = [
                np.log1p(index.multihop_counts(int(stamp), int(src), self.multihop_hops))
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_multihop"] = _tensor(rows, device)
        if self.use["use_multihop_norm"]:
            hops = self.multihop_norm_hops
            gamma = self.multihop_norm_gamma
            rows = [
                np.log1p(index.multihop_norm_mass(int(stamp), int(src), hops, gamma))
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_multihop_norm"] = _tensor(rows, device)
        if self.use["use_cat_multihop_norm"]:
            hops = self.multihop_norm_hops
            gamma = self.multihop_norm_gamma
            rows = [
                np.log1p(index.cat_multihop_norm_mass(int(stamp), int(cat), hops, gamma))
                for stamp, cat in zip(as_of, window["last_cat"])
            ]
            out["use_cat_multihop_norm"] = _tensor(rows, device)
        if self.use["use_loc_multihop_norm"]:
            hops = self.multihop_norm_hops
            gamma = self.multihop_norm_gamma
            rows = []
            for stamp, src in zip(as_of, window["last_poi"]):
                cell = int(index.poi_cell[int(src)]) if int(src) >= 0 else -1
                rows.append(np.log1p(index.loc_multihop_norm_mass(int(stamp), cell, hops, gamma)))
            out["use_loc_multihop_norm"] = _tensor(rows, device)
        if self.use["use_user_cf_multihop"]:
            gamma = self.multihop_norm_gamma
            rows = [
                np.log1p(index.user_cf_multihop(int(user), int(stamp), gamma))
                for stamp, user in zip(as_of, uid)
            ]
            out["use_user_cf_multihop"] = _tensor(rows, device)
        if self.use["use_collab"]:
            rows = [
                np.log1p(index.collab_counts(int(user), int(stamp), self.collab_min_overlap))
                for stamp, user in zip(as_of, uid)
            ]
            out["use_collab"] = _tensor(rows, device)
        if self.use["use_pair"]:
            rows = []
            for row, stamp, user, src2, src1 in zip(
                range(len(as_of)), as_of, uid, window["last_poi2"], window["last_poi"]
            ):
                counts = index.user_pair_counts(int(user), int(stamp), int(src2), int(src1)).copy()
                for edge_src, edge_dst, _edge_cat, edge_prev2, _gap in window["added_edges"][row]:
                    if edge_src == int(src1) and edge_prev2 == int(src2):
                        counts[edge_dst] += 1.0
                rows.append(np.log1p(counts))
            out["use_pair"] = _tensor(rows, device)
        if self.use["use_tfidf"]:
            rows = []
            for row, stamp, user in zip(range(len(as_of)), as_of, uid):
                counts = index.user_poi_counts(int(user), int(stamp)) + window["poi_add"][row]
                rows.append(np.log1p(counts) - index.log_popularity(int(stamp)))
            out["use_tfidf"] = _tensor(rows, device)
        if self.use["use_how"]:
            rows = []
            for row, stamp, user in zip(range(len(as_of)), as_of, uid):
                how = civil_hour_of_week(int(stamp), self.offset_hours)
                counts = index.user_how_counts(int(user), int(stamp), how, self.offset_hours) + window["how_add"][row]
                rows.append(np.log1p(counts))
            out["use_how"] = _tensor(rows, device)
        if self.use["use_session"]:
            rows = []
            gap = self.session_gap_hours
            for row, stamp, user, src in zip(range(len(as_of)), as_of, uid, window["last_poi"]):
                counts = index.user_session_transition_counts(int(user), int(stamp), int(src), gap).copy()
                for edge_src, edge_dst, _edge_cat, _edge_prev2, edge_gap in window["added_edges"][row]:
                    if edge_src == int(src) and edge_gap is not None and float(edge_gap) <= gap:
                        counts[edge_dst] += 1.0
                rows.append(np.log1p(counts))
            out["use_session"] = _tensor(rows, device)
        if self.use["use_knn"]:
            rows = [
                index.knn_mask(lat, lon, self.knn_m) for lat, lon in zip(window["lat"], window["lon"])
            ]
            out["use_knn"] = _tensor(rows, device)
        if self.use["use_user_shrink"]:
            rows = []
            alpha = self.shrink_alpha
            for row, stamp, user in zip(range(len(as_of)), as_of, uid):
                counts = index.user_poi_counts(int(user), int(stamp)) + window["poi_add"][row]
                global_counts = index.popularity_counts(int(stamp))
                total = float(global_counts.sum())
                rate = global_counts / total if total > 0.0 else np.zeros_like(global_counts)
                shrunk = (counts + alpha * rate) / (1.0 + alpha)
                rows.append(np.log1p(shrunk))
            out["use_user_shrink"] = _tensor(rows, device)
        if self.use["use_ppr"]:
            rows = [
                np.log1p(index.ppr_mass(int(stamp), int(src), self.ppr_alpha, self.ppr_iters))
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_ppr"] = _tensor(rows, device)
        if self.use["use_transition_decay"]:
            rows = [
                np.log1p(
                    index.transition_decay_counts(int(stamp), int(src), self.trans_decay_hours)
                )
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_transition_decay"] = _tensor(rows, device)
        if self.use["use_cat_walk"]:
            rows = [
                np.log1p(index.cat_walk_counts(int(stamp), int(src), 2))
                for stamp, src in zip(as_of, window["last_poi"])
            ]
            out["use_cat_walk"] = _tensor(rows, device)
        if self.use["use_user_multihop"]:
            hops = self.user_multihop_hops
            rows = []
            for row, stamp, user, src in zip(range(len(as_of)), as_of, uid, window["last_poi"]):
                if not window["added_edges"][row]:
                    counts = index.user_multihop_counts(int(user), int(stamp), int(src), hops)
                else:
                    # Walk on this user's trail graph plus current-window edges.
                    adj = [list(zip(dest.tolist(), weight.tolist())) for dest, weight in index._user_adjacency(int(user), int(stamp))]
                    for edge_src, edge_dst, _edge_cat, _edge_prev2, _gap in window["added_edges"][row]:
                        if int(edge_src) >= 0:
                            adj[int(edge_src)].append((int(edge_dst), 1.0))
                    mass = np.zeros(index.n_poi, np.float32)
                    if int(src) >= 0:
                        mass[int(src)] = 1.0
                    for _step in range(int(hops)):
                        nxt = np.zeros(index.n_poi, np.float32)
                        for node in np.flatnonzero(mass):
                            for dst, weight in adj[int(node)]:
                                nxt[int(dst)] += mass[int(node)] * float(weight)
                        mass = nxt
                    counts = mass
                rows.append(np.log1p(counts))
            out["use_user_multihop"] = _tensor(rows, device)
        return out

    def forward(self, batch, index):
        total = None
        for flag, value in self.parts(batch, index).items():
            term = getattr(self, scale_name(flag)) * value
            total = term if total is None else total + term
        return total
