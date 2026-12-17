"""Prefix features for one history window.

Time columns (float32, 6): hour sin/cos, weekday sin/cos, log(1+gap hours), gap_valid.
Location columns (float32, 8): unit-sphere xyz, log(1+km), azimuth sin/cos, coord_valid, step_valid.

Naive datetimes are civil time. Hour is continuous (hour + minute/60 + second/3600). Weekday uses
datetime.weekday(), so Monday is 0. Unix seconds use utc_offset_hours so snapshot cutoffs and as_of
share one timeline. The first step of a window has gap_valid = 0 and step_valid = 0, including when
max_history dropped earlier check-ins. Latitude outside [-90, 90] or longitude outside [-180, 180]
is missing. Left-padding (right-aligned histories; last POI at the right end) lives
in collate_prefixes, not in the example.
"""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import torch

FEATURE_VERSION = "v1"
TIME_DIM = 6
LOC_DIM = 8
EARTH_RADIUS_KM = 6371.0

TIME_FIELDS = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "log_gap_hours",
    "gap_valid",
)
LOC_FIELDS = (
    "x",
    "y",
    "z",
    "log_dist_km",
    "az_sin",
    "az_cos",
    "coord_valid",
    "step_valid",
)


def parse_timestamp(value):
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    text = str(value).strip().replace("T", " ")
    return datetime.strptime(text[:19], "%Y-%m-%d %H:%M:%S")


def to_unix(dt, offset_hours):
    aware = dt.replace(tzinfo=timezone(timedelta(hours=float(offset_hours))))
    return int(aware.timestamp())


def haversine_km(phi1, lam1, phi2, lam2):
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def azimuth_sin_cos(phi1, lam1, phi2, lam2):
    dlam = lam2 - lam1
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    hyp = math.hypot(x, y)
    if hyp == 0.0:
        return 0.0, 0.0
    return y / hyp, x / hyp


def _finite_pair(lat, lon):
    """A usable coordinate. Out-of-range values are missing, same as null."""
    if lat is None or lon is None:
        return None
    lat = float(lat)
    lon = float(lon)
    if not math.isfinite(lat) or not math.isfinite(lon):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    return lat, lon


def prefix_arrays(events):
    """events is the already-truncated history, oldest first. Does not see the target."""
    n = len(events)
    if n < 1:
        raise ValueError("a prefix needs at least one check-in")
    poi_ids = []
    cat_ids = []
    time = np.zeros((n, TIME_DIM), np.float32)
    loc = np.zeros((n, LOC_DIM), np.float32)
    prev_time = None
    prev_ll = None
    for i, event in enumerate(events):
        poi_ids.append(event["venue_id"])
        cat = event["category_id"]
        cat_ids.append("" if cat is None else str(cat))
        stamp = event["time"]
        hour = stamp.hour + stamp.minute / 60.0 + stamp.second / 3600.0
        dow = stamp.weekday()
        time[i, 0] = math.sin(2 * math.pi * hour / 24.0)
        time[i, 1] = math.cos(2 * math.pi * hour / 24.0)
        time[i, 2] = math.sin(2 * math.pi * dow / 7.0)
        time[i, 3] = math.cos(2 * math.pi * dow / 7.0)
        if i == 0:
            time[i, 4] = 0.0
            time[i, 5] = 0.0
        else:
            gap_h = max(0.0, (stamp - prev_time).total_seconds() / 3600.0)
            time[i, 4] = math.log1p(gap_h)
            time[i, 5] = 1.0
        prev_time = stamp

        pair = _finite_pair(event["lat"], event["lon"])
        if pair is not None:
            phi = math.radians(pair[0])
            lam = math.radians(pair[1])
            loc[i, 0] = math.cos(phi) * math.cos(lam)
            loc[i, 1] = math.cos(phi) * math.sin(lam)
            loc[i, 2] = math.sin(phi)
            loc[i, 6] = 1.0
            if i > 0 and prev_ll is not None:
                dist = haversine_km(prev_ll[0], prev_ll[1], phi, lam)
                loc[i, 3] = math.log1p(dist)
                loc[i, 7] = 1.0
                if dist > 0.0:
                    loc[i, 4], loc[i, 5] = azimuth_sin_cos(prev_ll[0], prev_ll[1], phi, lam)
            prev_ll = (phi, lam)
        else:
            prev_ll = None
    return poi_ids, cat_ids, time, loc


# Where a history check-in was read from. Candidate signals use this so a visit that is
# already in the signal table is not added again from the window.
ORIGIN_TRAIN = 0
ORIGIN_VALIDATION = 1
ORIGIN_CURRENT = 2
ORIGIN_FOR_SPLIT = {"train": ORIGIN_TRAIN, "validation": ORIGIN_VALIDATION, "test": ORIGIN_CURRENT}


def make_example(
    history,
    vocab,
    uid_raw,
    y,
    event_key,
    as_of,
    target_time,
    offset_hours,
    split,
    trail_id,
    target_index,
    origins=None,
):
    raw_poi, raw_category, time, loc = prefix_arrays(history)
    poi = np.array([vocab.poi_input_id(v) for v in raw_poi], dtype=np.int64)
    category = np.array([vocab.category_input_id(c) for c in raw_category], dtype=np.int64)
    if origins is None:
        origins = np.full(len(history), ORIGIN_FOR_SPLIT.get(split, ORIGIN_CURRENT), dtype=np.int64)
    else:
        origins = np.asarray(origins, dtype=np.int64)
        if len(origins) != len(history):
            raise ValueError("hist_origin length must match the history")
    return {
        "poi": poi,
        "category": category,
        "time": time,
        "loc": loc,
        "raw_poi": raw_poi,
        "raw_category": raw_category,
        "uid": int(vocab.uid(uid_raw)),
        "raw_user_key": uid_raw,
        "as_of": int(to_unix(as_of, offset_hours)),
        "target_time": int(to_unix(target_time, offset_hours)),
        "y": int(y),
        "event_key": event_key,
        "split": split,
        "trail_id": str(trail_id),
        "user_id": uid_raw,
        "target_index": int(target_index),
        "hist_origin": origins,
    }


class Batch:
    def __init__(
        self,
        poi,
        category,
        time,
        loc,
        valid,
        uid,
        raw_user_key,
        as_of,
        y,
        city,
        split=None,
        origin=None,
        trail_id=None,
    ):
        self.poi = poi
        self.category = category
        self.time = time
        self.loc = loc
        self.valid = valid
        self.uid = uid
        self.raw_user_key = list(raw_user_key)
        self.as_of = as_of
        self.y = y
        self.city = city
        rows = int(poi.shape[0])
        self.split = ["train"] * rows if split is None else [str(part) for part in split]
        if origin is None:
            origin = torch.zeros(poi.shape[0], poi.shape[1], dtype=torch.long)
        self.origin = origin
        self.trail_id = [""] * rows if trail_id is None else [str(t) for t in trail_id]

    def to(self, device):
        self.poi = self.poi.to(device)
        self.category = self.category.to(device)
        self.time = self.time.to(device)
        self.loc = self.loc.to(device)
        self.valid = self.valid.to(device)
        self.uid = self.uid.to(device)
        self.as_of = self.as_of.to(device)
        self.origin = self.origin.to(device)
        if self.y is not None:
            self.y = self.y.to(device)
        return self


def collate_prefixes(examples, city):
    if not examples:
        raise ValueError("empty batch")
    width = max(len(ex["poi"]) for ex in examples)
    batch_size = len(examples)
    poi = torch.zeros(batch_size, width, dtype=torch.long)
    category = torch.zeros(batch_size, width, dtype=torch.long)
    time = torch.zeros(batch_size, width, TIME_DIM, dtype=torch.float32)
    loc = torch.zeros(batch_size, width, LOC_DIM, dtype=torch.float32)
    valid = torch.zeros(batch_size, width, dtype=torch.bool)
    origin = torch.zeros(batch_size, width, dtype=torch.long)
    uid = torch.zeros(batch_size, dtype=torch.long)
    as_of = torch.zeros(batch_size, dtype=torch.long)
    y = torch.zeros(batch_size, dtype=torch.long)
    keys = []
    splits = []
    trail_ids = []
    for i, ex in enumerate(examples):
        n = len(ex["poi"])
        if n < 1:
            raise ValueError("example has no check-ins")
        # Right-align: pad on the left so the last history POI sits at index -1.
        poi[i, -n:] = torch.from_numpy(np.asarray(ex["poi"], dtype=np.int64))
        category[i, -n:] = torch.from_numpy(np.asarray(ex["category"], dtype=np.int64))
        time[i, -n:] = torch.from_numpy(np.asarray(ex["time"], dtype=np.float32))
        loc[i, -n:] = torch.from_numpy(np.asarray(ex["loc"], dtype=np.float32))
        valid[i, -n:] = True
        if "hist_origin" in ex:
            src = np.asarray(ex["hist_origin"], dtype=np.int64).reshape(-1)
            if src.shape[0] != n:
                raise ValueError("hist_origin length must match the history")
            origin[i, -n:] = torch.from_numpy(src)
        else:
            origin[i, -n:] = ORIGIN_FOR_SPLIT.get(ex.get("split", "train"), ORIGIN_CURRENT)
        uid[i] = int(ex["uid"])
        as_of[i] = int(ex["as_of"])
        y[i] = int(ex["y"])
        keys.append(ex["raw_user_key"])
        splits.append(str(ex.get("split", "train")))
        trail_ids.append(str(ex.get("trail_id", "")))
    return Batch(poi, category, time, loc, valid, uid, keys, as_of, y, city, splits, origin, trail_ids)


def iter_batches(examples, batch_size, city):
    ordered = sorted(examples, key=lambda ex: (ex["target_time"], ex["event_key"]))
    for start in range(0, len(ordered), batch_size):
        yield collate_prefixes(ordered[start : start + batch_size], city)
