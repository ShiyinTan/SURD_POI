"""Build Depart / preference training events from prepared examples."""

from __future__ import annotations

import numpy as np

from src.city_branch.departure import DepartEvent, tokyo_hour_bin
from src.city_branch.user_preference import PrefEvent


def _last_step(ex: dict) -> tuple[int, int, np.ndarray | None]:
    poi = np.asarray(ex["poi"])
    cat = np.asarray(ex["category"])
    loc = np.asarray(ex["loc"])
    if len(poi) == 0:
        return -1, 0, None
    raw = int(poi[-1])
    last_poi = raw - 2 if raw >= 2 else -1
    last_cat = int(cat[-1])
    xyz = None
    if loc.shape[1] >= 7 and float(loc[-1, 6]) > 0.5:
        xyz = loc[-1, :3].astype(np.float32)
    return last_poi, last_cat, xyz


def build_depart_events(
    train_examples: list[dict],
    *,
    utc_offset_hours: float = 9.0,
) -> list[DepartEvent]:
    """Merge prefix targets (w=0.5 mid / 1.0 last) + trail-first (w=0.35)."""
    by_trail: dict[str, list[dict]] = {}
    for ex in train_examples:
        by_trail.setdefault(str(ex["trail_id"]), []).append(ex)
    events: list[DepartEvent] = []
    for trail, rows in by_trail.items():
        rows = sorted(rows, key=lambda e: int(e.get("target_index", 0)))
        # trail-first: first history POI as destination, no previous
        first = rows[0]
        poi = np.asarray(first["poi"])
        if len(poi) and int(poi[0]) >= 2:
            events.append(
                DepartEvent(
                    uid=int(first["uid"]),
                    y=int(poi[0]) - 2,
                    weight=0.35,
                    last_poi=-1,
                    last_cat=0,
                    hour_bin=tokyo_hour_bin(int(first["as_of"]), utc_offset_hours),
                    last_xyz=None,
                    has_prev=False,
                )
            )
        for i, ex in enumerate(rows):
            last_poi, last_cat, xyz = _last_step(ex)
            is_last = i == len(rows) - 1
            events.append(
                DepartEvent(
                    uid=int(ex["uid"]),
                    y=int(ex["y"]),
                    weight=1.0 if is_last else 0.5,
                    last_poi=last_poi,
                    last_cat=last_cat,
                    hour_bin=tokyo_hour_bin(int(ex["as_of"]), utc_offset_hours),
                    last_xyz=xyz,
                    has_prev=last_poi >= 0,
                )
            )
    events.sort(key=lambda e: (e.uid, e.hour_bin, e.y))
    return events


def build_pref_events(train_examples: list[dict]) -> list[PrefEvent]:
    """Arrivals + one trail-first check-in per trail."""
    by_trail: dict[str, list[dict]] = {}
    for ex in train_examples:
        by_trail.setdefault(str(ex["trail_id"]), []).append(ex)
    events: list[PrefEvent] = []
    for rows in by_trail.values():
        rows = sorted(rows, key=lambda e: int(e.get("target_index", 0)))
        first = rows[0]
        poi = np.asarray(first["poi"])
        if len(poi) and int(poi[0]) >= 2:
            events.append(PrefEvent(uid=int(first["uid"]), y=int(poi[0]) - 2))
        for ex in rows:
            events.append(PrefEvent(uid=int(ex["uid"]), y=int(ex["y"])))
    return events


def estimate_poi_coords(train_examples: list[dict], n_poi: int) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.zeros((n_poi, 3), dtype=np.float32)
    valid = np.zeros((n_poi,), dtype=np.bool_)
    for ex in train_examples:
        poi = np.asarray(ex["poi"])
        loc = np.asarray(ex["loc"])
        for i, raw in enumerate(poi):
            if int(raw) < 2:
                continue
            if loc.shape[1] >= 7 and float(loc[i, 6]) > 0.5:
                j = int(raw) - 2
                xyz[j] = loc[i, :3].astype(np.float32)
                valid[j] = True
    return xyz, valid
