"""A tiny city with the same row schema as Massive-STEPS tabular.

Used by tests and `scripts/prepare.py --synthetic`. Venue ids, users, and one OOV target are fixed
so the contract tests can name them.
"""

from datetime import datetime, timedelta

import numpy as np


def make_synthetic_splits(seed=0):
    rng = np.random.default_rng(seed)
    categories = ["food", "shop", "park", "art"]
    start = datetime(2012, 4, 1, 8, 0, 0)
    rows = {"train": [], "validation": [], "test": []}
    cursor = {"n": 0}

    def add(split, trail, user, venue, category, hour_offset, lat, lon):
        rows[split].append(
            {
                "trail_id": str(trail),
                "user_id": int(user),
                "venue_id": int(venue),
                "category_id": "" if category is None else str(category),
                "time": start + timedelta(hours=float(hour_offset)),
                "lat": None if lat is None else float(lat),
                "lon": None if lon is None else float(lon),
                "source_index": cursor["n"],
            }
        )
        cursor["n"] += 1

    hour = 0.0
    for trail_index in range(12):
        user = (trail_index % 6) + 1
        for step in range(4):
            venue = 1 + (trail_index + step) % 12
            jitter = float(rng.integers(0, 3))
            add(
                "train",
                f"tr{trail_index}",
                user,
                venue,
                categories[(trail_index + step) % 4],
                hour,
                31.20 + 0.01 * ((trail_index + step) % 5),
                121.40 + 0.01 * ((trail_index + 2 * step) % 5) + 0.001 * jitter,
            )
            hour += 3
        hour += 4

    duplicate = dict(rows["train"][0])
    duplicate["source_index"] = cursor["n"]
    cursor["n"] += 1
    rows["train"].append(duplicate)

    for step, venue in enumerate((3, 3, 4, 5)):
        add("train", "repeat", 2, venue, "food", hour, 31.22, 121.45)
        hour += 2

    base = hour
    for step, (venue, offset) in enumerate(((1, 0), (2, 2), (6, 2), (7, 6))):
        add("train", "tied", 3, venue, "shop", base + offset, 31.23, 121.47)
    hour = base + 10

    add("train", "missing", 4, 1, "park", hour, None, None)
    add("train", "missing", 4, 2, "park", hour + 2, 31.20, 121.40)
    add("train", "missing", 4, 8, "", hour + 4, 31.21, 121.41)
    hour += 8

    for split, trail, user in (
        ("validation", "v0", 1),
        ("validation", "v1", 5),
        ("test", "te0", 2),
        ("test", "te1", 9),
    ):
        for step in range(4):
            add(split, trail, user, 1 + step, categories[step], hour, 31.22 + 0.01 * step, 121.50)
            hour += 2
        hour += 3

    add("test", "oov", 1, 1, "food", hour, 31.20, 121.40)
    add("test", "oov", 1, 2, "food", hour + 1, 31.21, 121.41)
    add("test", "oov", 1, 99999, "food", hour + 2, 31.22, 121.42)
    hour += 6
    add("test", "oovhist", 2, 1, "art", hour, 31.20, 121.40)
    add("test", "oovhist", 2, 99998, "art", hour + 1, 31.21, 121.41)
    add("test", "oovhist", 2, 4, "art", hour + 3, 31.22, 121.43)
    return rows
