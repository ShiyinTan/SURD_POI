"""Personal timed-destination index: as_of causality and hour window."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.data.timed_dest import (
    TimedDestIndex,
    build_timed_dest_records,
    load_timed_dest,
    save_timed_dest,
)


class TimedDestTests(unittest.TestCase):
    def test_future_arrival_not_visible(self):
        examples = [
            {"uid": 1, "y": 3, "as_of": 100, "target_time": 200},
            {"uid": 1, "y": 5, "as_of": 150, "target_time": 300},
        ]
        payload = build_timed_dest_records(examples, offset_hours=7.0)
        index = TimedDestIndex(
            uid=payload["uid"],
            t_arrive=payload["t_arrive"],
            t_depart=payload["t_depart"],
            dest=payload["dest"],
            depart_hour=payload["depart_hour"],
            offset_hours=payload["offset_hours"],
        )
        # Query before first arrival → empty.
        a = index.log1p_counts(1, as_of=150, query_hour=0, n_poi=10, window=2)
        self.assertEqual(float(a.sum()), 0.0)
        # After first arrival only dest 3.
        b = index.log1p_counts(1, as_of=200, query_hour=int(payload["depart_hour"][0]), n_poi=10, window=2)
        self.assertGreater(float(b[3]), 0.0)
        self.assertEqual(float(b[5]), 0.0)

    def test_hour_window_and_roundtrip(self):
        examples = [{"uid": 2, "y": 1, "as_of": 1000, "target_time": 1100}]
        payload = build_timed_dest_records(examples, offset_hours=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timed_dest.npz"
            save_timed_dest(path, payload)
            index = load_timed_dest(path)
        hour = int(payload["depart_hour"][0])
        near = index.log1p_counts(2, 1100, hour, n_poi=4, window=2)
        far = index.log1p_counts(2, 1100, (hour + 12) % 24, n_poi=4, window=2)
        self.assertGreater(float(near[1]), 0.0)
        self.assertEqual(float(far[1]), 0.0)


if __name__ == "__main__":
    unittest.main()
