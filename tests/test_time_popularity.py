"""use_time_popularity: no future leakage; cumulative monotone; scale-stable share."""

import sys
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.massive_steps import fit_city_vocab
from src.data.signals import SPLIT_TRAIN, build_signal_index


def row(user, venue, hour):
    return {
        "trail_id": "t",
        "user_id": int(user),
        "venue_id": int(venue),
        "category_id": "food",
        "time": datetime(2012, 4, 1, 8, 0, 0) + timedelta(hours=hour),
        "lat": 31.2,
        "lon": 121.4,
        "source_index": int(hour),
    }


class TestTimePopularity(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / "configs" / "city.yaml")
        self.rows = [
            row(1, 10, 0),
            row(1, 10, 1),
            row(2, 11, 2),
            row(2, 12, 3),
            row(1, 11, 4),
        ]
        self.vocab = fit_city_vocab(self.rows, self.cfg)
        self.index = build_signal_index(
            [self.rows],
            self.vocab,
            self.cfg["utc_offset_hours"],
            kind="train",
            split_ids=[SPLIT_TRAIN],
        )

    def test_no_future_leakage(self):
        t0 = int(self.index.time[1])  # after first two events (both venue 10)
        early = self.index.time_popularity_counts(t0)
        late_only = self.index.poi[self.index.time > t0]
        for venue in np.unique(late_only):
            # Counts at t0 must not include later arrivals of that venue beyond what's before t0.
            before = int(np.sum((self.index.poi == venue) & (self.index.time <= t0)))
            self.assertEqual(int(early[venue]), before)
        feat = self.index.log_time_popularity(t0, alpha=1.0)
        self.assertEqual(feat.shape[0], self.index.n_poi)
        later_pois = set(int(p) for p in self.index.poi[self.index.time > t0].tolist())
        earlier_pois = set(int(p) for p in self.index.poi[self.index.time <= t0].tolist())
        for p in later_pois - earlier_pois:
            self.assertEqual(float(early[p]), 0.0)

    def test_cumulative_monotone(self):
        counts_seq = []
        for stamp in self.index.time:
            counts_seq.append(self.index.time_popularity_counts(int(stamp)))
        for earlier, later in zip(counts_seq, counts_seq[1:]):
            self.assertTrue(np.all(later + 1e-9 >= earlier))

    def test_share_scale_stable_vs_raw_log1p(self):
        early_t = int(self.index.time[0])
        late_t = int(self.index.time[-1])
        share_e = self.index.log_time_popularity(early_t, alpha=1.0)
        share_l = self.index.log_time_popularity(late_t, alpha=1.0)
        raw_e = self.index.log_popularity(early_t)
        raw_l = self.index.log_popularity(late_t)
        # Raw log1p mass grows with time; share features stay O(1) (near 0 for uniform).
        self.assertGreater(float(raw_l.sum()), float(raw_e.sum()))
        self.assertLess(abs(float(share_l.mean())), 2.0)
        self.assertLess(abs(float(share_e.mean())), 2.0)

    def test_candidate_signals_registers_time_popularity_scale(self):
        from src.model.signals import CandidateSignals

        cfg = dict(self.cfg)
        cfg["use_time_popularity"] = True
        cfg["use_popularity"] = False
        # Keep CandidateSignals constructible with at least one flag.
        mod = CandidateSignals(cfg)
        names = {n for n, _ in mod.named_parameters()}
        self.assertIn("scale_time_popularity", names)
        self.assertNotIn("scale_popularity", names)


if __name__ == "__main__":
    unittest.main()
