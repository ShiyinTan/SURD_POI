"""Soft top-k / soft-radius switches (default-off; t417u)."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.model.structural import hard_negative_loss


class _FakeIndex:
    def __init__(self, n_poi=8):
        self.n_poi = n_poi
        self.poi_coord_ok = np.ones(n_poi, dtype=bool)
        # Place POIs along a line for distance tests.
        self.poi_lat_rad = np.radians(np.linspace(39.0, 40.0, n_poi))
        self.poi_lon_rad = np.radians(np.full(n_poi, 116.0))

    def _haversine_km(self, lat_deg, lon_deg):
        # Approximate km from latitude delta only (enough for unit tests).
        return np.abs(np.degrees(self.poi_lat_rad) - float(lat_deg)) * 111.0

    def distance_kernel(self, lat, lon, bw, mode="exp", tau=None, temp=None):
        from src.data.signals import SignalIndex

        return SignalIndex.distance_kernel(self, lat, lon, bw, mode=mode, tau=tau, temp=temp)

    def knn_mask(self, lat, lon, m):
        from src.data.signals import SignalIndex

        return SignalIndex.knn_mask(self, lat, lon, m)

    def knn_soft(self, lat, lon, temp=1.0, mode="softmax", tau=5.0):
        from src.data.signals import SignalIndex

        return SignalIndex.knn_soft(self, lat, lon, temp=temp, mode=mode, tau=tau)


class SoftTopKTests(unittest.TestCase):
    def test_hard_knn_has_exactly_m_ones(self) -> None:
        idx = _FakeIndex(10)
        feat = idx.knn_mask(39.0, 116.0, 3)
        self.assertEqual(int(feat.sum()), 3)
        self.assertTrue(np.all((feat == 0) | (feat == 1)))

    def test_soft_knn_softmax_sums_to_one(self) -> None:
        idx = _FakeIndex(10)
        feat = idx.knn_soft(39.0, 116.0, temp=1.0, mode="softmax")
        self.assertAlmostEqual(float(feat.sum()), 1.0, places=5)
        self.assertTrue(np.all(feat >= 0))

    def test_soft_knn_sigmoid_in_unit_interval(self) -> None:
        idx = _FakeIndex(10)
        feat = idx.knn_soft(39.0, 116.0, temp=1.0, mode="sigmoid", tau=50.0)
        self.assertTrue(np.all(feat >= 0) and np.all(feat <= 1))
        self.assertGreater(float(feat.sum()), 0.0)

    def test_distance_gaussian_and_sigmoid(self) -> None:
        idx = _FakeIndex(6)
        exp = idx.distance_kernel(39.0, 116.0, 5.0, mode="exp")
        gauss = idx.distance_kernel(39.0, 116.0, 5.0, mode="gaussian")
        sig = idx.distance_kernel(39.0, 116.0, 5.0, mode="sigmoid", tau=5.0, temp=1.0)
        self.assertEqual(exp.shape, gauss.shape)
        self.assertTrue(np.all(gauss >= 0) and np.all(gauss <= 1))
        self.assertTrue(np.all(sig >= 0) and np.all(sig <= 1))

    def test_soft_ids_keeps_all_positives(self) -> None:
        from src.data.signals import SignalIndex

        counts = np.array([0, 3, 1, 0, 2], dtype=np.float64)
        hard_ids, _ = SignalIndex._topk_ids(None, counts, k=2, soft=False)
        soft_ids, soft_w = SignalIndex._topk_ids(None, counts, k=2, soft=True, soft_temp=1.0)
        self.assertEqual(len(hard_ids), 2)
        self.assertEqual(len(soft_ids), 3)
        self.assertAlmostEqual(float(soft_w.sum()), 1.0, places=5)

    def test_soft_hard_neg_finite(self) -> None:
        logits = torch.randn(4, 12)
        labels = torch.tensor([0, 1, 2, 3])
        hard = hard_negative_loss(logits, labels, k=3, weight=0.1, soft=False)
        soft = hard_negative_loss(logits, labels, k=3, weight=0.1, soft=True, soft_temp=1.0)
        self.assertTrue(torch.isfinite(hard))
        self.assertTrue(torch.isfinite(soft))

    def test_autogen_soft_topk_recipes(self) -> None:
        from scripts.beijing_climb_autogen import SOFT_TOPK_RECIPES

        self.assertGreaterEqual(len(SOFT_TOPK_RECIPES), 8)
        tags = {t for t, _ in SOFT_TOPK_RECIPES}
        self.assertTrue(any("softknn" in t for t in tags))
        self.assertTrue(any("softdist" in t for t in tags))


if __name__ == "__main__":
    unittest.main()
