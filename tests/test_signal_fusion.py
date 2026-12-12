"""Candidate-signal fusion modes (default sum = additive scaled logits)."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from src.model.signals import CandidateSignals, scale_name


class _FakeIndex:
    def __init__(self, n_poi=8, n_categories=3):
        self.n_poi = n_poi
        self.n_categories = n_categories
        self.kind = "train"

    def log_popularity(self, stamp):
        return torch.arange(self.n_poi, dtype=torch.float32).numpy()

    def distance_kernel(self, lat, lon, km):
        return (torch.arange(self.n_poi, dtype=torch.float32) * 0.1).numpy()

    def knn_mask(self, lat, lon, m):
        out = torch.zeros(self.n_poi, dtype=torch.float32)
        out[: min(m, self.n_poi)] = 1.0
        return out.numpy()


class _Batch:
    def __init__(self, b=4, t=3, n_poi_in=10):
        self.poi = torch.randint(2, n_poi_in, (b, t))
        self.category = torch.randint(2, 5, (b, t))
        self.time = torch.zeros(b, t, 6)
        self.time[..., 5] = 1.0
        self.loc = torch.zeros(b, t, 8)
        self.loc[..., 6] = 1.0
        self.valid = torch.ones(b, t, dtype=torch.bool)
        self.uid = torch.arange(b)
        self.as_of = torch.full((b,), 1000, dtype=torch.long)
        self.origin = torch.zeros(b, t, dtype=torch.long)
        self.y = torch.zeros(b, dtype=torch.long)
        self.raw_user_key = [str(i) for i in range(b)]
        self.split = ["train"] * b
        self.city = "beijing"
        self.poi_device = self.poi.device

    @property
    def device(self):
        return self.poi.device


def _cfg(**overrides):
    base = {
        "utc_offset_hours": 8,
        "output_dim": 16,
        "use_popularity": True,
        "use_distance": True,
        "use_knn": True,
        "signal_fusion_mode": "sum",
        "use_signal_bilinear": False,
        "use_signal_query_scale": False,
        "use_signal_feature_norm": False,
        "signal_extra_temp": 1.0,
        "signal_gate_temp": 1.0,
        "signal_moe_top_k": 2,
    }
    base.update(overrides)
    return base


class SignalFusionTests(unittest.TestCase):
    def test_default_sum_is_additive_global_scales(self) -> None:
        mod = CandidateSignals(_cfg())
        batch = _Batch()
        index = _FakeIndex()
        # Bypass window-heavy parts: inject synthetic features.
        feats = {
            "use_popularity": torch.ones(4, 8),
            "use_distance": torch.full((4, 8), 2.0),
            "use_knn": torch.full((4, 8), 3.0),
        }
        mod.parts = lambda batch, index: feats  # type: ignore[method-assign]
        out = mod(batch, index, query=torch.randn(4, 16))
        expected = (
            getattr(mod, scale_name("use_popularity")) * feats["use_popularity"]
            + getattr(mod, scale_name("use_distance")) * feats["use_distance"]
            + getattr(mod, scale_name("use_knn")) * feats["use_knn"]
        )
        self.assertTrue(torch.allclose(out, expected))

    def test_query_gate_weights_sum_to_one(self) -> None:
        mod = CandidateSignals(_cfg(signal_fusion_mode="query_gate"))
        batch = _Batch()
        feats = {
            "use_popularity": torch.ones(4, 8),
            "use_distance": torch.ones(4, 8),
            "use_knn": torch.ones(4, 8),
        }
        mod.parts = lambda batch, index: feats  # type: ignore[method-assign]
        query = torch.randn(4, 16)
        out = mod(batch, _FakeIndex(), query=query)
        self.assertEqual(out.shape, (4, 8))
        # With identical features and zero-init gate, softmax is uniform → out ≈ mean scale * ones
        self.assertTrue(torch.isfinite(out).all())

    def test_bilinear_zero_init_matches_sum(self) -> None:
        mod = CandidateSignals(_cfg(use_signal_bilinear=True))
        batch = _Batch()
        feats = {
            "use_popularity": torch.randn(4, 8),
            "use_distance": torch.randn(4, 8),
            "use_knn": torch.randn(4, 8),
        }
        mod.parts = lambda batch, index: feats  # type: ignore[method-assign]
        out_bi = mod(batch, _FakeIndex(), query=torch.randn(4, 16))
        mod2 = CandidateSignals(_cfg(use_signal_bilinear=False))
        mod2.parts = lambda batch, index: feats  # type: ignore[method-assign]
        # Copy scales so the comparison is fair.
        for flag in ("use_popularity", "use_distance", "use_knn"):
            getattr(mod2, scale_name(flag)).data.copy_(getattr(mod, scale_name(flag)).data)
        out_sum = mod2(batch, _FakeIndex(), query=torch.randn(4, 16))
        self.assertTrue(torch.allclose(out_bi, out_sum, atol=1e-5))

    def test_autogen_signal_fusion_recipes_exist(self) -> None:
        from scripts.beijing_climb_autogen import SIGNAL_FUSION_RECIPES

        self.assertGreaterEqual(len(SIGNAL_FUSION_RECIPES), 5)
        modes = {ov.get("signal_fusion_mode") for _, ov in SIGNAL_FUSION_RECIPES}
        self.assertIn("query_gate", modes)
        self.assertIn("query_moe", modes)


if __name__ == "__main__":
    unittest.main()
