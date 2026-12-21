"""Unified fusion_weights: validate / interpolate / combine / presets."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from src.city_branch.fusion_weights import (
    PRESET_BEIJING,
    PRESET_SHARED,
    PRESET_TOKYO,
    combine,
    interpolate,
    read_grid,
    read_weights,
    validate,
)
from src.city_branch.fusion import resolve_fusion_weights
from src.config import load_config


class FusionWeightsTests(unittest.TestCase):
    def test_defaults_off(self):
        cfg = load_config("configs/city.yaml")
        self.assertFalse(bool(cfg.get("use_city_fusion", False)))
        self.assertIsNone(resolve_fusion_weights(cfg))

    def test_shared_yaml(self):
        w = read_weights("configs/fusion/shared.yaml")
        self.assertEqual(w, PRESET_SHARED)

    def test_tokyo_beijing_presets(self):
        self.assertEqual(read_weights("configs/fusion/tokyo.yaml"), PRESET_TOKYO)
        self.assertEqual(read_weights("configs/fusion/beijing.yaml"), PRESET_BEIJING)

    def test_interpolate_endpoints(self):
        self.assertEqual(interpolate(1.0), PRESET_TOKYO)
        self.assertEqual(interpolate(0.0), PRESET_BEIJING)
        mid = interpolate(0.5)
        self.assertAlmostEqual(mid["ppt"], 0.75)
        self.assertAlmostEqual(mid["depart"], 0.5)
        self.assertAlmostEqual(mid["tree"], 0.5)

    def test_combine_tokyo_formula(self):
        z = np.array([[2.0, 4.0]], dtype=np.float32)
        d = np.array([[1.0, 3.0]], dtype=np.float32)
        parts = {"ppt": z, "depart": d}
        # Tokyo legacy: 0.5 z + 1 D
        out = combine(parts, PRESET_TOKYO)
        expect = 0.5 * z + d
        self.assertTrue(np.allclose(out, expect))

    def test_combine_beijing_formula(self):
        z = np.array([[1.0, 2.0]], dtype=np.float32)
        f = np.array([[3.0, 0.0]], dtype=np.float32)
        m = np.array([[0.5, 1.5]], dtype=np.float32)
        out = combine({"ppt": z, "tree": f, "pref": m}, PRESET_BEIJING)
        self.assertTrue(np.allclose(out, z + f + m))

    def test_combine_shared(self):
        z = np.ones((1, 2), dtype=np.float32)
        d = np.full((1, 2), 2.0, dtype=np.float32)
        f = np.full((1, 2), 3.0, dtype=np.float32)
        m = np.full((1, 2), 4.0, dtype=np.float32)
        out = combine({"ppt": z, "depart": d, "tree": f, "pref": m}, PRESET_SHARED)
        # 1*1 + 2*2 + 1*3 + 1*4 = 12
        self.assertTrue(np.allclose(out, np.full((1, 2), 12.0)))

    def test_reject_negative(self):
        with self.assertRaises(ValueError):
            validate({"ppt": 1, "depart": -1, "tree": 0, "pref": 0})

    def test_legacy_flags_map(self):
        w = resolve_fusion_weights({"use_tokyo_depart": True, "tokyo_depart_ppt_scale": 0.5})
        self.assertEqual(w, PRESET_TOKYO)
        w2 = resolve_fusion_weights({"use_beijing_tree": True, "use_beijing_user_pref": True})
        self.assertEqual(w2, PRESET_BEIJING)

    def test_unified_setting_resolves_shared(self):
        cfg = load_config("configs/tokyo/tokyo-unified-shared.yaml")
        self.assertTrue(cfg["use_city_fusion"])
        w = resolve_fusion_weights(cfg)
        self.assertEqual(w, PRESET_SHARED)

    def test_mix_yaml(self):
        w = read_weights("configs/fusion/interpolate.yaml")
        self.assertEqual(w, interpolate(0.5))

    def test_weight_grid_axes(self):
        grid = read_grid("configs/fusion/weight_grid.yaml")
        self.assertEqual(len(grid), 27)
        self.assertTrue(all(w["ppt"] == 1.0 for w in grid))

    def test_mix_grid(self):
        grid = read_grid("configs/fusion/mix_grid.yaml")
        self.assertEqual(len(grid), 5)
        self.assertEqual(grid[0], PRESET_BEIJING)
        self.assertEqual(grid[-1], PRESET_TOKYO)

    def test_preset_grid_dedupes_shared(self):
        grid = read_grid("configs/fusion/preset_grid.yaml")
        # 5 presets + 27 axes; shared / selected_tokyo / selected_beijing overlap → 29
        self.assertEqual(len(grid), 29)
        self.assertEqual(grid[0], PRESET_SHARED)

    def test_beijing_sota_weights(self):
        sota = read_weights("configs/fusion/sota_beijing.yaml")
        self.assertEqual(sota, {"ppt": 1.0, "depart": 2.0, "tree": 1.0, "pref": 1.0})
        k12051 = read_weights("configs/fusion/sota_beijing_12051.yaml")
        self.assertEqual(k12051, {"ppt": 1.0, "depart": 2.0, "tree": 0.5, "pref": 1.0})
        k11051 = read_weights("configs/fusion/sota_beijing_11051.yaml")
        self.assertEqual(k11051, {"ppt": 1.0, "depart": 1.0, "tree": 0.5, "pref": 1.0})
        cfg = load_config("configs/beijing/beijing-sota.yaml")
        self.assertTrue(cfg["use_city_fusion"])
        self.assertEqual(resolve_fusion_weights(cfg), sota)
        self.assertFalse(bool(load_config("configs/city.yaml").get("use_city_fusion", False)))

    def test_beijing_a1_grid(self):
        grid = read_grid("configs/fusion/beijing_a1_grid.yaml")
        # 3 presets + 5×4×3 axes; overlapping presets dedupe → 60
        self.assertEqual(len(grid), 60)
        a1 = {"ppt": 1.0, "depart": 1.0, "tree": 0.5, "pref": 1.0}
        self.assertEqual(grid[0], a1)

    def test_bandung_utc_and_active_branches(self):
        for name in ("1211", "202501", "202505", "legacy"):
            cfg = load_config(f"configs/bandung/bandung-a1-fuse-{name}.yaml")
            self.assertEqual(cfg["utc_offset_hours"], 7)
            self.assertEqual(cfg["test_context"], "train")
            self.assertEqual(resolve_fusion_weights(cfg),
                             read_weights(f"configs/fusion/bandung_a1_{name}.yaml"))

    def test_tokyo_a1_overlays_stay_city_local(self):
        w = read_weights("configs/fusion/tokyo_a1_202501.yaml")
        self.assertEqual(w, {"ppt": 1.0, "depart": 2.0, "tree": 0.25, "pref": 1.0})
        for name in ("tokyo-sota", "tokyo-sota-lr002"):
            cfg = load_config(f"configs/tokyo/{name}.yaml")
            self.assertTrue(cfg["use_city_fusion"])
            self.assertEqual(resolve_fusion_weights(cfg), w)
        self.assertFalse(bool(load_config("configs/city.yaml").get("use_city_fusion", False)))
        grid = read_grid("configs/fusion/tokyo_a1_grid.yaml")
        self.assertGreaterEqual(len(grid), 64)


if __name__ == "__main__":
    unittest.main()
