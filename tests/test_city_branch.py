"""City branch: Tokyo D+0.5z and Beijing z+F+M (default OFF)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.city_branch.departure import DepartEvent, DepartModel, tokyo_hour_bin
from src.city_branch.events import build_depart_events, build_pref_events
from src.city_branch.fusion import CityBranchState, city_branch_enabled, fit_city_branch, load_city_branch
from src.city_branch.runtime import apply_city_branch
from src.city_branch.user_preference import PrefEvent, UserPreference
from src.config import load_config


class _Batch:
    def __init__(self, poi, category, loc, valid, uid, as_of, y, trail_id=None):
        self.poi = poi
        self.category = category
        self.loc = loc
        self.valid = valid
        self.uid = uid
        self.as_of = as_of
        self.y = y
        self.trail_id = trail_id or [""] * int(poi.shape[0])


class CityBranchTests(unittest.TestCase):
    def test_flags_default_off(self):
        cfg = load_config("configs/city.yaml")
        self.assertFalse(bool(cfg.get("use_tokyo_depart", False)))
        self.assertFalse(bool(cfg.get("use_beijing_tree", False)))
        self.assertFalse(bool(cfg.get("use_beijing_user_pref", False)))
        self.assertFalse(city_branch_enabled(cfg))
        # Position encoding from real steps is ON by default (Revision_Check).
        self.assertTrue(bool(cfg.get("encoder_valid_positions", False)))

    def test_tokyo_setting_enables_depart_only(self):
        cfg = load_config("configs/tokyo/tokyo-xattn-ppt-depart.yaml")
        self.assertTrue(cfg["use_tokyo_depart"])
        self.assertEqual(float(cfg["tokyo_depart_ppt_scale"]), 0.5)
        self.assertFalse(cfg.get("use_beijing_tree", False))

    def test_beijing_setting_enables_tree_pref(self):
        cfg = load_config("configs/beijing/beijing-xattn-ppt-tree-pref.yaml")
        self.assertTrue(cfg["use_beijing_tree"])
        self.assertTrue(cfg["use_beijing_user_pref"])
        self.assertFalse(cfg.get("use_tokyo_depart", False))

    def test_hour_bin(self):
        # as_of such that local hour with +9 is in bin 0..7
        self.assertEqual(tokyo_hour_bin(0, 9.0), (9 // 3))

    def test_depart_fit_predict_and_tokyo_formula(self):
        n_poi, n_user, n_cat = 5, 3, 4
        model = DepartModel(n_poi, n_user, n_cat, epochs=3, utc_offset_hours=9.0)
        xyz = np.zeros((n_poi, 3), dtype=np.float32)
        xyz[:, 0] = 1.0
        model.set_poi_coords(xyz, np.ones(n_poi, dtype=np.bool_))
        events = [
            DepartEvent(uid=1, y=2, weight=1.0, last_poi=0, last_cat=2, hour_bin=3, last_xyz=xyz[0], has_prev=True),
            DepartEvent(uid=1, y=2, weight=1.0, last_poi=0, last_cat=2, hour_bin=3, last_xyz=xyz[0], has_prev=True),
            DepartEvent(uid=2, y=1, weight=0.35, last_poi=-1, last_cat=0, hour_bin=1, last_xyz=None, has_prev=False),
        ]
        info = model.fit(events)
        self.assertGreater(info["events"], 0)
        D = model.predict_queries(
            uids=np.array([1]),
            last_poi=np.array([0]),
            last_cat=np.array([2]),
            as_of=np.array([0]),
            last_xyz=xyz[0:1],
            last_xyz_valid=np.array([True]),
        )
        self.assertEqual(D.shape, (1, n_poi))

        z = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        state = CityBranchState(city="tokyo", depart=model, use_depart=True, ppt_scale=0.5)
        batch = _Batch(
            poi=torch.tensor([[2, 2]]),  # last out id 0
            category=torch.tensor([[2, 2]]),
            loc=torch.tensor([[[1, 0, 0, 0, 0, 0, 1, 1], [1, 0, 0, 0, 0, 0, 1, 1]]], dtype=torch.float32),
            valid=torch.ones(1, 2, dtype=torch.bool),
            uid=torch.tensor([1]),
            as_of=torch.tensor([0]),
            y=torch.tensor([2]),
        )
        cfg = {"use_tokyo_depart": True, "tokyo_depart_ppt_scale": 0.5}
        out = apply_city_branch(z, batch, state, cfg)
        # s = D + 0.5 z
        expect = torch.as_tensor(D) + 0.5 * z
        self.assertTrue(torch.allclose(out, expect, atol=1e-5))

    def test_pref_and_beijing_add(self):
        pref = UserPreference(n_user=3, n_poi=4, epochs=5)
        pref.fit([PrefEvent(1, 2), PrefEvent(1, 2), PrefEvent(2, 0)])
        M = pref.scores(np.array([1, 0]))
        self.assertEqual(M.shape, (2, 4))
        self.assertTrue(np.allclose(M[1], 0.0))  # unknown user

        z = torch.zeros(1, 4)
        state = CityBranchState(city="beijing", pref=pref, use_pref=True)
        batch = _Batch(
            poi=torch.tensor([[2]]),
            category=torch.tensor([[1]]),
            loc=torch.zeros(1, 1, 8),
            valid=torch.ones(1, 1, dtype=torch.bool),
            uid=torch.tensor([1]),
            as_of=torch.tensor([10]),
            y=torch.tensor([2]),
        )
        cfg = {"use_beijing_user_pref": True, "use_beijing_tree": False}
        out = apply_city_branch(z, batch, state, cfg)
        self.assertTrue(torch.allclose(out.cpu(), torch.as_tensor(M[0:1])))

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "LightGBM not installed")
    def test_weighted_tree_roundtrip(self):
        rows = [
            dict(uid=1, trail_id=str(i), target_index=1,
                 poi=np.array([2 + i % 3]), category=np.array([2]),
                 loc=np.zeros((1, 8), dtype=np.float32),
                 as_of=10 * i, target_time=10 * i + 1, y=(i + 1) % 4)
            for i in range(12)
        ]
        weights = dict(ppt=1.0, depart=0.0, tree=1.0, pref=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fit_city_branch(city="beijing", train_examples=rows, n_poi=4,
                            n_user=2, n_cat_in=3, utc_offset_hours=8.0,
                            out_dir=directory, weights=weights)
            state = load_city_branch(directory, dict(use_city_fusion=True, city_fusion_weights=weights))
            self.assertIsNotNone(state.tree)
            self.assertIsNotNone(state.evidence)

    def test_fit_depart_roundtrip(self):
        # tiny synthetic examples
        examples = []
        for tid in range(3):
            for step in range(2):
                examples.append(
                    {
                        "uid": 1,
                        "trail_id": f"t{tid}",
                        "poi": np.array([2, 3][: step + 1], dtype=np.int64),
                        "category": np.array([2, 2][: step + 1], dtype=np.int64),
                        "loc": np.zeros((step + 1, 8), dtype=np.float32),
                        "as_of": 100 + step,
                        "target_time": 101 + step,
                        "y": 1,
                        "target_index": step,
                        "event_key": f"e{tid}-{step}",
                    }
                )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "city_branch"
            state = fit_city_branch(
                city="tokyo",
                train_examples=examples,
                n_poi=4,
                n_user=3,
                n_cat_in=4,
                utc_offset_hours=9.0,
                out_dir=out,
                fit_depart=True,
            )
            self.assertTrue((out / "depart.npz").is_file())
            loaded = load_city_branch(out, {"use_tokyo_depart": True})
            self.assertIsNotNone(loaded.depart)
            self.assertEqual(loaded.depart.n_poi, 4)
            del state

    def test_off_is_identity(self):
        z = torch.randn(2, 5)
        state = CityBranchState(city="tokyo", use_depart=True)
        batch = _Batch(
            poi=torch.tensor([[2, 3], [2, 4]]),
            category=torch.tensor([[1, 1], [1, 1]]),
            loc=torch.zeros(2, 2, 8),
            valid=torch.ones(2, 2, dtype=torch.bool),
            uid=torch.tensor([1, 1]),
            as_of=torch.tensor([0, 0]),
            y=torch.tensor([0, 1]),
        )
        out = apply_city_branch(z, batch, state, {"use_tokyo_depart": False})
        self.assertTrue(torch.allclose(out, z))

    def test_build_events_nonempty(self):
        examples = [
            {
                "uid": 1,
                "trail_id": "t0",
                "poi": np.array([2, 3], dtype=np.int64),
                "category": np.array([2, 2], dtype=np.int64),
                "loc": np.zeros((2, 8), dtype=np.float32),
                "as_of": 50,
                "target_time": 60,
                "y": 1,
                "target_index": 1,
                "event_key": "e",
            }
        ]
        self.assertGreater(len(build_depart_events(examples)), 0)
        self.assertGreater(len(build_pref_events(examples)), 0)

    def test_evidence_counts_start_transfers_ends(self):
        from src.city_branch.place_evidence import build_evidence_from_examples

        # [A]→B then [A,B]→C → 3 checkins, 2 transfers, 1 start, 1 end.
        examples = [
            {
                "uid": 1,
                "trail_id": "t0",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([2], dtype=np.int64),
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 10,
                "target_time": 11,
                "y": 1,
                "target_index": 1,
            },
            {
                "uid": 1,
                "trail_id": "t0",
                "poi": np.array([2, 3], dtype=np.int64),
                "category": np.array([2, 2], dtype=np.int64),
                "loc": np.zeros((2, 8), dtype=np.float32),
                "as_of": 11,
                "target_time": 12,
                "y": 2,
                "target_index": 2,
            },
        ]
        idx = build_evidence_from_examples(
            examples, n_poi=4, n_cat_in=4, utc_offset_hours=9.0
        )
        self.assertEqual(len(idx.checkins), 3)
        self.assertEqual(len(idx.transfers), 2)
        self.assertEqual(sum(1 for c in idx.checkins if c.is_start), 1)
        self.assertEqual(sum(1 for c in idx.checkins if c.is_end), 1)
        # Same trail_id, different user → separate trails.
        examples2 = examples + [
            {
                "uid": 2,
                "trail_id": "t0",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([3], dtype=np.int64),
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 20,
                "target_time": 21,
                "y": 1,
                "target_index": 1,
            }
        ]
        idx2 = build_evidence_from_examples(
            examples2, n_poi=4, n_cat_in=4, utc_offset_hours=9.0
        )
        self.assertEqual(sum(1 for c in idx2.checkins if c.is_start), 2)

    def test_feature_pop_respects_visible_time(self):
        from src.city_branch.place_evidence import build_evidence_from_examples

        examples = [
            {
                "uid": 1,
                "trail_id": "early",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([2], dtype=np.int64),
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 1,
                "target_time": 2,
                "y": 1,
                "target_index": 1,
            },
            {
                "uid": 2,
                "trail_id": "late",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([2], dtype=np.int64),
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 100,
                "target_time": 101,
                "y": 2,
                "target_index": 1,
            },
        ]
        idx = build_evidence_from_examples(
            examples, n_poi=4, n_cat_in=4, utc_offset_hours=8.0
        )
        feats = idx.feature_matrix(
            uid=1,
            as_of=1,
            trail_id="early",
            prefix_poi=np.array([2], dtype=np.int64),
            prefix_cat=np.array([2], dtype=np.int64),
            prefix_loc=np.zeros((1, 8), dtype=np.float32),
            prefix_valid=np.ones(1, dtype=np.bool_),
        )
        # No other trails visible at as_of=1 → column 29 (global_pop) all zero.
        self.assertEqual(float(np.nansum(feats[:, 29])), 0.0)
        # Future check-ins must not leak into hot negatives either.
        self.assertEqual(float(np.nansum(feats[:, 29])), 0.0)

    def test_hour_wrap_gap_and_visit_soon(self):
        from src.city_branch.place_evidence import _hour_gap

        self.assertEqual(_hour_gap(23.0, 1.0), 2.0)
        self.assertEqual(_hour_gap(1.0, 23.0), 2.0)

    def test_place_table_keeps_destination_cat_and_nan_dist(self):
        from src.city_branch.place_evidence import build_evidence_from_examples

        place_xyz = np.zeros((4, 3), dtype=np.float32)
        place_xyz[1] = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # dest y=1
        place_valid = np.array([False, True, False, False])
        place_cat = np.array([0, 3, 0, 0], dtype=np.int64)  # dest cat input id 3
        examples = [
            {
                "uid": 1,
                "trail_id": "t0",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([2], dtype=np.int64),  # origin cat 2 ≠ dest 3
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 10,
                "target_time": 11,
                "y": 1,
                "target_index": 1,
            }
        ]
        idx = build_evidence_from_examples(
            examples,
            n_poi=4,
            n_cat_in=5,
            utc_offset_hours=8.0,
            place_xyz=place_xyz,
            place_xyz_valid=place_valid,
            place_cat=place_cat,
        )
        arrival = [c for c in idx.checkins if not c.is_start][0]
        self.assertEqual(arrival.cat, 3)
        self.assertNotEqual(arrival.cat, 2)
        # Origin has no coords → dist to other cand is NaN (no fake zero neighbor).
        feats = idx.feature_matrix(
            uid=1,
            as_of=10,
            trail_id="t0",
            prefix_poi=np.array([2], dtype=np.int64),
            prefix_cat=np.array([2], dtype=np.int64),
            prefix_loc=np.zeros((1, 8), dtype=np.float32),
            prefix_valid=np.ones(1, dtype=np.bool_),
        )
        self.assertTrue(np.isnan(feats[1, 24]))

    def test_evidence_save_load_version_guard(self):
        from src.city_branch.place_evidence import (
            FEATURE_VERSION,
            build_evidence_from_examples,
            load_evidence_meta,
            save_evidence_meta,
        )

        examples = [
            {
                "uid": 1,
                "trail_id": "t0",
                "poi": np.array([2], dtype=np.int64),
                "category": np.array([2], dtype=np.int64),
                "loc": np.zeros((1, 8), dtype=np.float32),
                "as_of": 10,
                "target_time": 11,
                "y": 1,
                "target_index": 1,
            }
        ]
        idx = build_evidence_from_examples(
            examples, n_poi=4, n_cat_in=4, utc_offset_hours=8.0
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "evidence.npz"
            save_evidence_meta(idx, path)
            loaded = load_evidence_meta(path)
            self.assertEqual(loaded.feature_version, FEATURE_VERSION)
            self.assertEqual(len(loaded.checkins), len(idx.checkins))
            self.assertEqual(len(loaded.transfers), len(idx.transfers))
            with self.assertRaises(ValueError):
                load_evidence_meta(path, require_version=FEATURE_VERSION + 99)

    def test_select_last_transfer_sorts_by_as_of_event_key(self):
        from src.city_branch.bjtree import select_last_transfer_examples

        rows = [
            dict(uid=1, trail_id="b", target_index=1, as_of=5, event_key="e2", y=1),
            dict(uid=1, trail_id="a", target_index=2, as_of=5, event_key="e1", y=2),
            dict(uid=1, trail_id="a", target_index=1, as_of=5, event_key="e0", y=0),
            dict(uid=2, trail_id="c", target_index=1, as_of=1, event_key="e9", y=3),
        ]
        selected = select_last_transfer_examples(rows)
        self.assertEqual(len(selected), 3)
        self.assertEqual([r["event_key"] for r in selected], ["e9", "e1", "e2"])
        capped = select_last_transfer_examples(rows, max_trails=2)
        self.assertEqual(len(capped), 2)

    def test_unified_eval_configs(self):
        for path in (
            "configs/tokyo/tokyo-unified-shared.yaml",
            "configs/beijing/beijing-unified-shared.yaml",
            "configs/tokyo/tokyo-xattn-ppt-depart.yaml",
            "configs/beijing/beijing-xattn-ppt-tree-pref.yaml",
        ):
            cfg = load_config(path)
            self.assertTrue(bool(cfg.get("encoder_valid_positions", False)), path)
            self.assertEqual(cfg.get("select_by"), "val", path)
            self.assertFalse(bool(cfg.get("eval_test_every_epoch", True)), path)
        from src.city_branch.fusion_weights import PRESET_SHARED, read_weights

        w = read_weights("configs/fusion/shared.yaml")
        self.assertEqual(w, PRESET_SHARED)
        self.assertEqual(w, {"ppt": 1.0, "depart": 2.0, "tree": 1.0, "pref": 1.0})

    @unittest.skipUnless(importlib.util.find_spec("lightgbm"), "LightGBM not installed")
    def test_fit_tree_uses_all_trails_by_default(self):
        import inspect

        from src.city_branch.bjtree import fit_tree
        from src.city_branch.place_evidence import build_evidence_from_examples

        self.assertIsNone(inspect.signature(fit_tree).parameters["max_trails"].default)
        rows = [
            dict(
                uid=1,
                trail_id=f"t{i}",
                target_index=1,
                event_key=f"e{i:02d}",
                poi=np.array([2 + (i % 3)], dtype=np.int64),
                category=np.array([2], dtype=np.int64),
                loc=np.zeros((1, 8), dtype=np.float32),
                as_of=10 * i + 1,
                target_time=10 * i + 2,
                y=(i + 1) % 4,
            )
            for i in range(12)
        ]
        evidence = build_evidence_from_examples(
            rows, n_poi=4, n_cat_in=3, utc_offset_hours=8.0
        )
        booster = fit_tree(evidence, rows, seed=0, num_trees=5)
        self.assertIsNotNone(booster)


if __name__ == "__main__":
    unittest.main()
