"""Regression tests for vectorized evidence and fixed-branch reuse."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.city_branch.departure import DepartEvent, DepartModel, _chord_km
from src.city_branch.fusion import CityBranchState
from src.city_branch.place_evidence import build_evidence_from_examples
from src.city_branch.runtime import apply_city_branch
from src.data.features import collate_prefixes


def example(uid, trail, src, dst, at):
    return dict(uid=uid, trail_id=trail, target_index=1, poi=np.array([src + 2]),
                category=np.array([2]), loc=np.zeros((1, 8), np.float32),
                time=np.zeros((1, 6), np.float32), as_of=at, target_time=at + 1,
                raw_user_key=str(uid), y=dst, split="validation")


class CityCPUTests(unittest.TestCase):
    def test_history_visibility_and_direction(self):
        xyz = np.array([[1, 0, 0], [1, 0.001, 0], [1, 0.002, 0], [0, 0, 0]], np.float32)
        rows = [
            example(1, "a", 0, 1, 3), example(1, "b", 1, 0, 6),
            example(1, "exclude", 0, 2, 8), example(2, "exclude", 0, 2, 8),
            example(2, "future_arrival", 0, 2, 10), example(1, "late", 2, 1, 12),
        ]
        index = build_evidence_from_examples(
            rows, n_poi=4, n_cat_in=4, utc_offset_hours=9, place_xyz=xyz,
            place_xyz_valid=np.array([True, True, True, False]), place_cat=np.array([2, 3, 2, 0]),
        )
        q = dict(uid=1, trail_id="exclude", prefix_poi=np.array([3, 2]),
                 prefix_cat=np.array([3, 2]), prefix_loc=np.zeros((2, 8), np.float32),
                 prefix_valid=np.array([True, True]))
        f = index.feature_matrix(as_of=10, **q)
        np.testing.assert_array_equal(f[:, 15], [0, 1, 0, 0])
        np.testing.assert_array_equal(f[:, 16], [0, 1, 0, 0])
        np.testing.assert_array_equal(f[:, 37], [0, 1, 1, 0])
        np.testing.assert_array_equal(f[:, 38], [0, 1, 0, 0])
        np.testing.assert_array_equal(f[:, 28], [1, 0, 1, 0])
        self.assertTrue(np.isnan(f[3, 25]))
        self.assertEqual(f[0, 24], 0)
        self.assertTrue(np.isnan(f[1, 24]))
        self.assertEqual(f[2, 25], np.float32(6371.0 * np.linalg.norm(xyz[1] - xyz[2])))
        self.assertEqual(index.feature_matrix(as_of=11, **q)[2, 37], 2)
        self.assertTrue(np.isnan(index.feature_matrix(as_of=2, **q)[:, 25]).all())

    def test_depart_matches_scalar_distances(self):
        xyz = np.array([[1, 0, 0], [0, 0, 0], [1, 0.002, 0.003], [np.nan, 0, 0]], np.float32)
        model = DepartModel(4, 2, 4)
        model.set_poi_coords(xyz, np.array([False, True, True, True]))
        event = DepartEvent(1, 1, 1.0, 0, 2, 1, xyz[0], True)
        d = [0.0] + [_chord_km(xyz[0], v) for v in xyz[1:]]
        np.testing.assert_array_equal(model._logits_one(event), (-np.log1p(np.array(d) / 0.5)).astype("f"))

    def test_cache_reuses_only_fixed_inputs_and_obeys_budget(self):
        model = DepartModel(4, 3, 4)
        model.U[1, 1] = 2
        state = CityBranchState("tokyo", depart=model, cache_limit_bytes=4096)
        cfg = dict(use_tokyo_depart=True)
        x = example(1, "same", 0, 1, 3)
        z = torch.zeros(1, 4)
        with patch.object(state, "components", wraps=state.components) as components:
            def score(row, logits=z):
                return apply_city_branch(logits, collate_prefixes([row], "tokyo"), state, cfg)

            initial = score(x)
            np.testing.assert_array_equal(score(x, z + 2), initial + 1)
            self.assertEqual(components.call_count, 1)
            for update in (dict(split="test"), dict(as_of=4), dict(trail_id="new"),
                           dict(poi=np.array([3])), dict(uid=2)):
                score(dict(x, **update))
            self.assertEqual(components.call_count, 6)
            self.assertTrue(all("ppt" not in v for v in state.aux_cache.values()))
            state.cache_limit_bytes = 1
            score(dict(x, as_of=5))
            score(dict(x, as_of=5))
            self.assertEqual(components.call_count, 8)
