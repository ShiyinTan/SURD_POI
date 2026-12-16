"""Score residual: true-last marker and zero-scale identity."""

from __future__ import annotations

import unittest

import torch

from src.model.score_residual import ScoreResidual, stay_pair_loss, true_last_output_ids


class _Batch:
    def __init__(self, poi, valid, y=None, as_of=None, uid=None):
        self.poi = poi
        self.valid = valid
        self.y = y
        self.as_of = as_of
        self.uid = uid


class ScoreResidualTests(unittest.TestCase):
    def test_true_last_no_fallback(self):
        # Last step UNK (1) even though earlier known POI exists → -1.
        poi = torch.tensor([[2, 5, 1], [0, 0, 4]])
        valid = torch.tensor([[True, True, True], [False, False, True]])
        last = true_last_output_ids(poi, valid)
        self.assertEqual(int(last[0].item()), -1)
        self.assertEqual(int(last[1].item()), 2)  # 4-2

    def test_zero_scale_identity(self):
        cfg = {
            "use_stay_residual": True,
            "use_personal_timed": True,
            "use_nbhd_transition": False,
            "utc_offset_hours": 7.0,
            "personal_timed_hour_window": 2,
        }
        module = ScoreResidual(cfg)
        logits = torch.randn(2, 6)
        poi = torch.tensor([[2, 3, 4], [2, 2, 2]])
        valid = torch.ones(2, 3, dtype=torch.bool)
        batch = _Batch(
            poi,
            valid,
            y=torch.tensor([1, 0]),
            as_of=torch.tensor([100, 100]),
            uid=torch.tensor([0, 1]),
        )
        out = module(logits, batch)
        self.assertTrue(torch.allclose(out, logits))

    def test_stay_pair_empty_when_weight_zero(self):
        logits = torch.randn(2, 5)
        batch = _Batch(
            torch.tensor([[2, 3], [4, 5]]),
            torch.ones(2, 2, dtype=torch.bool),
            y=torch.tensor([0, 1]),
        )
        loss = stay_pair_loss(logits, batch, weight=0.0)
        self.assertEqual(float(loss.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
