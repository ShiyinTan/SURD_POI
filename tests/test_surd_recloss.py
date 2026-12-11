"""t455u: per-POI SURD inject + optional rec_loss_mode (torch-light)."""

from __future__ import annotations

import unittest

import torch

from src.model.objectives import recommendation_loss
from src.model.surd_inject import (
    SURD_DIM,
    SurdCandBias,
    SurdHistTokenProj,
    mean_history_teacher,
    teacher_row_to_block_gates,
)
from src.model.seq_synergy import SurdBlockGate


class SurdInjectTests(unittest.TestCase):
    def test_teacher_to_16_gates(self) -> None:
        row = torch.zeros(SURD_DIM)
        row[0:4] = torch.tensor([0.1, 0.2, 0.05, 0.05])
        row[4:15] = 0.03
        row[15:] = 0.02
        gates = teacher_row_to_block_gates(row)
        self.assertEqual(tuple(gates.shape), (16,))
        self.assertGreater(float(gates[0]), 0.0)

    def test_mean_history_no_label(self) -> None:
        teacher = torch.randn(50, SURD_DIM)
        poi = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        valid = torch.tensor(
            [[True, True, True, False], [True, True, False, False]]
        )
        rows = mean_history_teacher(teacher, poi, valid)
        self.assertEqual(tuple(rows.shape), (2, SURD_DIM))
        # First row mean of teacher[1],teacher[2],teacher[3]
        expect = teacher[[1, 2, 3]].mean(0)
        self.assertTrue(torch.allclose(rows[0], expect, atol=1e-5))

    def test_cand_bias_zero_init(self) -> None:
        bias = SurdCandBias(hidden=8)
        teacher = torch.randn(20, SURD_DIM)
        out = bias(teacher)
        self.assertEqual(tuple(out.shape), (20,))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-7))

    def test_hist_token_zero_init(self) -> None:
        proj = SurdHistTokenProj(enc_dim=16, hidden=8)
        steps = torch.randn(2, 5, SURD_DIM)
        out = proj(steps)
        self.assertEqual(tuple(out.shape), (2, 5, 16))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-7))

    def test_teacher_hist_gate(self) -> None:
        widths = (16,) * 16
        gate = SurdBlockGate(widths, mode="teacher_hist", temperature=1.0, base_width=16)
        pieces = [torch.randn(3, w) for w in widths]
        rows = torch.rand(3, SURD_DIM)
        rows = rows / rows.sum(dim=-1, keepdim=True)
        out = gate(pieces, teacher_rows=rows)
        self.assertEqual(len(out), 16)
        self.assertEqual(tuple(out[0].shape), (3, 16))


class RecLossModeTests(unittest.TestCase):
    def test_ce_default(self) -> None:
        logits = torch.randn(4, 30)
        labels = torch.tensor([1, 2, 3, 0])
        loss = recommendation_loss(logits, labels, mode="ce")
        self.assertTrue(torch.isfinite(loss))

    def test_bpr_ss_margin_mix(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(5, 40)
        labels = torch.arange(5)
        for mode in ("bpr", "sampled_softmax", "margin", "ce_bpr", "focal"):
            loss = recommendation_loss(
                logits, labels, mode=mode, n_neg=8, mix_alpha=0.25, margin=0.5
            )
            self.assertTrue(torch.isfinite(loss), msg=mode)
            self.assertGreaterEqual(float(loss), 0.0)


if __name__ == "__main__":
    unittest.main()
