"""t455u/t458u: dense SURD MoE + optional rec_loss_mode."""

from __future__ import annotations

import unittest

import torch

from src.model.objectives import recommendation_loss
from src.model.surd_inject import (
    N_BLOCKS,
    SURD_DIM,
    SurdCandBias,
    SurdHistTokenProj,
    SurdMoERouter,
    blockwise_gated_logits,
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

    def test_mean_history_no_label(self) -> None:
        teacher = torch.randn(50, SURD_DIM)
        poi = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        valid = torch.tensor(
            [[True, True, True, False], [True, True, False, False]]
        )
        rows = mean_history_teacher(teacher, poi, valid)
        self.assertEqual(tuple(rows.shape), (2, SURD_DIM))
        expect = teacher[[1, 2, 3]].mean(0)
        self.assertTrue(torch.allclose(rows[0], expect, atol=1e-5))

    def test_cand_bias_zero_init(self) -> None:
        bias = SurdCandBias(hidden=8)
        out = bias(torch.randn(20, SURD_DIM))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-7))

    def test_hist_token_zero_init(self) -> None:
        proj = SurdHistTokenProj(enc_dim=16, hidden=8)
        out = proj(torch.randn(2, 5, SURD_DIM))
        self.assertEqual(tuple(out.shape), (2, 5, 16))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out), atol=1e-7))

    def test_dense_moe_uniform_at_init(self) -> None:
        router = SurdMoERouter(hidden=8, temperature=1.0, pool="mean")
        s = torch.randn(4, SURD_DIM)
        omega, aux = router.route(s)
        self.assertEqual(tuple(omega.shape), (4, N_BLOCKS))
        # z≡0 ⇒ softmax=1/16 ⇒ ×16 ⇒ ω≡1
        self.assertTrue(torch.allclose(omega, torch.ones_like(omega), atol=1e-5))
        self.assertEqual(aux, {})

    def test_blockwise_gated_identity(self) -> None:
        torch.manual_seed(0)
        widths = (8, 8, 8, 8) + (4,) * 12
        hist = sum(widths)
        user = 8
        bsz, v = 3, 11
        q = torch.randn(bsz, hist + user)
        w = torch.randn(v, hist + user)
        bias = torch.randn(v)
        omega = torch.ones(bsz, N_BLOCKS)
        logits = blockwise_gated_logits(q, w, bias, widths, user, omega_sample=omega)
        ref = q @ w.T + bias
        self.assertTrue(torch.allclose(logits, ref, atol=1e-5))

    def test_teacher_hist_gate(self) -> None:
        widths = (16,) * 16
        gate = SurdBlockGate(widths, mode="teacher_hist", temperature=1.0, base_width=16)
        pieces = [torch.randn(3, w) for w in widths]
        rows = torch.rand(3, SURD_DIM)
        rows = rows / rows.sum(dim=-1, keepdim=True)
        out = gate(pieces, teacher_rows=rows)
        self.assertEqual(len(out), 16)


class RecLossModeTests(unittest.TestCase):
    def test_modes(self) -> None:
        torch.manual_seed(0)
        logits = torch.randn(5, 40)
        labels = torch.arange(5)
        for mode in (
            "ce",
            "bpr",
            "bpr_hard",
            "sampled_softmax",
            "listnet",
            "margin",
            "ce_bpr",
            "ce_hinge",
            "focal",
            "cosface",
            "approx_ndcg",
            "ce_listnet",
            "ss_topk_hinge",
            "approx_ndcg5",
            "lambdarank5",
            "listnet_hard",
        ):
            loss = recommendation_loss(
                logits, labels, mode=mode, n_neg=8, mix_alpha=0.25, margin=0.5
            )
            self.assertTrue(torch.isfinite(loss), msg=mode)


if __name__ == "__main__":
    unittest.main()