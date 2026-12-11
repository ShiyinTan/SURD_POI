"""Rank-aware logit fusion (default sum; t460u)."""

from __future__ import annotations

import unittest

import torch

from src.model.logit_fuse import LogitFuse, hard_rank, soft_rank


def _cfg(**overrides):
    base = {
        "logit_fuse_mode": "sum",
        "logit_fuse_tau": 1.0,
        "logit_fuse_rrf_k": 60.0,
        "logit_fuse_w_a": 1.0,
        "logit_fuse_w_s": 1.0,
        "logit_fuse_learn_w": False,
        "logit_fuse_norm": "log_softmax",
        "logit_fuse_gate": "none",
        "logit_fuse_hard_eval": False,
        "logit_fuse_recall_by": "signal",
        "logit_fuse_topk": 3,
        "logit_fuse_chunk": 4,
    }
    base.update(overrides)
    return base


class SoftRankTests(unittest.TestCase):
    def test_soft_rank_order_matches_hard(self) -> None:
        scores = torch.tensor([[3.0, 1.0, 2.0]])
        soft = soft_rank(scores, tau=0.05, chunk=2)
        hard = hard_rank(scores)
        # Best score (3.0) → smallest soft/hard rank.
        self.assertEqual(int(hard[0].argmin()), 0)
        self.assertEqual(int(soft[0].argmin()), 0)
        self.assertTrue(torch.isfinite(soft).all())

    def test_soft_rank_chunk_matches_full(self) -> None:
        torch.manual_seed(0)
        scores = torch.randn(2, 17)
        full = soft_rank(scores, tau=1.0, chunk=64)
        chunked = soft_rank(scores, tau=1.0, chunk=5)
        self.assertTrue(torch.allclose(full, chunked, atol=1e-5))

    def test_soft_rank_differentiable(self) -> None:
        scores = torch.randn(2, 8, requires_grad=True)
        loss = soft_rank(scores, tau=1.0, chunk=3).sum()
        loss.backward()
        self.assertIsNotNone(scores.grad)
        self.assertTrue(torch.isfinite(scores.grad).all())


class LogitFuseModesTests(unittest.TestCase):
    def test_sum_default(self) -> None:
        fuse = LogitFuse(_cfg())
        a = torch.randn(3, 10)
        s = torch.randn(3, 10)
        out = fuse(a, s)
        self.assertTrue(torch.allclose(out, a + s))
        self.assertTrue(torch.allclose(fuse(a, None), a))

    def test_soft_rrf_shape_and_finite(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="soft_rrf", logit_fuse_learn_w=True))
        a = torch.randn(2, 12)
        s = torch.randn(2, 12)
        out = fuse(a, s)
        self.assertEqual(out.shape, (2, 12))
        self.assertTrue(torch.isfinite(out).all())
        # Higher when both pathways rank the item highly.
        self.assertGreater(float(out[0].max()), float(out[0].min()))

    def test_soft_logrank_train_grad(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="soft_logrank", logit_fuse_learn_w=True))
        a = torch.randn(2, 9, requires_grad=True)
        s = torch.randn(2, 9, requires_grad=True)
        out = fuse(a, s)
        out.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(s.grad).all())

    def test_norm_sum_log_softmax(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="norm_sum", logit_fuse_norm="log_softmax"))
        a = torch.randn(2, 11)
        s = torch.randn(2, 11)
        out = fuse(a, s)
        self.assertEqual(out.shape, a.shape)
        self.assertTrue(torch.isfinite(out).all())

    def test_norm_sum_zscore(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="norm_sum", logit_fuse_norm="zscore"))
        a = torch.tensor([[10.0, 0.0, -10.0]])
        s = torch.tensor([[100.0, 50.0, 0.0]])
        out = fuse(a, s)
        # After z-score, magnitudes are comparable; argmax of fused should be idx 0.
        self.assertEqual(int(out[0].argmax()), 0)

    def test_hard_eval_rrf(self) -> None:
        fuse = LogitFuse(
            _cfg(logit_fuse_mode="soft_rrf", logit_fuse_hard_eval=True, logit_fuse_rrf_k=1.0)
        )
        a = torch.tensor([[3.0, 1.0, 2.0]])
        s = torch.tensor([[1.0, 3.0, 2.0]])
        fuse.eval()
        out = fuse(a, s)
        # hard ranks: a→(1,3,2), s→(3,1,2); RRF = 1/(1+r_a)+1/(1+r_s)
        # i0: 1/2+1/4=0.75; i1: 1/4+1/2=0.75; i2: 1/3+1/3≈0.667
        self.assertTrue(torch.isfinite(out).all())
        self.assertAlmostEqual(float(out[0, 0]), 0.75, places=5)
        self.assertAlmostEqual(float(out[0, 1]), 0.75, places=5)

    def test_twostage_masks_outside(self) -> None:
        fuse = LogitFuse(
            _cfg(
                logit_fuse_mode="twostage",
                logit_fuse_topk=2,
                logit_fuse_recall_by="signal",
                logit_fuse_tau=0.1,
            )
        )
        # s prefers 0 and 1; a prefers 2.
        a = torch.tensor([[0.0, 0.0, 5.0]])
        s = torch.tensor([[3.0, 2.0, 0.0]])
        fuse.train()
        out = fuse(a, s)
        # Outside pool (idx 2) should be largely suppressed.
        self.assertLess(float(out[0, 2]), float(out[0, 0]))
        self.assertLess(float(out[0, 2]), -100.0)

    def test_unknown_mode_raises(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="bogus"))
        with self.assertRaises(ValueError):
            fuse(torch.randn(1, 4), torch.randn(1, 4))

    def test_sample_gate_weights(self) -> None:
        fuse = LogitFuse(
            _cfg(logit_fuse_mode="norm_sum", logit_fuse_gate="sample", logit_fuse_learn_w=True)
        )
        out = fuse(torch.randn(3, 6), torch.randn(3, 6))
        self.assertEqual(out.shape, (3, 6))
        self.assertTrue(torch.isfinite(out).all())


if __name__ == "__main__":
    unittest.main()
