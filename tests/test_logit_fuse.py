"""Rank-aware logit fusion (default sum; t460u/t462u rankfuse)."""

from __future__ import annotations

import unittest

import torch

from src.model.logit_fuse import (
    LogitFuse,
    hard_rank,
    soft_rank,
    soft_rank_anchor,
    soft_rank_bincdf,
    soft_rank_exact,
    soft_rank_fastdiff,
    soft_rank_sampled,
    soft_rank_sortlocal,
    soft_rank_sortwin,
    soft_rank_topm,
)


def _cfg(**overrides):
    base = {
        "logit_fuse_mode": "sum",
        "logit_fuse_tau": 1.0,
        "logit_fuse_tau_start": 1.0,
        "logit_fuse_tau_end": 1.0,
        "logit_fuse_tau_anneal_epochs": 0,
        "logit_fuse_rrf_k": 60.0,
        "logit_fuse_w_a": 1.0,
        "logit_fuse_w_s": 1.0,
        "logit_fuse_learn_w": False,
        "logit_fuse_w_softmax": False,
        "logit_fuse_norm": "log_softmax",
        "logit_fuse_gate": "none",
        "logit_fuse_hard_eval": False,
        "logit_fuse_recall_by": "signal",
        "logit_fuse_topk": 3,
        "logit_fuse_chunk": 4,
        "logit_fuse_phi": "rrf",
        "logit_fuse_scale_invariant": True,
        "logit_fuse_out_temp": 1.0,
        "logit_fuse_residual": 0.0,
    }
    base.update(overrides)
    return base


class SoftRankTests(unittest.TestCase):
    def test_soft_rank_order_matches_hard(self) -> None:
        scores = torch.tensor([[3.0, 1.0, 2.0]])
        soft = soft_rank(scores, tau=0.05, chunk=2, start_at_one=True)
        hard = hard_rank(scores)
        self.assertEqual(int(hard[0].argmin()), 0)
        self.assertEqual(int(soft[0].argmin()), 0)
        self.assertTrue(torch.isfinite(soft).all())

    def test_soft_rank_chunk_matches_full(self) -> None:
        torch.manual_seed(0)
        scores = torch.randn(2, 17)
        full = soft_rank(scores, tau=1.0, chunk=64, scale_invariant=True, start_at_one=True)
        chunked = soft_rank(scores, tau=1.0, chunk=5, scale_invariant=True, start_at_one=True)
        self.assertTrue(torch.allclose(full, chunked, atol=1e-5))

    def test_soft_rank_differentiable(self) -> None:
        scores = torch.randn(2, 8, requires_grad=True)
        loss = soft_rank(scores, tau=1.0, chunk=3, scale_invariant=True, start_at_one=True).sum()
        loss.backward()
        self.assertIsNotNone(scores.grad)
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad.abs().sum()), 0.0)


class RankFuseTests(unittest.TestCase):
    def _rankfuse_cfg(self, **kw):
        base = dict(
            logit_fuse_mode="rankfuse",
            logit_fuse_w_softmax=True,
            logit_fuse_phi="rrf",
            logit_fuse_rrf_k=60.0,
            logit_fuse_scale_invariant=True,
            logit_fuse_chunk=8,
        )
        base.update(kw)
        return _cfg(**base)

    def test_scale_invariance_s_times_100(self) -> None:
        """s ← 100·s must not change rankfuse output (anti-swallow)."""
        torch.manual_seed(1)
        fuse = LogitFuse(self._rankfuse_cfg())
        fuse.eval()
        a = torch.randn(3, 24)
        s = torch.randn(3, 24)
        out1 = fuse(a, s)
        out2 = fuse(a, s * 100.0)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5, rtol=1e-4))

    def test_scale_invariance_a_times_100(self) -> None:
        torch.manual_seed(2)
        fuse = LogitFuse(self._rankfuse_cfg())
        a = torch.randn(2, 20)
        s = torch.randn(2, 20)
        out1 = fuse(a, s)
        out2 = fuse(a * 100.0, s)
        self.assertTrue(torch.allclose(out1, out2, atol=1e-5, rtol=1e-4))

    def test_gradients_finite_nonzero(self) -> None:
        fuse = LogitFuse(self._rankfuse_cfg())
        fuse.train()
        a = torch.randn(2, 16, requires_grad=True)
        s = torch.randn(2, 16, requires_grad=True)
        out = fuse(a, s)
        out.sum().backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(s.grad).all())
        self.assertFalse(torch.isnan(a.grad).any())
        self.assertGreater(float(a.grad.abs().sum()), 0.0)
        self.assertGreater(float(s.grad.abs().sum()), 0.0)
        # Softmax weights are trainable.
        self.assertIsNotNone(fuse.w_logits)
        self.assertIsNotNone(fuse.w_logits.grad)
        self.assertTrue(torch.isfinite(fuse.w_logits.grad).all())

    def test_softmax_weights_start_equal(self) -> None:
        fuse = LogitFuse(self._rankfuse_cfg(logit_fuse_w_a=1.0, logit_fuse_w_s=1.0))
        w_a, w_s = fuse.weights(torch.zeros(1, 4), torch.zeros(1, 4))
        self.assertAlmostEqual(float(w_a.view(-1)[0]), 0.5, places=5)
        self.assertAlmostEqual(float(w_s.view(-1)[0]), 0.5, places=5)

    def test_sum_still_default(self) -> None:
        fuse = LogitFuse(_cfg())
        a = torch.randn(2, 5)
        s = torch.randn(2, 5)
        self.assertTrue(torch.allclose(fuse(a, s), a + s))

    def test_hard_eval_rrf(self) -> None:
        fuse = LogitFuse(self._rankfuse_cfg(logit_fuse_hard_eval=True, logit_fuse_rrf_k=1.0))
        fuse.eval()
        a = torch.tensor([[3.0, 1.0, 2.0]])
        s = torch.tensor([[1.0, 3.0, 2.0]])
        out = fuse(a, s)
        self.assertTrue(torch.isfinite(out).all())

    def test_tau_anneal(self) -> None:
        fuse = LogitFuse(
            self._rankfuse_cfg(
                logit_fuse_tau_start=2.0,
                logit_fuse_tau_end=0.5,
                logit_fuse_tau_anneal_epochs=10,
            )
        )
        fuse.set_epoch(0)
        self.assertAlmostEqual(fuse.current_tau(), 2.0, places=5)
        fuse.set_epoch(10)
        self.assertAlmostEqual(fuse.current_tau(), 0.5, places=5)


class LegacyModeTests(unittest.TestCase):
    def _rankfuse_cfg(self, **kw):
        base = dict(
            logit_fuse_mode="rankfuse",
            logit_fuse_w_softmax=True,
            logit_fuse_phi="rrf",
            logit_fuse_rrf_k=60.0,
            logit_fuse_scale_invariant=True,
            logit_fuse_chunk=8,
        )
        base.update(kw)
        return _cfg(**base)

    def test_soft_rrf_shape(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="soft_rrf", logit_fuse_learn_w=True))
        out = fuse(torch.randn(2, 12), torch.randn(2, 12))
        self.assertEqual(out.shape, (2, 12))
        self.assertTrue(torch.isfinite(out).all())

    def test_norm_sum_zscore(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="norm_sum", logit_fuse_norm="zscore"))
        a = torch.tensor([[10.0, 0.0, -10.0]])
        s = torch.tensor([[100.0, 50.0, 0.0]])
        out = fuse(a, s)
        self.assertEqual(int(out[0].argmax()), 0)

    def test_twostage_masks_outside(self) -> None:
        fuse = LogitFuse(
            _cfg(
                logit_fuse_mode="twostage",
                logit_fuse_topk=2,
                logit_fuse_recall_by="signal",
                logit_fuse_tau=0.1,
            )
        )
        a = torch.tensor([[0.0, 0.0, 5.0]])
        s = torch.tensor([[3.0, 2.0, 0.0]])
        fuse.train()
        out = fuse(a, s)
        self.assertLess(float(out[0, 2]), -100.0)

    def test_exact_matches_reference_and_gradients(self) -> None:
        torch.manual_seed(3)
        scores = torch.randn(3, 37, requires_grad=True)
        ref = soft_rank(scores, tau=1.0, chunk=8, scale_invariant=True, start_at_one=True)
        got = soft_rank_exact(
            scores,
            1.0,
            chunk=16,
            scale_invariant=True,
            start_at_one=True,
            checkpoint_chunks=True,
        )
        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))
        ref.sum().backward(retain_graph=True)
        ref_grad = scores.grad.detach().clone()
        scores.grad = None
        got.sum().backward()
        self.assertTrue(torch.allclose(ref_grad, scores.grad, atol=1e-4, rtol=1e-4))

    def test_topm_full_vocab_matches_reference(self) -> None:
        torch.manual_seed(4)
        scores = torch.randn(2, 19)
        ref = soft_rank(scores, tau=1.0, chunk=8, scale_invariant=True, start_at_one=True)
        got = soft_rank_topm(scores, 1.0, 19, scale_invariant=True, start_at_one=True)
        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

    def test_accel_scale_invariance_and_gradients(self) -> None:
        torch.manual_seed(5)
        for accel, extra in (
            ("exact", {}),
            ("topm", {"logit_fuse_rank_topm": 8, "logit_fuse_rank_topm_src": "union"}),
            ("topm", {"logit_fuse_rank_topm": 8, "logit_fuse_rank_topm_src": "each", "logit_fuse_rank_fill": "const"}),
            ("sampled", {"logit_fuse_rank_topm": 6}),
            ("sortwin", {"logit_fuse_rank_window": 4}),
            ("bincdf", {"logit_fuse_rank_bins": 16}),
            ("anchor", {"logit_fuse_rank_anchors": 8}),
            ("anchor_rand", {"logit_fuse_rank_anchors": 8}),
            ("sortlocal", {"logit_fuse_rank_window": 4}),
            ("fastdiff", {}),
        ):
            fuse = LogitFuse(
                self._rankfuse_cfg(logit_fuse_rank_accel=accel, logit_fuse_hard_eval=True, **extra)
            )
            fuse.train()
            a = torch.randn(2, 20, requires_grad=True)
            s = torch.randn(2, 20, requires_grad=True)
            fuse.bind_rank_labels(torch.tensor([1, 2]))
            out1 = fuse(a, s)
            out2 = fuse(a, s * 100.0)
            self.assertTrue(torch.allclose(out1, out2, atol=1e-4, rtol=1e-3), accel)
            out1.sum().backward()
            self.assertTrue(torch.isfinite(a.grad).all(), accel)
            self.assertGreater(float(a.grad.abs().sum()), 0.0, accel)
            fuse.eval()
            with torch.no_grad():
                hard = fuse(a.detach(), s.detach())
            self.assertTrue(torch.isfinite(hard).all(), accel)

    def test_default_accel_stays_off(self) -> None:
        fuse = LogitFuse(self._rankfuse_cfg())
        self.assertEqual(fuse.rank_accel, "off")
        self.assertEqual(fuse.balanced, "off")

    def test_balanced_fusion_modes(self) -> None:
        torch.manual_seed(0)
        a = torch.randn(3, 12, requires_grad=True)
        s = torch.randn(3, 12, requires_grad=True)
        base = LogitFuse(self._rankfuse_cfg(logit_fuse_hard_eval=False))
        base.train()
        ranked = base(a, s)
        for mode in ("zscore", "std", "magbal", "logsoftmax"):
            fuse = LogitFuse(
                self._rankfuse_cfg(
                    logit_fuse_balanced=mode,
                    logit_fuse_w_softmax=True,
                    logit_fuse_hard_eval=True,
                )
            )
            fuse.train()
            out = fuse(a, s)
            self.assertEqual(tuple(out.shape), (3, 12), mode)
            self.assertTrue(torch.isfinite(out).all(), mode)
            self.assertFalse(torch.allclose(out, ranked), mode)
            if mode == "zscore":
                scaled = fuse(a * 3.0, s * 7.0)
                self.assertTrue(torch.allclose(out, scaled, atol=1e-5), mode)
            out.sum().backward(retain_graph=True)
            self.assertTrue(torch.isfinite(a.grad).all(), mode)
            a.grad = None
            s.grad = None
            fuse.eval()
            with torch.no_grad():
                ev = fuse(a.detach(), s.detach())
            self.assertTrue(torch.isfinite(ev).all(), mode)

    def test_unknown_mode_raises(self) -> None:
        fuse = LogitFuse(_cfg(logit_fuse_mode="bogus"))
        with self.assertRaises(ValueError):
            fuse(torch.randn(1, 4), torch.randn(1, 4))


if __name__ == "__main__":
    unittest.main()
