"""Stronger logit-expression modes (default-off; t414u)."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from src.model.logit_expr import LogitExpression
from src.model.signals import CandidateSignals, scale_name


def _cfg(**overrides):
    base = {
        "logit_expr_mode": "dot",
        "logit_mlp_hidden": 32,
        "logit_mlp_glu": False,
        "logit_n_heads": 1,
        "use_logit_head_gate": False,
        "use_logit_pathways": False,
        "logit_pathway_fuse": "sum",
        "logit_moe_experts": 0,
        "logit_cross_attn_heads": 2,
        "use_logit_residual_scale": False,
        "logit_max_signals": 8,
        "encoder_dim": 16,
    }
    base.update(overrides)
    return base


class LogitExprTests(unittest.TestCase):
    def test_dot_matches_qw_plus_signals(self) -> None:
        n_poi, dim, bsz = 12, 16, 3
        cfg = _cfg()
        expr = LogitExpression(cfg, n_poi, dim, encoder_dim=16)
        query = torch.randn(bsz, dim)
        W = torch.randn(n_poi, dim)
        b = torch.randn(n_poi)
        stack = torch.randn(bsz, 2, n_poi)
        out = expr(query, W, b, flags=["use_popularity", "use_distance"], signal_stack=stack)
        expected = query @ W.T + b + stack.sum(dim=1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))

    def test_candidate_mlp_shape(self) -> None:
        n_poi, dim, bsz = 10, 16, 2
        expr = LogitExpression(_cfg(logit_expr_mode="candidate_mlp"), n_poi, dim, 16)
        query = torch.randn(bsz, dim)
        W = torch.randn(n_poi, dim)
        b = torch.zeros(n_poi)
        stack = torch.randn(bsz, 3, n_poi)
        out = expr(query, W, b, signal_stack=stack)
        self.assertEqual(out.shape, (bsz, n_poi))
        self.assertTrue(torch.isfinite(out).all())

    def test_ncf_and_glu_forward(self) -> None:
        n_poi, dim, bsz = 8, 16, 2
        expr = LogitExpression(
            _cfg(logit_expr_mode="ncf", logit_mlp_glu=True), n_poi, dim, 16
        )
        out = expr(torch.randn(bsz, dim), torch.randn(n_poi, dim), torch.zeros(n_poi))
        self.assertEqual(out.shape, (bsz, n_poi))

    def test_multihead_gate_and_moe(self) -> None:
        n_poi, dim, bsz = 9, 16, 2
        expr = LogitExpression(
            _cfg(logit_n_heads=3, use_logit_head_gate=True, logit_moe_experts=2),
            n_poi,
            dim,
            16,
        )
        out = expr(torch.randn(bsz, dim), torch.randn(n_poi, dim), torch.zeros(n_poi))
        self.assertEqual(out.shape, (bsz, n_poi))
        self.assertIsNotNone(expr.extra_W)
        self.assertIsNotNone(expr.moe_W)

    def test_pathway_mlp(self) -> None:
        n_poi, dim, bsz = 7, 16, 2
        expr = LogitExpression(
            _cfg(
                logit_expr_mode="pathway_mlp",
                use_logit_pathways=True,
                logit_pathway_fuse="mlp",
            ),
            n_poi,
            dim,
            16,
        )
        flags = ["use_popularity", "use_distance", "use_transition", "use_repeat"]
        stack = torch.randn(bsz, len(flags), n_poi)
        out = expr(
            torch.randn(bsz, dim),
            torch.randn(n_poi, dim),
            torch.zeros(n_poi),
            flags=flags,
            signal_stack=stack,
        )
        self.assertEqual(out.shape, (bsz, n_poi))

    def test_cross_attn_with_history(self) -> None:
        n_poi, dim, bsz, t, enc = 6, 16, 2, 4, 8
        expr = LogitExpression(
            _cfg(logit_expr_mode="cross_attn", logit_cross_attn_heads=2),
            n_poi,
            dim,
            encoder_dim=enc,
        )
        hist = torch.randn(bsz, t, enc * 4)
        valid = torch.ones(bsz, t, dtype=torch.bool)
        valid[:, -1] = False
        out = expr(
            torch.randn(bsz, dim),
            torch.randn(n_poi, dim),
            torch.zeros(n_poi),
            history_states=hist,
            history_valid=valid,
        )
        self.assertEqual(out.shape, (bsz, n_poi))
        self.assertTrue(torch.isfinite(out).all())

    def test_signal_film_and_transform(self) -> None:
        cfg = {
            "utc_offset_hours": 8,
            "output_dim": 16,
            "use_popularity": True,
            "use_distance": True,
            "use_signal_film": True,
            "signal_feature_transform": "softplus",
            "use_signal_per_temp": True,
            "signal_fusion_mode": "sum",
        }
        mod = CandidateSignals(cfg)
        feats = {
            "use_popularity": torch.randn(3, 5),
            "use_distance": torch.randn(3, 5),
        }
        mod.parts = lambda batch, index: feats  # type: ignore[method-assign]
        flags, stack = mod.feature_stack(None, None, query=torch.randn(3, 16))
        self.assertEqual(flags, ["use_popularity", "use_distance"])
        self.assertEqual(stack.shape, (3, 2, 5))
        out = mod(None, None, query=torch.randn(3, 16))
        self.assertEqual(out.shape, (3, 5))

    def test_full_softmax_uniform_at_init(self) -> None:
        cfg = {
            "utc_offset_hours": 8,
            "output_dim": 8,
            "use_popularity": True,
            "use_distance": True,
            "use_knn": True,
            "signal_fusion_mode": "full_softmax",
        }
        mod = CandidateSignals(cfg)
        feats = {
            "use_popularity": torch.ones(2, 4),
            "use_distance": torch.full((2, 4), 2.0),
            "use_knn": torch.full((2, 4), 3.0),
        }
        mod.parts = lambda batch, index: feats  # type: ignore[method-assign]
        out = mod(None, None, query=None)
        # Zero-init mix → uniform 1/3 weights on scaled features (scales init 1).
        expected = (1.0 + 2.0 + 3.0) / 3.0
        self.assertTrue(torch.allclose(out, torch.full_like(out, expected), atol=1e-5))

    def test_autogen_logit_recipes_exist(self) -> None:
        from scripts.beijing_climb_autogen import LOGIT_EXPR_RECIPES, SIGNAL_FUSION_RECIPES

        self.assertGreaterEqual(len(LOGIT_EXPR_RECIPES), 8)
        modes = {ov.get("logit_expr_mode") for _, ov in LOGIT_EXPR_RECIPES if "logit_expr_mode" in ov}
        self.assertIn("candidate_mlp", modes)
        self.assertIn("ncf", modes)
        self.assertIn("cross_attn", modes)
        self.assertTrue(any("use_signal_film" in ov for _, ov in SIGNAL_FUSION_RECIPES))


if __name__ == "__main__":
    unittest.main()
