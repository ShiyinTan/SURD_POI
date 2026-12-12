"""t424u: signal magnitude balance + SURD synergy fusion modes (default-off)."""

from __future__ import annotations

import unittest

import torch

from src.model.blocks import (
    TRIPLES16_HISTORY_WIDTHS,
    UNIFORM16_HISTORY_WIDTHS,
    InteractionBlocks,
    resolve_history_widths,
)
from src.model.signals import CandidateSignals, scale_name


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
        "signal_feature_norm_mode": "rms",
        "signal_scale_init": 1.0,
        "signal_extra_temp": 1.0,
        "signal_gate_temp": 1.0,
        "signal_moe_top_k": 2,
    }
    base.update(overrides)
    return base


class MagBalanceTests(unittest.TestCase):
    def test_signal_scale_init_shrinks_alpha(self) -> None:
        mod = CandidateSignals(_cfg(signal_scale_init=0.1))
        self.assertAlmostEqual(float(getattr(mod, scale_name("use_popularity"))), 0.1, places=5)

    def test_zscore_norm_zero_mean_unit_std(self) -> None:
        mod = CandidateSignals(_cfg(signal_feature_norm_mode="zscore"))
        self.assertTrue(mod.use_signal_feature_norm)
        raw = torch.tensor([[1.0, 2.0, 3.0, 10.0]])
        out = mod._normalize_feature(raw)
        self.assertAlmostEqual(float(out.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(out.std(unbiased=False)), 1.0, places=4)

    def test_rank_norm_in_unit_interval(self) -> None:
        mod = CandidateSignals(_cfg(signal_feature_norm_mode="rank"))
        raw = torch.tensor([[5.0, 1.0, 3.0, 2.0]])
        out = mod._normalize_feature(raw)
        self.assertTrue(torch.all(out >= 0.0) and torch.all(out <= 1.0))
        # 1 is smallest → rank 0; 5 is largest → rank 1
        self.assertEqual(float(out[0, 1]), 0.0)
        self.assertEqual(float(out[0, 0]), 1.0)

    def test_autogen_mag_recipes(self) -> None:
        from scripts.beijing_climb_autogen import MAG_BALANCE_RECIPES

        self.assertGreaterEqual(len(MAG_BALANCE_RECIPES), 8)
        tags = {t for t, _ in MAG_BALANCE_RECIPES}
        self.assertIn("magbal-zscore-v1", tags)
        self.assertIn("magbal-align-std-v1", tags)


class SynergyFuseTests(unittest.TestCase):
    def test_prod_matches_legacy_shape(self) -> None:
        widths = (12,) + (8,) * 15
        blocks = InteractionBlocks(32, 8, widths, synergy_fuse_mode="prod")
        hidden = {s: torch.randn(2, 32) for s in ("P", "C", "T", "L")}
        traj, packed = blocks(hidden)
        self.assertEqual(traj.shape, (2, sum(widths)))
        self.assertEqual(packed.shape, (2, 128))

    def test_attn_and_mlp_forward(self) -> None:
        widths = (12,) + (8,) * 15
        for mode in ("attn", "xattn", "bilinear", "mlp", "softmax_mix", "prod_attn"):
            blocks = InteractionBlocks(32, 8, widths, synergy_fuse_mode=mode)
            hidden = {s: torch.randn(3, 32) for s in ("P", "C", "T", "L")}
            traj, _ = blocks(hidden)
            self.assertEqual(traj.shape, (3, sum(widths)), msg=mode)
            self.assertTrue(torch.isfinite(traj).all(), msg=mode)

    def test_prod_attn_gate_neg_near_zero_lambda(self) -> None:
        widths = (12,) + (8,) * 15
        blocks = InteractionBlocks(
            32, 8, widths, synergy_fuse_mode="prod_attn", synergy_prod_attn_gate_init=-8.0
        )
        gate = float(blocks.mixers["PC"].res_gate)
        self.assertLess(gate, -5.0)
        import torch.nn.functional as F

        lam = float(torch.sigmoid(torch.tensor(gate)))
        self.assertLess(lam, 0.01)

    def test_interaction_dim_16_forward(self) -> None:
        widths = TRIPLES16_HISTORY_WIDTHS
        blocks = InteractionBlocks(32, 16, widths, synergy_fuse_mode="attn")
        hidden = {s: torch.randn(2, 32) for s in ("P", "C", "T", "L")}
        traj, _ = blocks(hidden)
        self.assertEqual(traj.shape, (2, sum(widths)))
        self.assertEqual(blocks.mixers["PC"].d, 16)

    def test_width_profiles_and_output_dim(self) -> None:
        t16 = resolve_history_widths({"history_width_profile": "triples16"})
        self.assertEqual(t16, TRIPLES16_HISTORY_WIDTHS)
        self.assertEqual(sum(t16), 264)
        u16 = resolve_history_widths({"history_width_profile": "uniform16"})
        self.assertEqual(u16, UNIFORM16_HISTORY_WIDTHS)
        self.assertEqual(sum(u16), 256)
        # Profile none falls back to history_widths / default.
        default = resolve_history_widths({"history_width_profile": "none"})
        self.assertEqual(len(default), 16)

    def test_autogen_synergy_recipes_set_output_dim(self) -> None:
        from scripts.beijing_climb_autogen import (
            SYNERGY_FUSE_RECIPES,
            _synergy_axis_ov,
            _synergy_width_ov,
        )

        self.assertGreaterEqual(len(SYNERGY_FUSE_RECIPES), 20)
        ov = _synergy_width_ov("triples16", user_dim=32)
        self.assertEqual(ov["history_width_profile"], "triples16")
        self.assertEqual(ov["output_dim"], "296")
        both = _synergy_axis_ov("both16", user_dim=32)
        self.assertEqual(both["interaction_dim"], "16")
        self.assertEqual(both["output_dim"], "296")
        tags = {t for t, _ in SYNERGY_FUSE_RECIPES}
        self.assertIn("synfuse-attn-t16-v2", tags)
        self.assertIn("synfuse-mlp-idim16-v2", tags)
        self.assertIn("synfuse-xattn-both16-v2", tags)
        self.assertIn("synfuse-prodattn-gateneg-v2", tags)


if __name__ == "__main__":
    unittest.main()
