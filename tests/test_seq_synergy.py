"""t434u: sequence-preserving multi-source cross-attn + SURD block gates."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from src.model.blocks import InteractionBlocks
from src.model.seq_synergy import (
    SeqSynergyCrossAttn,
    SequenceReadout,
    SurdBlockGate,
    seq_synergy_enabled,
    truncate_last_k,
)


def _full(batch=2, length=6, d=16):
    # Right-aligned: pad on the left (invalid prefix).
    valid = torch.ones(batch, length, dtype=torch.bool)
    valid[1, :2] = False
    full = {s: torch.randn(batch, length, d) for s in ("P", "C", "T", "L")}
    return full, valid


class SeqSynergyTests(unittest.TestCase):
    def test_flag_default_off(self) -> None:
        self.assertFalse(seq_synergy_enabled({}))
        self.assertFalse(seq_synergy_enabled({"synergy_seq_mode": "off"}))
        self.assertTrue(seq_synergy_enabled({"synergy_seq_mode": "xattn"}))

    def test_truncate_last_k(self) -> None:
        full, valid = _full(length=10)
        cropped, v2 = truncate_last_k(full, valid, 4)
        self.assertEqual(cropped["P"].shape, (2, 4, 16))
        self.assertEqual(v2.shape, (2, 4))
        # Right-aligned crop: shared [:, -4:] keeps the rightmost steps.
        self.assertTrue(bool(v2[0].all()))
        self.assertTrue(bool(v2[1].all()))
        self.assertTrue(torch.allclose(cropped["P"][0], full["P"][0, 6:10]))
        self.assertTrue(torch.allclose(cropped["P"][1], full["P"][1, 6:10]))

    def test_truncate_last_k_keeps_short_rows(self) -> None:
        # Bandung xattn-ppt: batch width 50, max_len 32, short history n=10 (right-aligned).
        batch, width, dim, max_len = 2, 50, 8, 32
        valid = torch.zeros(batch, width, dtype=torch.bool)
        valid[0, -10:] = True
        valid[1, :] = True
        full = {s: torch.randn(batch, width, dim) for s in ("P", "C", "T", "L")}
        full["P"][0, -1] = 7.0
        cropped, v2 = truncate_last_k(full, valid, max_len)
        self.assertEqual(cropped["P"].shape, (batch, max_len, dim))
        self.assertTrue(bool(v2[0].any()), "short row must keep valid steps")
        self.assertEqual(int(v2[0].sum()), 10)
        self.assertEqual(int(v2[1].sum()), 32)
        self.assertTrue(torch.allclose(cropped["P"][0, -1], torch.full((dim,), 7.0)))

    def test_xattn_zero_init_near_prod(self) -> None:
        torch.manual_seed(0)
        low = {s: torch.randn(2, 5, 8) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 5, dtype=torch.bool)
        prod = low["P"] * low["C"]
        layer = SeqSynergyCrossAttn(8, n_heads=2, kv_mode="sum", mix_prod=True, prod_gate_init=-20.0)
        out = layer(low, "PC", valid, prod)
        self.assertEqual(out.shape, prod.shape)
        self.assertTrue(torch.allclose(out, prod, atol=1e-5))

    def test_pure_xattn_ignores_prod(self) -> None:
        torch.manual_seed(0)
        low = {s: torch.randn(2, 5, 8) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 5, dtype=torch.bool)
        prod = torch.zeros(2, 5, 8)
        layer = SeqSynergyCrossAttn(8, n_heads=2, kv_mode="sum", pure=True, mix_prod=False)
        out = layer(low, "PC", valid, prod)
        self.assertEqual(out.shape, (2, 5, 8))
        # Pure path must not collapse to the zero prod residual.
        self.assertGreater(float(out.abs().mean()), 1e-6)

    def test_prefer_p_q_source(self) -> None:
        from src.model.seq_synergy import resolve_q_source

        self.assertEqual(resolve_q_source("CT", "prefer_p"), "C")
        self.assertEqual(resolve_q_source("PCT", "prefer_p"), "P")
        self.assertEqual(resolve_q_source("CT", "first"), "C")

    def test_concat_kv_shape(self) -> None:
        low = {s: torch.randn(2, 5, 8) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 5, dtype=torch.bool)
        prod = low["P"] * low["C"] * low["T"]
        layer = SeqSynergyCrossAttn(8, n_heads=2, kv_mode="concat", mix_prod=False)
        out = layer(low, "PCT", valid, prod)
        self.assertEqual(out.shape, (2, 5, 8))

    def test_uniform16_pure_forward(self) -> None:
        from src.model.blocks import UNIFORM16_HISTORY_WIDTHS

        widths = UNIFORM16_HISTORY_WIDTHS
        blocks = InteractionBlocks(
            32,
            16,
            widths,
            synergy_seq_mode="xattn",
            synergy_seq_pure=True,
            synergy_seq_mix_prod=False,
            synergy_seq_max_len=32,
            seq_readout_mode="mean",
        )
        full = {s: torch.randn(2, 40, 32) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 40, dtype=torch.bool)
        pieces, traj, packed = blocks.forward_sequence(full, valid)
        self.assertEqual(len(pieces), 16)
        self.assertTrue(all(p.shape[-1] == 16 for p in pieces))
        self.assertEqual(traj.shape, (2, 256))
        self.assertEqual(packed.shape, (2, 128))

    def test_interaction_forward_sequence(self) -> None:
        widths = (12,) + (8,) * 15
        blocks = InteractionBlocks(
            16,
            8,
            widths,
            synergy_seq_mode="xattn",
            synergy_seq_max_len=6,
            seq_readout_mode="last",
        )
        full, valid = _full(d=16)
        pieces, traj, packed = blocks.forward_sequence(full, valid)
        self.assertEqual(len(pieces), 16)
        self.assertEqual(traj.shape, (2, sum(widths)))
        self.assertEqual(packed.shape, (2, 64))

    def test_readout_modes(self) -> None:
        states = torch.randn(2, 6, 8)
        valid = torch.ones(2, 6, dtype=torch.bool)
        for mode in ("last", "mean", "attn", "lastk_mean"):
            pool = SequenceReadout(8, mode=mode, readout_k=3)
            out = pool(states, valid)
            self.assertEqual(out.shape, (2, 8), msg=mode)

    def test_surd_gates(self) -> None:
        widths = (12,) + (8,) * 15
        pieces = [torch.randn(3, w) for w in widths]
        none = SurdBlockGate(widths, mode="none")
        self.assertEqual(len(none(pieces)), 16)
        learn = SurdBlockGate(widths, mode="learnable")
        gated = learn(pieces)
        self.assertEqual(gated[0].shape, (3, 12))
        pred = SurdBlockGate(widths, mode="pred_surd", base_width=12)
        gated2 = pred(pieces)
        self.assertEqual(gated2[5].shape, (3, 8))

    def test_autogen_recipes(self) -> None:
        from scripts.beijing_climb_autogen import SEQ_SYNERGY_PURE_RECIPES, SEQ_SYNERGY_RECIPES

        self.assertGreaterEqual(len(SEQ_SYNERGY_RECIPES), 6)
        tags = {t for t, _ in SEQ_SYNERGY_RECIPES}
        self.assertIn("seqsyn-xattn-sum-v1", tags)
        self.assertIn("seqsyn-xattn-predsurd-v1", tags)
        pure_tags = {t for t, _ in SEQ_SYNERGY_PURE_RECIPES}
        self.assertIn("seqsyn-pure-sum-v3", pure_tags)
        self.assertGreaterEqual(len(SEQ_SYNERGY_PURE_RECIPES), 10)
        # Skeleton contract on every pure recipe.
        for _, ov in SEQ_SYNERGY_PURE_RECIPES:
            self.assertEqual(ov.get("synergy_seq_pure"), "true")
            self.assertEqual(ov.get("synergy_seq_max_len"), "32")
            self.assertEqual(ov.get("encoder_readout_mode"), "mean")
            self.assertEqual(ov.get("interaction_dim"), "16")
            self.assertEqual(ov.get("history_width_profile"), "uniform16")


if __name__ == "__main__":
    unittest.main()
