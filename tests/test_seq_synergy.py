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
    valid = torch.ones(batch, length, dtype=torch.bool)
    valid[1, -2:] = False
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

    def test_xattn_zero_init_near_prod(self) -> None:
        torch.manual_seed(0)
        low = {s: torch.randn(2, 5, 8) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 5, dtype=torch.bool)
        prod = low["P"] * low["C"]
        layer = SeqSynergyCrossAttn(8, n_heads=2, kv_mode="sum", mix_prod=True, prod_gate_init=-20.0)
        out = layer(low, "PC", valid, prod)
        self.assertEqual(out.shape, prod.shape)
        self.assertTrue(torch.allclose(out, prod, atol=1e-5))

    def test_concat_kv_shape(self) -> None:
        low = {s: torch.randn(2, 5, 8) for s in ("P", "C", "T", "L")}
        valid = torch.ones(2, 5, dtype=torch.bool)
        prod = low["P"] * low["C"] * low["T"]
        layer = SeqSynergyCrossAttn(8, n_heads=2, kv_mode="concat", mix_prod=False)
        out = layer(low, "PCT", valid, prod)
        self.assertEqual(out.shape, (2, 5, 8))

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
        from scripts.beijing_climb_autogen import SEQ_SYNERGY_RECIPES

        self.assertGreaterEqual(len(SEQ_SYNERGY_RECIPES), 6)
        tags = {t for t, _ in SEQ_SYNERGY_RECIPES}
        self.assertIn("seqsyn-xattn-sum-v1", tags)
        self.assertIn("seqsyn-xattn-predsurd-v1", tags)


if __name__ == "__main__":
    unittest.main()
