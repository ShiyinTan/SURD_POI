"""t430u: SourceEncoder sequence readout modes (default = last-valid)."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from src.model.blocks import SourceEncoder


def _batch(batch=2, length=6, n_poi=20, n_cat=8):
    poi = torch.randint(1, n_poi, (batch, length))
    category = torch.randint(1, n_cat, (batch, length))
    time = torch.randn(batch, length, 6)
    # log_gap / gap_valid columns used by time_gap_pos
    time[..., 4] = torch.linspace(0.0, 2.0, length).unsqueeze(0).expand(batch, -1)
    time[..., 5] = 1.0
    loc = torch.randn(batch, length, 8)
    valid = torch.ones(batch, length, dtype=torch.bool)
    # Left-pad first two steps on row 1 (right-aligned history).
    valid[1, :2] = False
    return SimpleNamespace(poi=poi, category=category, time=time, loc=loc, valid=valid)


class EncoderReadoutTests(unittest.TestCase):
    def _enc(self, **kwargs):
        return SourceEncoder(
            n_poi=32,
            n_category=16,
            d_model=16,
            n_layers=1,
            n_heads=2,
            d_ff=32,
            max_history=50,
            **kwargs,
        )

    @torch.no_grad()
    def test_valid_positions_ignore_left_padding(self):
        enc = self._enc(readout_mode="mean", valid_positions=True).eval()
        batch = _batch()
        short = SimpleNamespace(**{k: v[1:, 2:] for k, v in vars(batch).items()})
        alone, together = enc(short), enc(batch)
        for key in ("P", "C", "T", "L"):
            torch.testing.assert_close(alone[key][0], together[key][1], atol=1e-5, rtol=1e-5)

    def test_default_last_matches_index(self) -> None:
        enc = self._enc(readout_mode="last")
        batch = _batch()
        hidden, full = enc(batch, return_states=True)
        rows = torch.arange(batch.poi.shape[0])
        # last valid index: max position where valid
        idx = torch.where(
            batch.valid,
            torch.arange(batch.valid.shape[1]).unsqueeze(0),
            torch.full_like(batch.valid, -1, dtype=torch.long),
        ).max(dim=1).values
        for name in ("P", "C", "T", "L"):
            self.assertEqual(hidden[name].shape, (2, 16))
            self.assertTrue(torch.allclose(hidden[name], full[name][rows, idx]))

    def test_mean_and_attn_shapes(self) -> None:
        batch = _batch()
        for mode in ("mean", "attn", "multi", "lastk_mean", "lastk_attn"):
            enc = self._enc(readout_mode=mode, readout_k=3)
            hidden = enc(batch)
            for name in ("P", "C", "T", "L"):
                self.assertEqual(hidden[name].shape, (2, 16), msg=mode)

    def test_time_gap_pos_zero_init_matches_off(self) -> None:
        torch.manual_seed(0)
        batch = _batch()
        enc_off = self._enc(readout_mode="last", time_gap_pos=False)
        enc_on = self._enc(readout_mode="last", time_gap_pos=True)
        # Copy shared weights so only gap_pos differs (zero → identical).
        enc_on.load_state_dict(enc_off.state_dict(), strict=False)
        with torch.no_grad():
            for p in enc_on.gap_pos.parameters():
                p.zero_()
        h_off = enc_off(batch)
        h_on = enc_on(batch)
        for name in ("P", "C", "T", "L"):
            self.assertTrue(torch.allclose(h_off[name], h_on[name], atol=1e-5))

    def test_unknown_mode_raises(self) -> None:
        enc = self._enc(readout_mode="bogus")
        with self.assertRaises(ValueError):
            enc(_batch())

    def test_autogen_recipes(self) -> None:
        from scripts.beijing_climb_autogen import SEQ_READOUT_RECIPES

        self.assertGreaterEqual(len(SEQ_READOUT_RECIPES), 5)
        tags = {t for t, _ in SEQ_READOUT_RECIPES}
        self.assertIn("seqread-mean-v1", tags)
        self.assertIn("seqread-attn-v1", tags)
        self.assertIn("seqread-multi-v1", tags)
        self.assertIn("seqread-lastk8-attn-v1", tags)
        self.assertIn("seqread-timegap-pos-v1", tags)


if __name__ == "__main__":
    unittest.main()
