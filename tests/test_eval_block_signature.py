"""Final-eval block_signature must honor history_width_profile (t483u)."""

from __future__ import annotations

import unittest

from src.model.blocks import (
    BEIJING_SOTA_HISTORY_WIDTHS,
    UNIFORM16_HISTORY_WIDTHS,
    block_signature,
    history_widths,
    resolve_history_widths,
)


class EvalBlockSignatureTests(unittest.TestCase):
    def test_profile_wins_over_conflicting_history_widths(self) -> None:
        # Pure-xattn overlays pin uniform16 but inherit sota-shaped history_widths
        # from the knn parent yaml. Train uses resolve_history_widths (profile wins);
        # final evaluate must do the same or best.pt fails to load.
        cfg = {
            "history_width_profile": "uniform16",
            "history_widths": list(BEIJING_SOTA_HISTORY_WIDTHS),
            "user_dim": 32,
            "output_dim": int(sum(UNIFORM16_HISTORY_WIDTHS) + 32),
        }
        trained = block_signature(resolve_history_widths(cfg), int(cfg["user_dim"]))
        legacy = block_signature(history_widths(cfg.get("history_widths")), int(cfg["user_dim"]))
        self.assertNotEqual(trained, legacy)
        self.assertEqual(
            trained,
            block_signature(UNIFORM16_HISTORY_WIDTHS, 32),
        )


if __name__ == "__main__":
    unittest.main()
