"""t444u: xattn climb_history sidecar helpers (no torch)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.run_all import (
    CLIMB_HISTORY_COLUMNS,
    is_xattn_pure_climb_setting,
    is_xattn_series_setting,
    sync_xattn_climb_history_from_main,
)


class XattnClimbHistoryTests(unittest.TestCase):
    def test_pure_climb_gate_includes_magbal_names(self) -> None:
        # Torch-free gate only; magbal kv content is exercised on lab / integration.
        self.assertTrue(is_xattn_pure_climb_setting("bjt-xattn-pure-magbal-v1"))
        self.assertTrue(is_xattn_pure_climb_setting("bjt-xattn-pure-nomagbal-v1"))
        self.assertTrue(is_xattn_pure_climb_setting("bjt-xattn-pure-magbal-surdmoe-v1"))
        self.assertTrue(
            is_xattn_pure_climb_setting("bjt-xattn-pure-magbal-surdmoe-rankfuse-v1")
        )
        self.assertTrue(is_xattn_pure_climb_setting("bjt-xattn-pure-base-v1"))
        self.assertTrue(is_xattn_pure_climb_setting("bjt-m-xattnpuremagbalv1-xov-h4-v1"))
        self.assertFalse(is_xattn_pure_climb_setting("bjt-m-foo-seqsyn-xattn-sum-v1"))

    def test_name_rules(self) -> None:
        self.assertTrue(is_xattn_series_setting("bjt-m-foo-seqsyn-xattn-sum-v1"))
        self.assertTrue(is_xattn_series_setting("bjt-xattn-pure-base-v1"))
        self.assertTrue(is_xattn_series_setting("bjt-xattn-pure-magbal-v1"))
        self.assertTrue(is_xattn_series_setting("bjt-xattn-pure-nomagbal-v1"))
        self.assertTrue(is_xattn_series_setting("bjt-m-xattnpuremagbalv1-xov-postffn-v1"))
        self.assertFalse(is_xattn_series_setting("bjt-m-foo-seqread-mean-v1"))
        self.assertFalse(is_xattn_series_setting("bjt-1p0em5-lr-0p0028"))

    def test_config_rules(self) -> None:
        self.assertTrue(
            is_xattn_series_setting("bjt-custom", {"synergy_seq_mode": "xattn"})
        )
        self.assertTrue(
            is_xattn_series_setting("bjt-custom", {"synergy_seq_pure": "true"})
        )
        self.assertFalse(
            is_xattn_series_setting("bjt-custom", {"synergy_seq_mode": "off"})
        )

    def test_sync_copies_without_touching_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            main = root / "climb_history.csv"
            cols = list(CLIMB_HISTORY_COLUMNS)
            rows = [
                {c: "" for c in cols}
                | {
                    "timestamp": "2026-12-11T10:00:00+09:00",
                    "setting": "bjt-m-foo-seqsyn-xattn-sum-v1",
                    "status": "ok",
                    "test_acc@1": "0.40",
                },
                {c: "" for c in cols}
                | {
                    "timestamp": "2026-12-11T11:00:00+09:00",
                    "setting": "bjt-1p0em5-lr-0p0028",
                    "status": "ok",
                    "test_acc@1": "0.44",
                },
                {c: "" for c in cols}
                | {
                    "timestamp": "2026-12-11T12:00:00+09:00",
                    "setting": "bjt-xattn-pure-base-v1",
                    "status": "ok",
                    "test_acc@1": "0.41",
                    "config": "{'synergy_seq_mode': 'xattn'}",
                },
            ]
            with main.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow(r)
            before = main.read_text(encoding="utf-8")
            info = sync_xattn_climb_history_from_main(root)
            after = main.read_text(encoding="utf-8")
            self.assertEqual(before, after)
            self.assertEqual(info["copied"], 2)
            xattn = root / "climb_history_xattn.csv"
            self.assertTrue(xattn.is_file())
            with xattn.open(encoding="utf-8") as xf:
                got = list(csv.DictReader(xf))
            names = {r["setting"] for r in got}
            self.assertEqual(
                names,
                {"bjt-m-foo-seqsyn-xattn-sum-v1", "bjt-xattn-pure-base-v1"},
            )


if __name__ == "__main__":
    unittest.main()
