"""Unit tests for keep_ckpt_on_breakthrough helpers."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.run_all import (
    CLIMB_HISTORY_COLUMNS,
    climb_history_metric_bests,
    is_climb_metric_breakthrough,
    maybe_drop_non_breakthrough_ckpt,
)


class CkptBreakthroughTests(unittest.TestCase):
    def _write_history(self, root: Path, rows: list[dict]) -> None:
        path = root / "climb_history.csv"
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CLIMB_HISTORY_COLUMNS), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                full = {col: "" for col in CLIMB_HISTORY_COLUMNS}
                full.update(row)
                writer.writerow(full)

    def test_bests_and_breakthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_history(
                root,
                [
                    {
                        "setting": "a",
                        "status": "ok",
                        "protocol": "sthgcn",
                        "test_acc@1": "0.25",
                        "test_acc@5": "0.43",
                        "test_ndcg@5": "0.35",
                    },
                    {
                        "setting": "b",
                        "status": "ok",
                        "protocol": "legacy",
                        "test_acc@1": "0.99",
                        "test_acc@5": "0.99",
                        "test_ndcg@5": "0.99",
                    },
                ],
            )
            bests = climb_history_metric_bests(root, protocol="sthgcn")
            self.assertEqual(bests["acc@1"], 0.25)
            self.assertEqual(bests["acc@5"], 0.43)
            self.assertEqual(bests["ndcg@5"], 0.35)
            report = {
                "status": "ok",
                "test": {"metrics": {"recall@1": 0.26, "recall@5": 0.42, "ndcg@5": 0.34}},
            }
            self.assertTrue(is_climb_metric_breakthrough(report, bests))
            no = {
                "status": "ok",
                "test": {"metrics": {"recall@1": 0.24, "recall@5": 0.42, "ndcg@5": 0.34}},
            }
            self.assertFalse(is_climb_metric_breakthrough(no, bests))

    def test_drop_when_no_breakthrough(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "run" / "prepared"
            ckpt = prepared / "checkpoints" / "best.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"ckpt")
            bests = {"acc@1": 0.25, "acc@5": 0.43, "ndcg@5": 0.35}
            report = {
                "status": "ok",
                "setting": "x",
                "protocol": "sthgcn",
                "test": {"metrics": {"recall@1": 0.24, "recall@5": 0.42, "ndcg@5": 0.34}},
            }
            decision = maybe_drop_non_breakthrough_ckpt(
                prepared,
                {"keep_ckpt_on_breakthrough": True},
                report,
                root,
                prior_bests=bests,
            )
            self.assertFalse(decision["kept"])
            self.assertFalse(ckpt.exists())

    def test_flag_off_keeps_ckpt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepared = root / "run" / "prepared"
            ckpt = prepared / "checkpoints" / "best.pt"
            ckpt.parent.mkdir(parents=True)
            ckpt.write_bytes(b"ckpt")
            report = {"status": "ok", "test": {"metrics": {"recall@1": 0.01}}}
            decision = maybe_drop_non_breakthrough_ckpt(
                prepared, {"keep_ckpt_on_breakthrough": False}, report, root
            )
            self.assertTrue(decision["kept"])
            self.assertTrue(ckpt.exists())


if __name__ == "__main__":
    unittest.main()
