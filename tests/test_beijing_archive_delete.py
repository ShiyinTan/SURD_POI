"""Beijing scheduler: archive to climb_history then delete whole setting dir."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class BeijingArchiveDeleteTests(unittest.TestCase):
    def _load(self, root: Path, results: Path):
        sys.modules.pop("scripts.beijing_queue_scheduler", None)
        import scripts.beijing_queue_scheduler as sched

        importlib.reload(sched)
        patches = [
            mock.patch.object(sched, "ROOT", root),
            mock.patch.object(sched, "RESULTS", results),
            mock.patch.object(sched, "CLIMB_HISTORY", results / "climb_history.csv"),
            mock.patch.object(sched, "PROGRESS_MD", results / "climb_progress.md"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        sched._CLIMB_OK_CACHE = None
        sched._CLIMB_OK_MTIME = None
        sched._CLIMB_DONE_CACHE = None
        sched._CLIMB_DONE_MTIME = None
        return sched

    def test_protocol_ok_honors_history_error_without_run_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results" / "beijing"
            results.mkdir(parents=True)
            (results / "climb_history.csv").write_text(
                "setting,status,protocol\n"
                "demo-ok,ok,sthgcn\n"
                "demo-err,error,sthgcn\n",
                encoding="utf-8",
            )
            sched = self._load(root, results)
            self.assertTrue(sched.protocol_ok("demo-ok"))
            self.assertTrue(sched.protocol_ok("demo-err"))
            self.assertFalse(sched.protocol_ok("missing"))

    def test_archive_and_delete_writes_history_then_rmtree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results" / "beijing"
            setting_dir = results / "tt-demo"
            setting_dir.mkdir(parents=True)
            (setting_dir / "prepared").mkdir()
            (setting_dir / "run.json").write_text(
                json.dumps(
                    {
                        "city": "beijing",
                        "setting": "tt-demo",
                        "status": "ok",
                        "protocol": "sthgcn",
                        "finished_at_tokyo": "2026-12-11T04:00:00+09:00",
                        "test": {"metrics": {"recall@1": 0.4, "recall@5": 0.5, "ndcg@5": 0.45}},
                    }
                ),
                encoding="utf-8",
            )
            sched = self._load(root, results)
            removed = sched.archive_and_delete_setting("tt-demo")
            self.assertTrue(removed)
            self.assertFalse(setting_dir.exists())
            self.assertTrue((results / "climb_history.csv").is_file())
            text = (results / "climb_history.csv").read_text(encoding="utf-8")
            self.assertIn("tt-demo", text)
            self.assertTrue(sched.protocol_ok("tt-demo"))

    def test_cleanup_skips_live_settings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results" / "beijing"
            live_dir = results / "live-run"
            live_dir.mkdir(parents=True)
            (live_dir / "run.json").write_text(
                json.dumps({"setting": "live-run", "status": "ok", "protocol": "sthgcn"}),
                encoding="utf-8",
            )
            sched = self._load(root, results)
            with mock.patch.object(sched, "running_settings", return_value={"live-run": 0}):
                n = sched.cleanup_finished_run_artifacts(limit=10)
            self.assertEqual(n, 0)
            self.assertTrue(live_dir.exists())


if __name__ == "__main__":
    unittest.main()
