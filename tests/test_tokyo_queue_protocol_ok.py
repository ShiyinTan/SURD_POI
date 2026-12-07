"""protocol_ok must honor climb_history when run.json is missing."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class ProtocolOkHistoryTests(unittest.TestCase):
    def test_climb_history_ok_without_run_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results" / "tokyo"
            results.mkdir(parents=True)
            (results / "climb_history.csv").write_text(
                "setting,status,protocol\n"
                "p14-demo,ok,sthgcn\n"
                "p14-old,ok,legacy\n"
                "p14-fail,error,sthgcn\n",
                encoding="utf-8",
            )
            # Ensure a clean import against this fake ROOT.
            sys.modules.pop("scripts.tokyo_queue_scheduler", None)
            import scripts.tokyo_queue_scheduler as sched

            importlib.reload(sched)
            with mock.patch.object(sched, "ROOT", root), mock.patch.object(
                sched, "RESULTS", results
            ), mock.patch.object(sched, "CLIMB_HISTORY", results / "climb_history.csv"):
                sched._CLIMB_OK_CACHE = None
                sched._CLIMB_OK_MTIME = None
                self.assertTrue(sched.protocol_ok("p14-demo"))
                self.assertFalse(sched.protocol_ok("p14-old"))
                self.assertFalse(sched.protocol_ok("p14-fail"))
                self.assertFalse(sched.protocol_ok("p14-missing"))


if __name__ == "__main__":
    unittest.main()
