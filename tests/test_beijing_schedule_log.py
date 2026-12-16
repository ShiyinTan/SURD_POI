"""Beijing schedule_log.csv: lock-safe queue/start/end timeline."""

from __future__ import annotations

import csv
import tempfile
import threading
import unittest
from pathlib import Path

from scripts import beijing_schedule_log as slog


class BeijingScheduleLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.path = self.root / "schedule_log.csv"
        self.climb = self.root / "climb_history.csv"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _rows(self) -> list[dict[str, str]]:
        with self.path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def test_column_order_and_lifecycle(self) -> None:
        slog.mark_queued(
            ["alpha-seed-3"],
            path=self.path,
            when="2026-12-11T04:00:00+09:00",
            schedule_pid=111,
        )
        rows = self._rows()
        self.assertEqual(list(rows[0].keys())[:4], ["setting", "schedule", "start", "end"])
        self.assertEqual(list(rows[0].keys())[-2:], ["schedule_pid", "setting_pid"])
        self.assertEqual(rows[0]["setting"], "alpha-seed-3")
        self.assertEqual(rows[0]["schedule"], "2026-12-11T04:00:00+09:00")
        self.assertEqual(rows[0]["start"], "")
        self.assertEqual(rows[0]["end"], "")
        self.assertEqual(rows[0]["status"], "queued")
        self.assertTrue((self.root / "tmp").is_dir())
        self.assertEqual(list(self.root.glob("schedule_log.csv.*.tmp")), [])
        self.assertEqual(rows[0]["seed"], "3")
        self.assertEqual(rows[0]["schedule_pid"], "111")
        self.assertEqual(rows[0]["setting_pid"], "")

        slog.mark_started(
            "alpha-seed-3",
            gpu=2,
            path=self.path,
            when="2026-12-11T04:01:00+09:00",
            setting_pid=222,
        )
        row = self._rows()[0]
        self.assertEqual(row["start"], "2026-12-11T04:01:00+09:00")
        self.assertEqual(row["gpu"], "2")
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["end"], "")
        self.assertEqual(row["setting_pid"], "222")
        self.assertEqual(row["schedule_pid"], "111")

        slog.mark_ended("alpha-seed-3", status="done", path=self.path, when="2026-12-11T04:02:00+09:00")
        row = self._rows()[0]
        self.assertEqual(row["end"], "2026-12-11T04:02:00+09:00")
        self.assertEqual(row["status"], "done")
        # start / pids must not be cleared
        self.assertEqual(row["start"], "2026-12-11T04:01:00+09:00")
        self.assertEqual(row["setting_pid"], "222")

    def test_migrate_old_header_adds_pid_columns(self) -> None:
        self.path.write_text(
            "setting,schedule,start,end,gpu,status,seed\n"
            "legacy,2026-12-11T04:00:00+09:00,,,0,queued,0\n",
            encoding="utf-8",
        )
        slog.mark_queued(["legacy"], path=self.path, schedule_pid=999)
        row = self._rows()[0]
        self.assertIn("schedule_pid", row)
        self.assertIn("setting_pid", row)
        self.assertEqual(row["schedule_pid"], "999")
        self.assertEqual(row["setting_pid"], "")
        self.assertEqual(row["schedule"], "2026-12-11T04:00:00+09:00")

    def test_reconcile_orphans_dead_setting_pid(self) -> None:
        slog.mark_queued(["deadpid"], path=self.path, when="2026-12-11T04:00:00+09:00", schedule_pid=1)
        slog.mark_started(
            "deadpid",
            gpu=0,
            path=self.path,
            when="2026-12-11T04:01:00+09:00",
            setting_pid=99999999,  # almost surely not alive
        )
        aborted = slog.reconcile_orphans(["deadpid"], path=self.path, when="2026-12-11T04:10:00+09:00")
        self.assertEqual(aborted, ["deadpid"])
        self.assertEqual(self._rows()[0]["status"], "aborted")

    def test_start_idempotent(self) -> None:
        slog.mark_queued(["x"], path=self.path, when="2026-12-11T04:00:00+09:00")
        slog.mark_started("x", gpu=0, path=self.path, when="2026-12-11T04:01:00+09:00")
        slog.mark_started("x", gpu=1, path=self.path, when="2026-12-11T04:05:00+09:00")
        row = self._rows()[0]
        self.assertEqual(row["start"], "2026-12-11T04:01:00+09:00")
        self.assertEqual(row["gpu"], "1")  # gpu may refresh
        self.assertEqual(row["status"], "running")

    def test_reconcile_orphans(self) -> None:
        slog.mark_queued(["live", "dead"], path=self.path, when="2026-12-11T04:00:00+09:00")
        slog.mark_started("live", gpu=0, path=self.path, when="2026-12-11T04:01:00+09:00")
        slog.mark_started("dead", gpu=1, path=self.path, when="2026-12-11T04:01:30+09:00")
        aborted = slog.reconcile_orphans(["live"], path=self.path, when="2026-12-11T04:10:00+09:00")
        self.assertEqual(aborted, ["dead"])
        by = {r["setting"]: r for r in self._rows()}
        self.assertEqual(by["live"]["status"], "running")
        self.assertEqual(by["dead"]["status"], "aborted")
        self.assertEqual(by["dead"]["end"], "2026-12-11T04:10:00+09:00")

    def test_backfill_climb_history_leaves_missing_times_blank(self) -> None:
        self.climb.write_text(
            "timestamp,setting,status,protocol,gpu\n"
            "2026-12-10T12:00:00+09:00,hist-ok,ok,sthgcn,3\n"
            "2026-12-10T13:00:00+09:00,hist-err,error,sthgcn,1\n",
            encoding="utf-8",
        )
        n = slog.backfill_from_climb_history(self.climb, path=self.path)
        self.assertEqual(n, 2)
        by = {r["setting"]: r for r in self._rows()}
        self.assertEqual(by["hist-ok"]["schedule"], "")
        self.assertEqual(by["hist-ok"]["start"], "")
        self.assertEqual(by["hist-ok"]["end"], "2026-12-10T12:00:00+09:00")
        self.assertEqual(by["hist-ok"]["status"], "done")
        self.assertEqual(by["hist-err"]["status"], "failed")

    def test_sync_queue_and_running(self) -> None:
        out = slog.sync_queue_and_running(
            ["q1", "q2"],
            {"run1": 2},
            path=self.path,
        )
        self.assertGreaterEqual(out["queued"], 2)
        by = {r["setting"]: r for r in self._rows()}
        self.assertEqual(by["q1"]["status"], "queued")
        self.assertEqual(by["run1"]["status"], "running")
        self.assertEqual(by["run1"]["gpu"], "2")
        self.assertTrue(by["run1"]["start"])

    def test_concurrent_writers_do_not_corrupt(self) -> None:
        errors: list[BaseException] = []

        def worker(i: int) -> None:
            try:
                for j in range(20):
                    name = f"s-{i}-{j}"
                    slog.mark_queued([name], path=self.path, when=f"2026-12-11T04:00:{j:02d}+09:00")
                    slog.mark_started(name, gpu=i % 4, path=self.path)
                    slog.mark_ended(name, status="done", path=self.path)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        rows = self._rows()
        self.assertEqual(list(rows[0].keys())[:4], ["setting", "schedule", "start", "end"])
        self.assertEqual(len(rows), 80)
        # all done with times filled
        for r in rows:
            self.assertEqual(r["status"], "done")
            self.assertTrue(r["schedule"])
            self.assertTrue(r["start"])
            self.assertTrue(r["end"])

    def test_done_not_requed(self) -> None:
        slog.mark_queued(["keep"], path=self.path, when="2026-12-11T04:00:00+09:00")
        slog.mark_started("keep", gpu=0, path=self.path, when="2026-12-11T04:01:00+09:00")
        slog.mark_ended("keep", status="done", path=self.path, when="2026-12-11T04:02:00+09:00")
        n = slog.mark_queued(["keep"], path=self.path, when="2026-12-11T05:00:00+09:00")
        self.assertEqual(n, 0)
        row = self._rows()[0]
        self.assertEqual(row["schedule"], "2026-12-11T04:00:00+09:00")
        self.assertEqual(row["status"], "done")


if __name__ == "__main__":
    unittest.main()
