"""Dry-run / simulation tests for the meta-scheduler (no real training)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import meta_scheduler_lib as lib


def _write_cfg(root: Path, body: str) -> Path:
    path = root / "configs" / "meta_scheduler.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(body, encoding="utf-8")
    return path


class MetaConfigTests(unittest.TestCase):
    def test_default_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_cfg(
                root,
                """
enabled: false
driver: budgets
mode: weighted
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 2
    priority: 10
    gpus: [0, 1, 2, 3]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0, 1, 2, 3]
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            self.assertFalse(cfg.enabled)
            self.assertEqual(cfg.mode, "weighted")
            self.assertEqual(len(cfg.datasets), 2)
            self.assertEqual(cfg.datasets[0].weight, 2)


class AllocateBudgetTests(unittest.TestCase):
    def _setup_queues(self, root: Path) -> None:
        for city, q in (
            ("tokyo", ["t1", "t2", "t3", "t4"]),
            ("beijing", ["b1", "b2"]),
        ):
            d = root / "results" / city
            d.mkdir(parents=True)
            (d / "queue_scheduler_state.json").write_text(
                json.dumps({"queue": q}), encoding="utf-8"
            )

    def test_sequential_prefers_higher_priority_pending(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._setup_queues(root)
            cfg_path = _write_cfg(
                root,
                """
enabled: true
mode: sequential
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 1
    priority: 10
    gpus: [0, 1]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
    honor_stop_autogen: true
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0, 1]
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
    honor_stop_autogen: true
""",
            )
            cfg = lib.load_config(cfg_path)
            with mock.patch.object(lib, "global_gpu_job_counts", return_value={0: 0, 1: 0}):
                with mock.patch.object(lib, "running_by_city", return_value={}):
                    with mock.patch.object(lib, "import_scheduler", return_value=None):
                        budget = lib.allocate_budgets(cfg, root=root, gpu_counts={0: 0, 1: 0}, running_cities={})
            self.assertTrue(budget["datasets"]["tokyo"]["pending"])
            self.assertGreater(budget["datasets"]["tokyo"]["launch_slots"], 0)
            self.assertEqual(budget["datasets"]["beijing"]["launch_slots"], 0)

    def test_weighted_2_to_1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._setup_queues(root)
            cfg_path = _write_cfg(
                root,
                """
enabled: true
mode: weighted
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 2
    priority: 10
    gpus: [0, 1]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0, 1]
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            budget = lib.allocate_budgets(
                cfg, root=root, gpu_counts={0: 0, 1: 0}, running_cities={}
            )
            # 2 GPUs * 3 seats = 12; weight 2:1 => ~8 tokyo / ~4 beijing
            t = budget["datasets"]["tokyo"]["launch_slots"]
            b = budget["datasets"]["beijing"]["launch_slots"]
            self.assertEqual(t + b, 6)  # 2 GPUs * 3
            self.assertGreaterEqual(t, b)
            self.assertEqual(t, 4)
            self.assertEqual(b, 2)

    def test_partitioned_gpus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._setup_queues(root)
            cfg_path = _write_cfg(
                root,
                """
enabled: true
mode: partitioned
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 1
    priority: 10
    gpus: [0, 1]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
  - name: beijing
    weight: 1
    priority: 20
    gpus: [2, 3]
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            budget = lib.allocate_budgets(
                cfg,
                root=root,
                gpu_counts={0: 0, 1: 0, 2: 0, 3: 0},
                running_cities={},
            )
            self.assertEqual(sorted(budget["datasets"]["tokyo"]["allowed_gpus"]), [0, 1])
            self.assertEqual(sorted(budget["datasets"]["beijing"]["allowed_gpus"]), [2, 3])
            self.assertEqual(budget["datasets"]["tokyo"]["launch_slots"], 6)
            self.assertEqual(budget["datasets"]["beijing"]["launch_slots"], 6)

    def test_queue_stop_skips_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._setup_queues(root)
            (root / "results" / "beijing" / "QUEUE_STOP").write_text("", encoding="utf-8")
            cfg_path = _write_cfg(
                root,
                """
enabled: true
mode: weighted
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 1
    priority: 10
    gpus: [0]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0]
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            budget = lib.allocate_budgets(
                cfg, root=root, gpu_counts={0: 0}, running_cities={}
            )
            self.assertEqual(budget["datasets"]["beijing"]["launch_slots"], 0)
            self.assertTrue(budget["datasets"]["beijing"]["stopped"])
            self.assertEqual(budget["datasets"]["tokyo"]["launch_slots"], 3)

    def test_idle_backfill_when_one_queue_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # tokyo empty + STOP_AUTOGEN => not pending; beijing has work
            td = root / "results" / "tokyo"
            td.mkdir(parents=True)
            (td / "queue_scheduler_state.json").write_text(
                json.dumps({"queue": []}), encoding="utf-8"
            )
            (td / "STOP_AUTOGEN").write_text("", encoding="utf-8")
            bd = root / "results" / "beijing"
            bd.mkdir(parents=True)
            (bd / "queue_scheduler_state.json").write_text(
                json.dumps({"queue": ["b1", "b2", "b3"]}), encoding="utf-8"
            )
            cfg_path = _write_cfg(
                root,
                """
enabled: true
mode: weighted
max_per_gpu: 3
datasets:
  - name: tokyo
    weight: 2
    priority: 10
    gpus: [0, 1]
    stop_file: results/tokyo/QUEUE_STOP
    stop_autogen_file: results/tokyo/STOP_AUTOGEN
    state_file: results/tokyo/queue_scheduler_state.json
    honor_stop_autogen: true
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0, 1]
    stop_file: results/beijing/QUEUE_STOP
    stop_autogen_file: results/beijing/STOP_AUTOGEN
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            with mock.patch.object(lib, "import_scheduler", return_value=None):
                budget = lib.allocate_budgets(
                    cfg, root=root, gpu_counts={0: 0, 1: 0}, running_cities={}
                )
            self.assertEqual(budget["datasets"]["tokyo"]["launch_slots"], 0)
            self.assertEqual(budget["datasets"]["beijing"]["launch_slots"], 6)

    def test_city_may_launch_passthrough_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_cfg(
                root,
                """
enabled: false
mode: partitioned
datasets:
  - name: tokyo
    gpus: [0]
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
""",
            )
            with mock.patch.object(lib, "DEFAULT_CONFIG", cfg_path):
                with mock.patch.object(lib, "ROOT", root):
                    self.assertTrue(lib.city_may_launch("tokyo", 0, root=root))
                    self.assertTrue(lib.city_may_launch("tokyo", 3, root=root))


class DryRunLaunchTests(unittest.TestCase):
    def test_dry_run_tick_does_not_spawn(self) -> None:
        from scripts import meta_scheduler as ms

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for city, q in (("tokyo", ["t1"]), ("beijing", ["b1"])):
                d = root / "results" / city
                d.mkdir(parents=True)
                (d / "queue_scheduler_state.json").write_text(
                    json.dumps({"queue": q}), encoding="utf-8"
                )
            cfg_path = _write_cfg(
                root,
                """
enabled: true
driver: launch
mode: weighted
max_per_gpu: 3
override_city_schedulers: true
budget_path: results/meta_scheduler_budget.json
datasets:
  - name: tokyo
    weight: 1
    priority: 10
    gpus: [0]
    scheduler: scripts.tokyo_queue_scheduler
    stop_file: results/tokyo/QUEUE_STOP
    state_file: results/tokyo/queue_scheduler_state.json
  - name: beijing
    weight: 1
    priority: 20
    gpus: [0]
    scheduler: scripts.missing_scheduler
    stop_file: results/beijing/QUEUE_STOP
    state_file: results/beijing/queue_scheduler_state.json
""",
            )
            cfg = lib.load_config(cfg_path)
            with mock.patch.object(ms, "ROOT", root), mock.patch.object(lib, "ROOT", root):
                with mock.patch.object(lib, "city_scheduler_pids", return_value={}):
                    with mock.patch.object(
                        lib, "global_gpu_job_counts", return_value={0: 0}
                    ):
                        with mock.patch.object(lib, "running_by_city", return_value={}):
                            with mock.patch.object(ms, "_launch") as launch:
                                launch.return_value = -1
                                budget = ms.tick(cfg, dry_run=True)
                                self.assertTrue(launch.called)
                                for call in launch.call_args_list:
                                    self.assertTrue(call.kwargs.get("dry_run") or call.args)
            self.assertIn("tokyo", budget["datasets"])


if __name__ == "__main__":
    unittest.main()
