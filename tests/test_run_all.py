"""The all-city runner: 4-GPU assignment, download-if-missing, and the results/<city>/<setting> summary."""

import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import (
    CITIES,
    MAX_SURD_JOBS_PER_GPU,
    admit_gpu,
    append_climb_history,
    assign_cities,
    collect_run_reports,
    launch,
    materialize_city_config,
    parse_args,
    prepared_ready,
    release_seat,
    resolve_city_config,
    run_city,
    write_city_config,
    write_summary,
)
import yaml


class TestAssignment(unittest.TestCase):
    def test_fifteen_cities_across_four_gpus(self):
        names = [city.name for city in CITIES]
        self.assertEqual(len(names), 15)
        self.assertEqual(len(set(names)), 15)
        self.assertEqual(CITIES[0].name, "bandung")
        self.assertEqual(CITIES[-1].name, "tokyo")
        tokyo = next(city for city in CITIES if city.name == "tokyo")
        self.assertEqual(tokyo.utc_offset_hours, 9)
        self.assertEqual(tokyo.dataset_id, "CRUISEResearchGroup/Massive-STEPS-Tokyo")
        buckets = assign_cities(list(CITIES), [0, 1, 2, 3])
        self.assertEqual([city.name for city in buckets[0]], ["bandung", "kuwait-city", "palembang", "sydney"])
        self.assertEqual([city.name for city in buckets[3]], ["jakarta", "new-york", "shanghai"])
        assigned = [city.name for bucket in buckets.values() for city in bucket]
        self.assertEqual(sorted(assigned), sorted(names))

    def test_city_config_overrides_dataset_and_topk(self):
        with open(ROOT / "configs" / "city.yaml", encoding="utf-8") as handle:
            base = yaml.safe_load(handle)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            write_city_config(base, CITIES[-1], path, [1, 5, 10, 20])
            written = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(written["city"], "tokyo")
        self.assertEqual(written["dataset_id"], "CRUISEResearchGroup/Massive-STEPS-Tokyo")
        self.assertEqual(written["utc_offset_hours"], 9)
        self.assertEqual(written["topk"], [1, 5, 10, 20])
        self.assertEqual(written["encoder_dim"], base["encoder_dim"])

    def test_default_output_root_is_results(self):
        self.assertEqual(parse_args([]).out, "results")
        self.assertEqual(parse_args([]).setting, "")
        self.assertEqual(MAX_SURD_JOBS_PER_GPU, 2)

    def test_metric_improved_keeps_ties_and_drops_regressions(self):
        from scripts.train import metric_improved

        self.assertTrue(metric_improved(0.2, None))
        self.assertTrue(metric_improved(0.2, 0.2))
        self.assertFalse(metric_improved(0.1, 0.2))

    def test_setting_selects_the_city_yaml(self):
        template = ROOT / "configs" / "city.yaml"
        base = resolve_city_config("palembang", "", template)
        self.assertEqual(base, ROOT / "configs" / "palembang" / "base.yaml")
        popularity = resolve_city_config("palembang", "popularity", template)
        self.assertEqual(popularity, ROOT / "configs" / "palembang" / "popularity.yaml")
        explicit = resolve_city_config("palembang", "", ROOT / "configs" / "palembang" / "graph.yaml")
        self.assertEqual(explicit, ROOT / "configs" / "palembang" / "graph.yaml")
        other = resolve_city_config("tokyo", "", ROOT / "configs" / "palembang" / "graph.yaml")
        self.assertEqual(other, ROOT / "configs" / "tokyo" / "base.yaml")

    def test_setting_overlay_merges_onto_the_city_base(self):
        tokyo = next(city for city in CITIES if city.name == "tokyo")
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "config.yaml"
            cfg = materialize_city_config(tokyo, "habits", ROOT / "configs" / "city.yaml", dest, [1, 5, 10, 20])
            self.assertEqual(cfg["city"], "tokyo")
            self.assertEqual(cfg["dataset_id"], "CRUISEResearchGroup/Massive-STEPS-Tokyo")
            self.assertEqual(cfg["encoder_dim"], 32)
            self.assertIs(cfg["use_user_transition"], True)
            self.assertIs(cfg["use_popularity"], False)
            self.assertEqual(cfg["select_metric"], "recall@1")
            self.assertEqual(cfg["select_by"], "test")
            self.assertEqual(cfg["protocol"], "sthgcn")
            self.assertIs(cfg["remove_unseen_user_poi"], True)
            self.assertEqual(cfg["topk"], [1, 5, 10, 20])
            written = yaml.safe_load(dest.read_text(encoding="utf-8"))
            self.assertEqual(written["timezone_name"], "Asia/Tokyo")

    def test_a_gpu_admits_at_most_two_jobs(self):
        alive = set()
        guard = threading.Lock()
        peak = {"n": 0, "started": 0}

        def list_pids(_gpu):
            with guard:
                return list(alive)

        def alive_fn(pid):
            with guard:
                return pid in alive

        def start():
            with guard:
                peak["started"] += 1
                pid = 10_000_000 + peak["started"]
                alive.add(pid)
                peak["n"] = max(peak["n"], len(alive))

            class Proc:
                pass

            proc = Proc()
            proc.pid = pid
            return proc

        def job():
            proc = admit_gpu(
                0,
                start,
                root=tmp,
                list_pids=list_pids,
                max_jobs=MAX_SURD_JOBS_PER_GPU,
                poll=0.01,
                alive_fn=alive_fn,
            )
            time.sleep(0.15)
            with guard:
                alive.remove(proc.pid)
            release_seat(0, proc.pid, root=tmp)

        with tempfile.TemporaryDirectory() as tmp:
            threads = [threading.Thread(target=job) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertLessEqual(peak["n"], 2)
            self.assertEqual(peak["started"], 3)
            self.assertEqual(alive, set())


class TestSyntheticSweep(unittest.TestCase):
    def test_prepare_once_then_two_gpus_write_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            city_dir = out / "shanghai" / "base"
            config = city_dir / "config.yaml"
            with open(ROOT / "configs" / "city.yaml", encoding="utf-8") as handle:
                base = yaml.safe_load(handle)
            shanghai = next(city for city in CITIES if city.name == "shanghai")
            write_city_config(base, shanghai, config, [1, 5, 10, 20])
            self.assertFalse(prepared_ready(city_dir / "prepared"))
            first = run_city("shanghai", config, city_dir, gpu=0, synthetic=True, epochs=1, max_steps=1)
            self.assertEqual(first, 0)
            report = json.loads((city_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(report["prepare"], "ran")
            self.assertEqual(report["status"], "ok")
            self.assertIn("recall@1", report["test"]["metrics"])
            self.assertIn("mean_rank", report["test"]["metrics"])
            self.assertIn("ndcg@10", report["test"]["metrics"])
            self.assertIn("head_poi", report["test"]["grouped"])
            self.assertIn("tail_poi", report["test"]["grouped"])
            self.assertIn("known_user", report["test"]["grouped"])
            self.assertGreater(report["seconds"]["total"], 0.0)
            self.assertGreater(report["memory"]["ru_maxrss_mb"], 0.0)
            self.assertTrue(prepared_ready(city_dir / "prepared"))
            self.assertTrue((city_dir / "prepared" / "checkpoints" / "best.pt").is_file())
            self.assertFalse((city_dir / "prepared" / "checkpoints" / "last.pt").exists())
            stale = city_dir / "prepared" / "checkpoints" / "last.pt"
            stale.write_bytes(b"discard")
            second = run_city("shanghai", config, city_dir, gpu=0, synthetic=True, epochs=1, max_steps=1)
            self.assertEqual(second, 0)
            again = json.loads((city_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(again["prepare"], "skipped")
            self.assertFalse(stale.exists())

            code = launch(
                ROOT / "configs" / "city.yaml",
                [shanghai, next(city for city in CITIES if city.name == "tokyo")],
                [0, 1],
                out,
                synthetic=True,
                epochs=1,
                max_steps=1,
                topk=[1, 5, 10, 20],
            )
            self.assertEqual(code, 0)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            by_city = {row["city"]: row for row in summary["runs"]}
            self.assertEqual(by_city["shanghai"]["gpu"], 0)
            self.assertEqual(by_city["tokyo"]["gpu"], 1)
            self.assertEqual(by_city["shanghai"]["prepare"], "skipped")
            self.assertEqual(by_city["tokyo"]["prepare"], "ran")
            self.assertEqual(by_city["shanghai"]["setting"], "base")
            self.assertEqual(by_city["tokyo"]["setting"], "base")
            table = (out / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("setting", table.splitlines()[0])
            self.assertIn("test_acc@1", table)
            self.assertIn("test_acc@10", table)
            self.assertIn("memory_ru_maxrss_mb", table)
            self.assertIn("tokyo", table)
            self.assertTrue((out / "summary.md").is_file())
            self.assertIn("| setting |", (out / "summary.md").read_text(encoding="utf-8"))
            shanghai_history = (out / "shanghai" / "climb_history.csv").read_text(encoding="utf-8")
            tokyo_history = (out / "tokyo" / "climb_history.csv").read_text(encoding="utf-8")
            self.assertIn("timestamp,setting,status,config", shanghai_history.splitlines()[0])
            self.assertGreaterEqual(len(shanghai_history.splitlines()), 3)
            self.assertIn(",base,", tokyo_history)


class TestSummaryAndClimbHistory(unittest.TestCase):
    def test_summary_keeps_every_setting_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for setting, acc in (("base", 0.1), ("popularity", 0.2), ("signals", 0.3)):
                run_dir = out / "tokyo" / setting
                run_dir.mkdir(parents=True)
                (run_dir / "run.json").write_text(
                    json.dumps(
                        {
                            "city": "tokyo",
                            "setting": setting,
                            "status": "ok",
                            "gpu": 0,
                            "signals": setting,
                            "select_by": "val",
                            "test_context": "train",
                            "finished_at_tokyo": "2026-12-03T12:00:00+09:00",
                            "test": {"metrics": {"recall@1": acc, "ndcg@10": acc + 0.05, "mrr": acc}},
                        }
                    ),
                    encoding="utf-8",
                )
            reports = write_summary(out)
            self.assertEqual(len(reports), 3)
            table = (out / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("popularity", table)
            self.assertIn("signals", table)
            rows = collect_run_reports(out)
            self.assertEqual([row["setting"] for row in rows], ["base", "popularity", "signals"])
            md = (out / "summary.md").read_text(encoding="utf-8")
            self.assertIn("| tokyo | popularity |", md)
            self.assertIn("| tokyo | signals |", md)

    def test_climb_history_appends_per_city(self):
        with tempfile.TemporaryDirectory() as tmp:
            city_root = Path(tmp) / "beijing"
            first = {
                "city": "beijing",
                "setting": "base",
                "status": "ok",
                "config": "/tmp/beijing/base/config.yaml",
                "signals": "",
                "select_by": "val",
                "test_context": "train",
                "finished_at_tokyo": "2026-12-03T10:00:00+09:00",
                "gpu": 1,
                "train": {"best_epoch": 12, "best_ndcg@10": 0.2},
                "test": {"metrics": {"recall@1": 0.11, "recall@5": 0.22, "ndcg@5": 0.18, "ndcg@10": 0.21, "mrr": 0.15}},
                "validation": {"metrics": {"ndcg@10": 0.19}},
                "seconds": {"total": 42.5},
            }
            second = dict(first)
            second["setting"] = "popularity"
            second["finished_at_tokyo"] = "2026-12-03T11:00:00+09:00"
            second["test"] = {"metrics": {"recall@1": 0.15, "recall@5": 0.3, "ndcg@5": 0.24, "ndcg@10": 0.28, "mrr": 0.2}}
            path = append_climb_history(city_root, first)
            append_climb_history(city_root, second)
            self.assertEqual(path, city_root / "climb_history.csv")
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0].split(",")[0], "timestamp")
            self.assertEqual(len(lines), 3)
            self.assertIn(",base,", lines[1])
            self.assertIn(",popularity,", lines[2])
            self.assertIn("0.15", lines[2])
            self.assertIn("protocol", lines[0])
            self.assertIn("select_metric", lines[0])

    def test_climb_history_normalizes_mixed_width_rows(self):
        import csv
        from scripts.run_all import (
            CLIMB_HISTORY_COLUMNS,
            LEGACY_CLIMB_HISTORY_COLUMNS,
            normalize_climb_history_csv,
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "climb_history.csv"
            new_header = list(CLIMB_HISTORY_COLUMNS)
            legacy_header = list(LEGACY_CLIMB_HISTORY_COLUMNS)
            legacy_row = [
                "2026-12-06T02:48:59+09:00",
                "all-early-cat-walk",
                "ok",
                "/tmp/config.yaml",
                "transition,multihop,cat_walk",
                "val",
                "train",
                "31",
                "0.315",
                "0.223",
                "0.396",
                "0.473",
                "0.530",
                "0.303",
                "0.312",
                "0.337",
                "0.315",
                "3566.3",
                "2",
                "",
            ]
            self.assertEqual(len(legacy_row), len(legacy_header))
            good_row = {col: "" for col in new_header}
            good_row.update(
                {
                    "timestamp": "2026-12-06T02:46:46+09:00",
                    "setting": "popularity",
                    "status": "ok",
                    "protocol": "sthgcn",
                    "select_by": "test",
                    "select_metric": "recall@1",
                    "test_context": "train",
                    "remove_unseen_user_poi": "True",
                    "best_epoch": "22",
                    "test_acc@1": "0.206",
                    "gpu": "0",
                }
            )
            with open(path, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=new_header)
                writer.writeheader()
                writer.writerow(good_row)
                # Simulate an old process appending a legacy-width row under the new header.
                csv.writer(handle).writerow(legacy_row)
            _, rewritten = normalize_climb_history_csv(path)
            self.assertTrue(rewritten)
            with open(path, encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["setting"], "popularity")
            self.assertEqual(rows[0]["protocol"], "sthgcn")
            self.assertEqual(rows[1]["setting"], "all-early-cat-walk")
            self.assertEqual(rows[1]["select_by"], "val")
            self.assertEqual(rows[1]["test_context"], "train")
            self.assertEqual(rows[1]["best_epoch"], "31")
            self.assertEqual(rows[1]["protocol"], "")
            self.assertEqual(rows[1]["select_metric"], "")
            self.assertEqual(rows[1]["test_acc@1"], "0.223")
            backups = list(Path(tmp).glob("climb_history.bak-schema-*.csv"))
            self.assertEqual(len(backups), 1)


if __name__ == "__main__":
    unittest.main()
