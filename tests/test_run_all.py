"""The all-city runner: 4-GPU assignment, download-if-missing, and the results/<city> summary."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import CITIES, assign_cities, chosen_hf_cache, launch, parse_args, prepared_ready, run_city, write_city_config
from src.data.massive_steps import configure_hf_cache, hf_cache_env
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

    def test_hf_cache_ignores_an_unwritable_home(self):
        keys = (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "HF_DATASETS_CACHE",
            "SURD_HF_CACHE",
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        )
        saved = {key: os.environ.get(key) for key in keys}
        try:
            os.environ["HF_HOME"] = "/data2/tan/huggingface"
            os.environ["HF_HUB_CACHE"] = "/data2/tan/huggingface/hub"
            os.environ.pop("SURD_HF_CACHE", None)
            os.environ.pop("HF_TOKEN", None)
            os.environ["HUGGING_FACE_HUB_TOKEN"] = "test-token"
            with tempfile.TemporaryDirectory() as tmp:
                self.assertEqual(chosen_hf_cache(Path(tmp) / "results", None), Path(tmp) / "results" / "hf-cache")
                self.assertEqual(chosen_hf_cache(Path(tmp) / "results", Path(tmp) / "custom"), Path(tmp) / "custom")
                cache = configure_hf_cache(Path(tmp) / "hf-cache")
                self.assertTrue((cache / "hub").is_dir())
                self.assertTrue((cache / "datasets").is_dir())
            self.assertEqual(os.environ["HF_HOME"], str(cache))
            self.assertEqual(os.environ["HF_HUB_CACHE"], str(cache / "hub"))
            self.assertEqual(os.environ["HF_DATASETS_CACHE"], str(cache / "datasets"))
            self.assertEqual(hf_cache_env(cache)["HF_HOME"], str(cache))
            self.assertNotIn("data2/tan", os.environ["HF_HOME"])
            self.assertEqual(os.environ["HF_TOKEN"], "test-token")
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


class TestSyntheticSweep(unittest.TestCase):
    def test_prepare_once_then_two_gpus_write_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            city_dir = out / "shanghai"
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
            second = run_city("shanghai", config, city_dir, gpu=0, synthetic=True, epochs=1, max_steps=1)
            self.assertEqual(second, 0)
            again = json.loads((city_dir / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(again["prepare"], "skipped")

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
            table = (out / "summary.csv").read_text(encoding="utf-8")
            self.assertIn("test_acc@1", table)
            self.assertIn("test_acc@10", table)
            self.assertIn("memory_ru_maxrss_mb", table)
            self.assertIn("tokyo", table)
            self.assertTrue((out / "summary.md").is_file())


if __name__ == "__main__":
    unittest.main()
