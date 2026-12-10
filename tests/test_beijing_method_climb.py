"""Beijing climb: seed scans retired; autogen is method-first with seed=0."""

from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class MethodClimbPolicyTests(unittest.TestCase):
    def test_is_seed_scan_setting(self) -> None:
        from scripts.beijing_queue_scheduler import is_seed_scan_setting

        self.assertTrue(is_seed_scan_setting("bjt-ms-foo-s1"))
        self.assertTrue(is_seed_scan_setting("bjt-wave041328-seed-104"))
        self.assertTrue(is_seed_scan_setting("tt-l015-a1x-seed3"))
        self.assertTrue(is_seed_scan_setting("topseed-base-s2"))
        self.assertFalse(is_seed_scan_setting("bjt-m-sig-knn"))
        self.assertFalse(is_seed_scan_setting("bjt-knn-distancekm-7p0"))
        self.assertFalse(is_seed_scan_setting("bjt-something-seed-0"))

    def test_pack_batch_is_singleton(self) -> None:
        from scripts.beijing_queue_scheduler import pack_batch

        self.assertEqual(
            pack_batch(["bjt-wave-seed-1", "bjt-wave-seed-2", "bjt-wave-seed-3"], {}),
            ["bjt-wave-seed-1"],
        )

    def test_autogen_forces_seed_zero_and_skips_seed_knob(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "configs" / "beijing"
            results = root / "results" / "beijing"
            cfg.mkdir(parents=True)
            results.mkdir(parents=True)
            (cfg / "bjt-knn-distancekm-7p0.yaml").write_text(
                "seed: 0\nlr: 0.0028\nlambda_surd: 0.1\nuse_knn: true\ndistance_km: 7.0\n",
                encoding="utf-8",
            )
            (results / "climb_history.csv").write_text(
                "timestamp,setting,status,protocol,test_acc@1,test_acc@5,test_ndcg@5\n"
                "2026-12-11T00:00:00+09:00,bjt-knn-distancekm-7p0,ok,sthgcn,0.4545,0.5455,0.4994\n",
                encoding="utf-8",
            )
            sys.modules.pop("scripts.beijing_climb_autogen", None)
            import scripts.beijing_climb_autogen as ag

            importlib.reload(ag)
            with mock.patch.object(ag, "ROOT", root), mock.patch.object(ag, "CFG", cfg), mock.patch.object(
                ag, "RESULTS", results
            ), mock.patch.object(ag, "CLIMB", results / "climb_history.csv"):
                created = ag.generate_never_dry("train", max_new=12)
            self.assertTrue(created)
            self.assertTrue(all(not ag._looks_like_seed_scan(n) for n in created))
            for name in created:
                text = (cfg / f"{name}.yaml").read_text(encoding="utf-8")
                self.assertIn("seed: 0", text)
                self.assertNotRegex(text, r"^seed: [1-9]",)


if __name__ == "__main__":
    unittest.main()
