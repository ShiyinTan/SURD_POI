"""Prepared fingerprint cache for Beijing method climb."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock


class PreparedCacheTests(unittest.TestCase):
    def test_fingerprint_stable_for_train_only_knobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "configs" / "beijing"
            cfg.mkdir(parents=True)
            (cfg / "base.yaml").write_text("use_knn: false\nlr: 0.001\n", encoding="utf-8")
            (cfg / "a.yaml").write_text("use_knn: true\nlr: 0.001\n", encoding="utf-8")
            (cfg / "b.yaml").write_text("use_knn: true\nlr: 0.002\n", encoding="utf-8")
            (cfg / "c.yaml").write_text("use_knn: false\nlr: 0.002\n", encoding="utf-8")
            from scripts import beijing_prepared_cache as pc

            with mock.patch.object(pc, "CFG", cfg), mock.patch.object(pc, "ROOT", root):
                fa, fb, fc = pc.prepare_fingerprint("a"), pc.prepare_fingerprint("b"), pc.prepare_fingerprint("c")
            self.assertEqual(fa, fb)  # lr ignored
            self.assertNotEqual(fa, fc)  # use_knn matters

    def test_publish_survives_setting_rmtree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = root / "configs" / "beijing"
            results = root / "results" / "beijing"
            cfg.mkdir(parents=True)
            results.mkdir(parents=True)
            (cfg / "base.yaml").write_text("use_knn: true\n", encoding="utf-8")
            (cfg / "a.yaml").write_text("use_knn: true\nlr: 0.01\n", encoding="utf-8")
            setting_dir = results / "a"
            prepared = setting_dir / "prepared"
            prepared.mkdir(parents=True)
            (prepared / "ok.marker").write_text("1\n", encoding="utf-8")
            from scripts import beijing_prepared_cache as pc

            with (
                mock.patch.object(pc, "CFG", cfg),
                mock.patch.object(pc, "ROOT", root),
                mock.patch.object(pc, "RESULTS", results),
                mock.patch.object(pc, "CACHE", results / "_prepared_cache"),
                mock.patch("scripts.run_all.prepared_ready", lambda p: Path(p).is_dir() and any(Path(p).iterdir())),
            ):
                pc.publish_prepared("a")
                cdir = pc.cache_dir_for("a")
                self.assertTrue(cdir.is_dir())
                self.assertTrue(prepared.is_symlink())
                # Simulate archive delete of the setting folder.
                import shutil

                shutil.rmtree(setting_dir)
                self.assertTrue(cdir.is_dir())
                self.assertTrue((cdir / "ok.marker").is_file())
                # New setting with same fingerprint should link.
                (cfg / "b.yaml").write_text("use_knn: true\nlr: 0.02\n", encoding="utf-8")
                ok = pc.ensure_prepared_link("b")
                self.assertTrue(ok)
                self.assertTrue((results / "b" / "prepared").is_symlink())


if __name__ == "__main__":
    unittest.main()
