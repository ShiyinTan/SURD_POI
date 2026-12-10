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


if __name__ == "__main__":
    unittest.main()
