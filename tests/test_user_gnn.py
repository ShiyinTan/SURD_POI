"""Train-only user–user GNN snapshot builder. Run from the repo root:

    python3 tests/test_user_gnn.py
"""

import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare import prepare
from scripts.train import train
from src.config import load_config
from src.data.synthetic import make_synthetic_splits
from src.data.user_gnn import (
    build_user_user_adjacency,
    cosine_overlap,
    embed_users_from_train,
    ensure_user_gnn_snapshots,
    snapshot_dir_for,
    snapshot_ready,
    user_poi_sets,
)
from src.model.users import load_snapshot_dir


def row(trail, user, venue, hour, source=0):
    return {
        "trail_id": str(trail),
        "user_id": int(user),
        "venue_id": int(venue),
        "category_id": "food",
        "time": datetime(2012, 4, 1, 8, 0, 0) + timedelta(hours=hour),
        "lat": 35.6,
        "lon": 139.7,
        "source_index": source,
    }


class TestUserUserGraph(unittest.TestCase):
    def test_cosine_and_adjacency_use_shared_pois_only(self):
        a = frozenset({1, 2, 3})
        b = frozenset({2, 3, 4})
        c = frozenset({9})
        self.assertAlmostEqual(cosine_overlap(a, b), 2 / np.sqrt(9), places=6)
        self.assertEqual(cosine_overlap(a, c), 0.0)
        users = [10, 20, 30]
        poi_sets = {10: a, 20: b, 30: c}
        adj = build_user_user_adjacency(users, poi_sets, min_overlap=1)
        self.assertEqual(adj.shape, (3, 3))
        self.assertAlmostEqual(adj[0, 1], 2 / np.sqrt(9), places=6)
        self.assertEqual(adj[0, 2], 0.0)
        self.assertEqual(adj[1, 2], 0.0)
        self.assertEqual(adj[0, 0], 1.0)
        strict = build_user_user_adjacency(users, poi_sets, min_overlap=3)
        self.assertEqual(strict[0, 1], 0.0)

    def test_embeddings_are_deterministic_and_exclude_foreign_users(self):
        train_rows = [
            row("t1", 1, 10, 0, 0),
            row("t1", 1, 11, 1, 1),
            row("t2", 2, 10, 0, 0),
            row("t2", 2, 12, 1, 1),
            row("t3", 3, 11, 0, 0),
            row("t3", 3, 12, 1, 1),
        ]
        leaked = train_rows + [row("tv", 99, 10, 0, 0), row("tt", 2, 99, 2, 2)]
        users = [1, 2, 3]
        sets_train = user_poi_sets(train_rows)
        self.assertEqual(sets_train[1], frozenset({10, 11}))
        self.assertNotIn(99, sets_train)
        a = embed_users_from_train(train_rows, users, dim=4, hops=2, seed=0)
        b = embed_users_from_train(train_rows, users, dim=4, hops=2, seed=0)
        self.assertTrue(np.allclose(a, b))
        self.assertEqual(a.shape, (3, 4))
        leaked_sets = user_poi_sets(leaked)
        self.assertIn(99, leaked_sets)
        self.assertIn(99, leaked_sets[2])

    def test_setting_yaml_and_prepare_write_snapshot(self):
        cfg = load_config(ROOT / "configs" / "tokyo" / "all-early-user-gnn.yaml")
        self.assertEqual(cfg["city"], "tokyo")
        self.assertEqual(cfg["user_mode"], "gnn")
        self.assertIs(cfg["use_popularity"], True)
        self.assertIs(cfg["use_multihop"], True)
        self.assertIs(cfg["remove_unseen_user_poi"], True)
        self.assertEqual(cfg["protocol"], "sthgcn")
        self.assertEqual(cfg["select_by"], "test")
        self.assertEqual(cfg["user_gnn_dim"], 16)
        base = load_config(ROOT / "configs" / "tokyo" / "base.yaml")
        self.assertEqual(base["user_mode"], "lookup")

        syn = make_synthetic_splits(0)
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp) / "prepared"
            config = dict(cfg)
            # Synthetic rows; keep city consistent with the dumped config for snapshot.city.
            config["city"] = "shanghai"
            config["dataset_id"] = "synthetic"
            config["utc_offset_hours"] = 8
            manifest = prepare(config, syn, prepared)
            written = load_config(prepared / "config.yaml")
            self.assertEqual(written["user_mode"], "gnn")
            self.assertTrue(snapshot_ready(written["snapshot_dir"]))
            self.assertEqual(Path(written["snapshot_dir"]), snapshot_dir_for(written, prepared))
            store = load_snapshot_dir(written["snapshot_dir"])
            self.assertEqual(store.dim, 16)
            self.assertEqual(store.snapshots[0].city, "shanghai")
            self.assertEqual(store.snapshots[0].data_cutoff, 0)
            self.assertEqual(manifest.get("user_mode"), "gnn")
            again = ensure_user_gnn_snapshots(written, prepared, syn["train"], force=False)
            self.assertEqual(again["snapshot_dir"], written["snapshot_dir"])

    def test_gnn_mode_trains_one_step_on_synthetic(self):
        cfg = dict(load_config(ROOT / "configs" / "city.yaml"))
        cfg["user_mode"] = "gnn"
        cfg["snapshot_dir"] = None
        cfg["epochs"] = 1
        cfg["batch_size"] = 16
        cfg["user_gnn_dim"] = 8
        splits = make_synthetic_splits(cfg["seed"])
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            prepare(cfg, splits, prepared)
            written = load_config(prepared / "config.yaml")
            result = train(written, prepared, epochs=1, max_steps=2)
            self.assertTrue(Path(result["best"]).exists())
            blob = torch.load(result["best"], map_location="cpu", weights_only=False)
            self.assertEqual(blob["user_mode"], "gnn")
            self.assertIn("snapshot_manifest", blob)


if __name__ == "__main__":
    unittest.main()
