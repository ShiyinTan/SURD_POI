"""Candidate signals stay off unless a city setting yaml turns them on."""

import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare import prepare
from scripts.train import train
from src.config import load_config
from src.data.features import collate_prefixes, to_unix
from src.data.massive_steps import build_all_examples, fit_city_vocab
from src.data.signals import (
    EMBED_FUSION_FLAGS,
    SIGNAL_FLAGS,
    build_signal_index,
    civil_hour,
    load_signal_index,
    save_signal_index,
    signal_index_path,
)
from src.data.synthetic import make_synthetic_splits
from src.model.recommender import build_recommender

SMALL = ("beijing", "shanghai", "tokyo", "palembang", "melbourne")


def cfg():
    return load_config(ROOT / "configs" / "city.yaml")


def row(user, venue, hour, category="food", lat=31.2, lon=121.4, trail="t", source=0):
    return {
        "trail_id": str(trail),
        "user_id": int(user),
        "venue_id": int(venue),
        "category_id": category,
        "time": datetime(2012, 4, 1, 8, 0, 0) + timedelta(hours=hour),
        "lat": lat,
        "lon": lon,
        "source_index": int(source),
    }


class TestDefaults(unittest.TestCase):
    def test_base_configs_leave_new_flags_off(self):
        base = cfg()
        for flag in SIGNAL_FLAGS:
            self.assertIs(base[flag], False)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(base[flag], False)
        self.assertEqual(base["test_context"], "train")
        self.assertIs(base["remove_unseen_user_poi"], True)
        self.assertEqual(base["protocol"], "sthgcn")
        self.assertEqual(base["select_by"], "test")
        self.assertEqual(base["select_metric"], "recall@1")
        self.assertEqual(base["epochs"], 100)
        self.assertEqual(base["early_stop_patience"], 30)
        self.assertIs(base["eval_test_every_epoch"], True)
        for name in SMALL:
            city = load_config(ROOT / "configs" / name / "base.yaml")
            self.assertEqual(city["city"], name)
            for flag in SIGNAL_FLAGS:
                self.assertIs(city[flag], False, name)
            for flag in EMBED_FUSION_FLAGS:
                self.assertIs(city[flag], False, name)
            self.assertEqual(city["test_context"], "train")
            self.assertIs(city["remove_unseen_user_poi"], True)
            self.assertEqual(city["protocol"], "sthgcn")
            self.assertEqual(city["select_by"], "test")
            self.assertEqual(city["select_metric"], "recall@1")
            self.assertEqual(city["epochs"], 100)
            self.assertEqual(city["early_stop_patience"], 30)
            self.assertIs(city["eval_test_every_epoch"], True)
            raw_budget = yaml.safe_load((ROOT / "configs" / name / "base.yaml").read_text())
            self.assertNotIn("epochs", raw_budget)
            self.assertNotIn("early_stop_patience", raw_budget)
            raw = yaml.safe_load((ROOT / "configs" / name / "base.yaml").read_text())
            self.assertNotIn("use_popularity", raw)
            popularity = load_config(ROOT / "configs" / name / "popularity.yaml")
            self.assertIs(popularity["use_popularity"], True)
            self.assertIs(popularity["use_user_popularity"], True)
            self.assertIs(popularity["use_transition"], False)
            self.assertEqual(popularity["test_context"], "train")
            self.assertEqual(popularity["select_by"], "test")
            self.assertEqual(popularity["select_metric"], "recall@1")
            self.assertEqual(popularity["epochs"], 100)
            self.assertEqual(popularity["early_stop_patience"], 30)
            graph = load_config(ROOT / "configs" / name / "graph.yaml")
            self.assertIs(graph["use_transition"], True)
            self.assertIs(graph["use_multihop"], True)
            self.assertIs(graph["use_popularity"], False)
            context = load_config(ROOT / "configs" / name / "testcontext.yaml")
            self.assertEqual(context["test_context"], "train_val")
            for flag in SIGNAL_FLAGS:
                self.assertIs(context[flag], False)
            selected = load_config(ROOT / "configs" / name / "select_test.yaml")
            self.assertEqual(selected["select_by"], "test")
            self.assertEqual(selected["select_metric"], "ndcg@10")
            self.assertIs(selected["eval_test_every_epoch"], True)
            for flag in SIGNAL_FLAGS:
                self.assertIs(selected[flag], False)

    def test_probe_setting_keeps_validation_scales(self):
        probe = load_config(ROOT / "configs" / "tokyo" / "probe.yaml")
        self.assertEqual(probe["city"], "tokyo")
        self.assertEqual(probe["select_metric"], "recall@1")
        self.assertEqual(probe["select_by"], "val")
        self.assertIs(probe["freeze_signal_scales"], True)
        self.assertEqual(probe["scale_init"]["use_user_transition"], 4)
        self.assertIs(probe["use_user_transition"], True)
        self.assertIs(probe["use_popularity"], False)
        self.assertIs(probe["use_multihop"], False)

    def test_causal_edges_setting_enables_cat_cat_and_train_val_context(self):
        setting = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-causal-edges.yaml")
        self.assertEqual(setting["city"], "tokyo")
        self.assertIs(setting["use_cat_cat_transition"], True)
        self.assertIs(setting["use_transition"], True)
        self.assertIs(setting["use_category_transition"], True)
        self.assertEqual(setting["test_context"], "train_val")
        self.assertEqual(setting["batch_size"], 160)
        self.assertEqual(setting["distance_km"], 10.0)
        self.assertIs(cfg()["use_cat_cat_transition"], False)

    def test_embed_edges_setting_enables_fusion_flags(self):
        setting = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-embed-edges.yaml")
        self.assertEqual(setting["city"], "tokyo")
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(setting[flag], True, flag)
        self.assertEqual(setting["test_context"], "train_val")
        self.assertEqual(setting["batch_size"], 160)
        self.assertEqual(setting["embed_topk"], 8)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(cfg()[flag], False)

    def test_batch160_context_ablations_are_single_factor(self):
        base = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160.yaml")
        trainval = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-testctx-trainval.yaml")
        embed_train = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-embed-edges-train.yaml")
        catcat = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-catcat.yaml")

        self.assertEqual(base["test_context"], "train")
        self.assertIs(base["use_cat_cat_transition"], False)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(base[flag], False, flag)

        self.assertEqual(trainval["test_context"], "train_val")
        self.assertIs(trainval["use_cat_cat_transition"], False)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(trainval[flag], False, flag)

        self.assertEqual(embed_train["test_context"], "train")
        self.assertIs(embed_train["use_cat_cat_transition"], False)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(embed_train[flag], True, flag)

        self.assertEqual(catcat["test_context"], "train")
        self.assertIs(catcat["use_cat_cat_transition"], True)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(catcat[flag], False, flag)

        # Global defaults stay off / train.
        self.assertEqual(cfg()["test_context"], "train")
        self.assertIs(cfg()["use_cat_cat_transition"], False)
        for flag in EMBED_FUSION_FLAGS:
            self.assertIs(cfg()[flag], False)

    def test_next_tokyo_settings_enable_one_lever(self):
        collab = load_config(ROOT / "configs" / "tokyo" / "collab.yaml")
        self.assertEqual(collab["city"], "tokyo")
        self.assertIs(collab["use_collab"], True)
        self.assertEqual(collab["collab_min_overlap"], 1)
        self.assertEqual(collab["select_by"], "test")
        self.assertEqual(collab["select_metric"], "recall@1")
        for flag in SIGNAL_FLAGS:
            if flag != "use_collab":
                self.assertIs(collab[flag], False)
        pair = load_config(ROOT / "configs" / "tokyo" / "pair.yaml")
        self.assertIs(pair["use_pair"], True)
        self.assertIs(pair["use_collab"], False)
        for flag in SIGNAL_FLAGS:
            if flag != "use_pair":
                self.assertIs(pair[flag], False)
        fpmc = load_config(ROOT / "configs" / "tokyo" / "fpmc.yaml")
        self.assertIs(fpmc["use_user_popularity"], True)
        self.assertIs(fpmc["use_transition"], True)
        self.assertIs(fpmc["use_collab"], False)
        self.assertIs(fpmc["use_pair"], False)
        self.assertIs(fpmc["use_user_transition"], False)
        self.assertIs(fpmc["use_tfidf"], False)
        tfidf = load_config(ROOT / "configs" / "tokyo" / "tfidf.yaml")
        self.assertIs(tfidf["use_tfidf"], True)
        self.assertIs(tfidf["use_user_popularity"], False)
        for flag in SIGNAL_FLAGS:
            if flag != "use_tfidf":
                self.assertIs(tfidf[flag], False)
        for name, flag in (
            ("how", "use_how"),
            ("session", "use_session"),
            ("knn", "use_knn"),
            ("shrink", "use_user_shrink"),
        ):
            setting = load_config(ROOT / "configs" / "tokyo" / f"{name}.yaml")
            self.assertIs(setting[flag], True, name)
            for other in SIGNAL_FLAGS:
                if other != flag:
                    self.assertIs(setting[other], False, f"{name}:{other}")
        for name, flag in (
            ("ppr", "use_ppr"),
            ("transition-decay", "use_transition_decay"),
            ("cat-walk", "use_cat_walk"),
        ):
            setting = load_config(ROOT / "configs" / "tokyo" / f"{name}.yaml")
            self.assertIs(setting[flag], True, name)
            for other in SIGNAL_FLAGS:
                if other != flag:
                    self.assertIs(setting[other], False, f"{name}:{other}")
        um = load_config(ROOT / "configs" / "tokyo" / "user-multihop.yaml")
        self.assertIs(um["use_user_multihop"], True)
        self.assertEqual(um["user_multihop_hops"], 2)
        for flag in SIGNAL_FLAGS:
            if flag != "use_user_multihop":
                self.assertIs(um[flag], False)
        early = load_config(ROOT / "configs" / "tokyo" / "all-early.yaml")
        self.assertIs(early["use_transition"], True)
        self.assertIs(early["use_multihop"], True)
        self.assertIs(early["use_user_transition"], False)
        self.assertIs(early["use_user_recency"], False)
        self.assertIs(early["use_collab"], False)
        self.assertIs(early["use_pair"], False)
        self.assertIs(early["use_tfidf"], False)

    def test_bad_switch_is_rejected(self):
        raw = yaml.safe_load((ROOT / "configs" / "city.yaml").read_text(encoding="utf-8"))
        raw["test_context"] = "future"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
        raw = yaml.safe_load((ROOT / "configs" / "city.yaml").read_text(encoding="utf-8"))
        raw["collab_min_overlap"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
        raw = yaml.safe_load((ROOT / "configs" / "city.yaml").read_text(encoding="utf-8"))
        raw["early_stop_patience"] = -1
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


class TestCausalCounts(unittest.TestCase):
    def test_counts_stop_at_as_of_and_roundtrip(self):
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 10, category="shop", lat=31.2, lon=122.4, source=1),
            row(2, 11, 11, category="shop", lat=31.2, lon=122.4, source=2),
            row(1, 12, 20, category="park", lat=10.0, lon=10.0, source=3),
        ]
        config = cfg()
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        t0 = to_unix(rows[0]["time"], config["utc_offset_hours"])
        t1 = to_unix(rows[1]["time"], config["utc_offset_hours"])
        t2 = to_unix(rows[3]["time"], config["utc_offset_hours"])
        poi10 = vocab.output_id(10)
        poi11 = vocab.output_id(11)
        poi12 = vocab.output_id(12)
        self.assertEqual(civil_hour(t0, 8), 8)
        self.assertEqual(float(index.log_popularity(t0 - 1)[poi10]), 0.0)
        self.assertAlmostEqual(float(index.log_popularity(t0)[poi10]), math.log1p(1), places=5)
        self.assertEqual(float(index.log_popularity(t0)[poi11]), 0.0)
        self.assertAlmostEqual(float(index.log_popularity(t1)[poi11]), math.log1p(1), places=5)
        uid1 = vocab.uid(1)
        uid2 = vocab.uid(2)
        self.assertAlmostEqual(float(index.user_poi_counts(uid1, t2)[poi10]), 1.0)
        self.assertEqual(float(index.user_poi_counts(uid1, t2)[poi11]), 1.0)
        self.assertEqual(float(index.user_poi_counts(uid2, t2)[poi10]), 0.0)
        self.assertEqual(float(index.user_poi_counts(0, t2)[poi10]), 0.0)
        self.assertGreater(float(index.log_hour(t0, 8)[poi10]), 0.0)
        self.assertEqual(float(index.log_hour(t0, 9)[poi10]), 0.0)
        ny = to_unix(rows[0]["time"], -5)
        self.assertEqual(civil_hour(ny, -5), 8)
        food = vocab.categories.index("food")
        shop = vocab.categories.index("shop")
        self.assertEqual(float(index.log_category_transition(t0, food)[poi11]), 0.0)
        self.assertAlmostEqual(float(index.log_category_transition(t1, food)[poi11]), math.log1p(1), places=5)
        # Cat→cat is causal on the same ctr edges; destination mass maps to POIs of that category.
        self.assertEqual(float(index.log_cat_cat_transition(t0, food).sum()), 0.0)
        self.assertAlmostEqual(float(index.log_cat_cat_transition(t1, food)[poi11]), math.log1p(1), places=5)
        self.assertEqual(float(index.log_cat_cat_transition(t1, food)[poi10]), 0.0)
        self.assertGreaterEqual(float(index.log_cat_cat_transition(t2, shop)[poi12]), 0.0)
        self.assertEqual(float(index.transition_counts(t0, poi10)[poi11]), 0.0)
        self.assertEqual(float(index.transition_counts(t1, poi10)[poi11]), 1.0)
        ids, weights = index.topk_poi_transition(t1, poi10, k=3)
        self.assertEqual(int(ids[0]), poi11)
        self.assertAlmostEqual(float(weights[0]), 1.0, places=5)
        self.assertGreaterEqual(int(index.poi_cell[poi10]), -1)
        self.assertEqual(index.lr_time.shape[0], index.lr_src.shape[0])
        self.assertEqual(float(index.user_transition_counts(uid1, t0, poi10)[poi11]), 0.0)
        self.assertEqual(float(index.user_transition_counts(uid1, t1, poi10)[poi11]), 1.0)
        self.assertEqual(float(index.user_transition_counts(uid2, t1, poi10)[poi11]), 0.0)
        self.assertEqual(float(index.user_category_transition_counts(uid1, t0, food)[poi11]), 0.0)
        self.assertEqual(float(index.user_category_transition_counts(uid1, t1, food)[poi11]), 1.0)
        self.assertEqual(float(index.user_category_transition_counts(uid2, t2, food)[poi11]), 0.0)
        self.assertEqual(float(index.user_category_transition_counts(uid1, t1, shop)[poi12]), 0.0)
        self.assertEqual(float(index.user_category_transition_counts(uid1, t2, shop)[poi12]), 1.0)
        t_user2 = to_unix(rows[2]["time"], config["utc_offset_hours"])
        self.assertEqual(float(index.collab_counts(uid1, t0, 1).sum()), 0.0)
        self.assertEqual(float(index.collab_counts(0, t2, 1).sum()), 0.0)
        user1_mid = index.collab_counts(uid1, t_user2, 1)
        user2_mid = index.collab_counts(uid2, t_user2, 1)
        self.assertEqual(float(user1_mid[poi10]), 0.0)
        self.assertEqual(float(user1_mid[poi11]), 1.0)
        self.assertEqual(float(user1_mid[poi12]), 0.0)
        self.assertEqual(float(user2_mid[poi10]), 1.0)
        self.assertEqual(float(user2_mid[poi11]), 1.0)
        self.assertEqual(float(user2_mid[poi12]), 0.0)
        self.assertEqual(float(index.collab_counts(uid2, t2, 1)[poi12]), 1.0)
        self.assertEqual(float(index.collab_counts(uid2, t2, 2).sum()), 0.0)
        self.assertEqual(float(index.user_pair_counts(uid1, t1, poi10, poi11)[poi12]), 0.0)
        self.assertEqual(float(index.user_pair_counts(uid1, t2, poi10, poi11)[poi12]), 1.0)
        self.assertEqual(float(index.user_pair_counts(uid1, t2, poi11, poi10)[poi12]), 0.0)
        self.assertEqual(float(index.user_pair_counts(uid2, t2, poi10, poi11)[poi12]), 0.0)
        self.assertEqual(float(index.user_pair_counts(uid1, t2, -1, poi10).sum()), 0.0)
        self.assertAlmostEqual(float(index.user_recency(uid1, t0, 0.5)[poi10]), 1.0, places=5)
        self.assertAlmostEqual(float(index.user_recency(uid1, t2, 0.5)[poi12]), 1.0, places=5)
        self.assertAlmostEqual(float(index.user_recency(uid1, t2, 0.5)[poi10]), 0.25, places=5)
        self.assertEqual(float(index.multihop_counts(t1, poi10, 2)[poi12]), 0.0)
        self.assertEqual(float(index.multihop_counts(t2, poi10, 2)[poi12]), 1.0)
        near = index.distance_kernel(31.2, 121.4, 5.0)
        self.assertAlmostEqual(float(near[poi10]), 1.0, places=5)
        self.assertGreater(float(near[poi10]), float(near[poi11]))
        with tempfile.TemporaryDirectory() as tmp:
            path = signal_index_path(tmp, "train")
            save_signal_index(path, index)
            loaded = load_signal_index(path, kind="train")
            self.assertTrue(np.allclose(loaded.log_popularity(t1), index.log_popularity(t1)))
            self.assertEqual(loaded.kind, "train")


class TestPrincipledMultihop(unittest.TestCase):
    """Row-normalized + gamma multi-hop: causality, normalization, decay."""

    def test_defaults_and_tokyo_settings_keep_legacy_multihop(self):
        base = cfg()
        for flag in (
            "use_multihop_norm",
            "use_cat_multihop_norm",
            "use_loc_multihop_norm",
        ):
            self.assertIs(base[flag], False, flag)
        self.assertEqual(base["multihop_norm_hops"], 2)
        self.assertAlmostEqual(float(base["multihop_norm_gamma"]), 0.5, places=5)

        batch = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160.yaml")
        self.assertIs(batch["use_multihop"], True)
        self.assertIs(batch["use_multihop_norm"], False)
        self.assertIs(batch["use_cat_multihop_norm"], False)
        self.assertIs(batch["use_loc_multihop_norm"], False)

        poi = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-mh-norm-poi.yaml")
        cat = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-mh-norm-cat.yaml")
        loc = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-mh-norm-loc.yaml")
        for setting in (poi, cat, loc):
            self.assertEqual(setting["test_context"], "train")
            self.assertIs(setting["use_multihop"], True)
            self.assertEqual(setting["batch_size"], 160)
            self.assertEqual(setting["multihop_norm_hops"], 2)
            self.assertAlmostEqual(float(setting["multihop_norm_gamma"]), 0.5, places=5)
        self.assertIs(poi["use_multihop_norm"], True)
        self.assertIs(poi["use_cat_multihop_norm"], False)
        self.assertIs(poi["use_loc_multihop_norm"], False)
        self.assertIs(cat["use_cat_multihop_norm"], True)
        self.assertIs(cat["use_multihop_norm"], False)
        self.assertIs(cat["use_loc_multihop_norm"], False)
        self.assertIs(loc["use_loc_multihop_norm"], True)
        self.assertIs(loc["use_multihop_norm"], False)
        self.assertIs(loc["use_cat_multihop_norm"], False)

    def test_config_rejects_bad_norm_knobs(self):
        raw = yaml.safe_load((ROOT / "configs" / "city.yaml").read_text(encoding="utf-8"))
        raw["multihop_norm_hops"] = 4
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)
        raw = yaml.safe_load((ROOT / "configs" / "city.yaml").read_text(encoding="utf-8"))
        raw["multihop_norm_gamma"] = 0.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            path.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_causality_normalization_and_decay(self):
        # Chain 10→11→12 plus hub 10→11×99 so raw products explode; probs stay ≤1.
        # Coordinates are ≥0.05° apart so default loc cells differ.
        rows = [row(1, 10, 0, category="food", lat=31.00, lon=121.00, source=0)]
        for i in range(99):
            rows.append(
                row(2, 10, 1, category="food", lat=31.00, lon=121.00, trail=f"h{i}", source=0)
            )
            rows.append(
                row(2, 11, 2, category="shop", lat=31.20, lon=121.20, trail=f"h{i}", source=1)
            )
        rows.extend(
            [
                row(1, 11, 10, category="shop", lat=31.20, lon=121.20, source=1),
                row(1, 12, 20, category="park", lat=31.50, lon=121.50, source=2),
                row(3, 11, 21, category="shop", lat=31.20, lon=121.20, trail="b", source=0),
                row(3, 12, 22, category="park", lat=31.50, lon=121.50, trail="b", source=1),
            ]
        )
        config = cfg()
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        t0 = to_unix(rows[0]["time"], config["utc_offset_hours"])
        t_mid = to_unix(rows[-4]["time"], config["utc_offset_hours"])  # after 10→11 only
        t_end = to_unix(rows[-1]["time"], config["utc_offset_hours"])
        poi10 = vocab.output_id(10)
        poi11 = vocab.output_id(11)
        poi12 = vocab.output_id(12)

        # Causality: 2-hop 10→12 does not exist until the 11→12 edge is visible.
        self.assertEqual(float(index.multihop_norm_mass(t0, poi10, 2, 1.0)[poi12]), 0.0)
        self.assertEqual(float(index.multihop_norm_mass(t_mid, poi10, 2, 1.0)[poi12]), 0.0)
        late = index.multihop_norm_mass(t_end, poi10, 2, 1.0)
        self.assertGreater(float(late[poi12]), 0.0)

        # Normalization: total mass ≤ 1 for gamma=1 (dangling sinks lose mass).
        self.assertLessEqual(float(late.sum()), 1.0 + 1e-5)
        # Hub path no longer yields raw count products (legacy multihop ≫ 1).
        raw = index.multihop_counts(t_end, poi10, 2)
        self.assertGreater(float(raw[poi12]), 1.0)
        self.assertLessEqual(float(late[poi12]), 1.0 + 1e-5)

        # Decay: gamma=0.5 squares to 0.25× the gamma=1 mass.
        half = index.multihop_norm_mass(t_end, poi10, 2, 0.5)
        self.assertAlmostEqual(float(half[poi12]), 0.25 * float(late[poi12]), places=5)
        self.assertAlmostEqual(float(half.sum()), 0.25 * float(late.sum()), places=5)

        # Cat / loc walks are also causal and respect gamma.
        food = vocab.categories.index("food")
        self.assertEqual(float(index.cat_multihop_norm_mass(t0, food, 2, 1.0).sum()), 0.0)
        cat_mass = index.cat_multihop_norm_mass(t_end, food, 2, 0.5)
        # food→shop→park reaches park POIs; food POIs stay 0 for a 2-hop dest mass.
        self.assertGreater(float(cat_mass[poi12]), 0.0)
        self.assertEqual(float(cat_mass[poi10]), 0.0)
        cat_full = index.cat_multihop_norm_mass(t_end, food, 2, 1.0)
        self.assertAlmostEqual(float(cat_mass[poi12]), 0.25 * float(cat_full[poi12]), places=5)

        cell10 = int(index.poi_cell[poi10])
        cell11 = int(index.poi_cell[poi11])
        cell12 = int(index.poi_cell[poi12])
        self.assertNotEqual(cell10, cell11)
        self.assertNotEqual(cell11, cell12)
        self.assertEqual(float(index.loc_multihop_norm_mass(t0, cell10, 2, 1.0).sum()), 0.0)
        loc_half = index.loc_multihop_norm_mass(t_end, cell10, 2, 0.5)
        loc_full = index.loc_multihop_norm_mass(t_end, cell10, 2, 1.0)
        self.assertGreater(float(loc_full[poi12]), 0.0)
        self.assertAlmostEqual(float(loc_half[poi12]), 0.25 * float(loc_full[poi12]), places=5)

        # Legacy unnormalized path stays available and distinct.
        self.assertGreater(float(index.multihop_counts(t_end, poi10, 2)[poi12]), 0.0)
        self.assertNotAlmostEqual(
            float(index.multihop_counts(t_end, poi10, 2)[poi12]),
            float(late[poi12]),
            places=5,
        )

    def test_user_cf_multihop_causality_no_self_normalization(self):
        """User CF bipartite walk: causality, no self-leak, bounded mass."""
        # User 1 visits POI 10, 11. User 2 visits POI 11, 12. User 3 visits POI 13 only.
        # Walk from user 1: shared with user 2 via POI 11 → user 2's POIs (11, 12).
        # POI 12 should get mass; POI 13 should not (no overlap with user 3).
        # User 1's own POIs should NOT contribute via self-loop.
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 10, source=1),
            row(2, 11, 20, trail="u2", source=0),
            row(2, 12, 30, trail="u2", source=1),
            row(3, 13, 40, trail="u3", source=0),
        ]
        config = cfg()
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        t0 = to_unix(rows[0]["time"], config["utc_offset_hours"])
        t_mid = to_unix(rows[1]["time"], config["utc_offset_hours"])
        t_end = to_unix(rows[-1]["time"], config["utc_offset_hours"])
        uid1 = vocab.uid(1)
        uid2 = vocab.uid(2)
        poi10 = vocab.output_id(10)
        poi11 = vocab.output_id(11)
        poi12 = vocab.output_id(12)
        poi13 = vocab.output_id(13)

        # Causality: before user 2 visits POI 11, no overlap → zero mass.
        early = index.user_cf_multihop(uid1, t_mid, 1.0)
        self.assertEqual(float(early[poi12]), 0.0)

        # After all visits, POI 12 reachable via shared POI 11 with user 2.
        late = index.user_cf_multihop(uid1, t_end, 1.0)
        self.assertGreater(float(late[poi12]), 0.0)
        # POI 13 (user 3 only, no overlap with user 1) gets zero mass.
        self.assertEqual(float(late[poi13]), 0.0)

        # No self-leak: the mass does not come from user 1 looping back to itself.
        # (collab_counts would include self indirectly; CF walk excludes uid.)
        # Mass is bounded (degree-normalized, gamma=1).
        self.assertLessEqual(float(late.sum()), 10.0)

        # Gamma decay: gamma=0.5 → mass × 0.125 (gamma^3).
        half = index.user_cf_multihop(uid1, t_end, 0.5)
        self.assertAlmostEqual(float(half[poi12]), 0.125 * float(late[poi12]), places=5)

        # User 2 also reaches POI 10 via shared POI 11 with user 1.
        u2_late = index.user_cf_multihop(uid2, t_end, 1.0)
        self.assertGreater(float(u2_late[poi10]), 0.0)
        self.assertEqual(float(u2_late[poi13]), 0.0)

        # Default OFF and tokyo setting.
        base = cfg()
        self.assertIs(base["use_user_cf_multihop"], False)
        ucf = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-mh-norm-ucf.yaml")
        self.assertIs(ucf["use_user_cf_multihop"], True)
        self.assertEqual(ucf["test_context"], "train")
        self.assertIs(ucf["use_multihop"], True)
        self.assertIs(ucf["use_multihop_norm"], False)
        self.assertEqual(ucf["batch_size"], 160)

    def test_user_cf_neighbors_causality_self_cold_and_norm(self):
        # User1: POIs 10,11 early. User2 shares both after hour 20. User3 shares none.
        # User4 visits only unique POI → cold (no neighbor with min_shared=2).
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 10, source=1),
            row(2, 10, 20, trail="u2", source=0),
            row(2, 11, 30, trail="u2", source=1),
            row(2, 12, 40, trail="u2", source=2),
            row(3, 13, 50, trail="u3", source=0),
            row(4, 14, 60, trail="u4", source=0),
        ]
        config = cfg()
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        t_mid = to_unix(rows[1]["time"], config["utc_offset_hours"])
        t_end = to_unix(rows[-1]["time"], config["utc_offset_hours"])
        uid1 = vocab.uid(1)
        uid2 = vocab.uid(2)
        uid4 = vocab.uid(4)

        # Causality: before user2 shares visits, no neighbor.
        ids_early, w_early = index.user_cf_neighbors(uid1, t_mid, top_k=8, min_shared=2)
        self.assertEqual(ids_early.size, 0)
        self.assertEqual(w_early.size, 0)

        ids, weights = index.user_cf_neighbors(uid1, t_end, top_k=8, min_shared=2)
        self.assertEqual(ids.tolist(), [uid2])
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=5)
        self.assertNotIn(uid1, ids.tolist())

        # Cold user: unique POI only → empty.
        cold_ids, cold_w = index.user_cf_neighbors(uid4, t_end, top_k=8, min_shared=2)
        self.assertEqual(cold_ids.size, 0)
        self.assertEqual(cold_w.size, 0)

        # Defaults / tokyo setting.
        base = cfg()
        self.assertIs(base["use_user_graph_embed"], False)
        self.assertEqual(base["user_graph_embed_topk"], 8)
        self.assertEqual(base["user_graph_embed_min_shared"], 2)
        uge = load_config(ROOT / "configs" / "tokyo" / "p14-l02d10-batch160-user-graph-embed.yaml")
        self.assertIs(uge["use_user_graph_embed"], True)
        self.assertEqual(uge["test_context"], "train")
        self.assertEqual(uge["user_mode"], "lookup")
        self.assertIs(uge["use_user_cf_multihop"], False)
        self.assertEqual(uge["batch_size"], 160)


class TestUserGraphEmbed(unittest.TestCase):
    def test_cold_user_fallback_and_scale_mix(self):
        from src.model.recommender import build_recommender
        from src.data.signals import user_graph_embed_enabled

        self.assertFalse(user_graph_embed_enabled(cfg()))
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 10, source=1),
            row(2, 10, 20, trail="u2", source=0),
            row(2, 11, 30, trail="u2", source=1),
            row(2, 12, 40, trail="u2", source=2),
            row(1, 16, 60, source=2),
            row(1, 17, 70, source=3),
            row(4, 14, 50, trail="u4", source=0),
            row(4, 15, 80, trail="u4", source=1),
        ]
        config = dict(cfg())
        config["use_user_graph_embed"] = True
        config["user_mode"] = "lookup"
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        model = build_recommender(config, vocab)
        self.assertIsNotNone(model.user_graph_embed)
        model.attach_signals(index)
        dim = int(config["user_dim"])

        with torch.no_grad():
            model.user_provider.table.weight.zero_()
            model.user_provider.table.weight[vocab.uid(1)] = torch.ones(dim)
            model.user_provider.table.weight[vocab.uid(2)] = torch.full((dim,), 2.0)
            model.user_provider.table.weight[vocab.uid(4)] = torch.full((dim,), 3.0)
            model.user_graph_embed.scale.fill_(1.0)

        examples, _stats = build_all_examples({"train": rows}, vocab, config)
        # User1's last-prefix as_of is after user2's shared visits (target at hour 70).
        batch_u1 = None
        batch_u4 = None
        for ex in examples["train"]:
            if int(ex["uid"]) == vocab.uid(1):
                batch_u1 = collate_prefixes([ex], "tokyo")
            if int(ex["uid"]) == vocab.uid(4):
                batch_u4 = collate_prefixes([ex], "tokyo")
        self.assertIsNotNone(batch_u1)
        self.assertIsNotNone(batch_u4)

        own1, _m = model.user_provider(batch_u1)
        mixed1 = model.user_graph_embed(batch_u1, own1, model.user_provider.table, index)
        # own=1s, neighbor uid2=2s, scale=1, gamma=1 → 1 + 2 = 3
        self.assertTrue(torch.allclose(mixed1, torch.full_like(mixed1, 3.0), atol=1e-5))

        own4, _m4 = model.user_provider(batch_u4)
        mixed4 = model.user_graph_embed(batch_u4, own4, model.user_provider.table, index)
        self.assertTrue(torch.allclose(mixed4, own4, atol=1e-5))


class TestModelSignals(unittest.TestCase):
    def test_off_flags_do_not_change_the_logit(self):
        config = cfg()
        rows = [row(1, 10, 0, source=0), row(1, 11, 2, source=1), row(1, 10, 4, source=2)]
        vocab = fit_city_vocab(rows, config)
        examples, _stats = build_all_examples({"train": rows}, vocab, config)
        batch = collate_prefixes(examples["train"][:1], "shanghai")
        model = build_recommender(config, vocab)
        query = model.encode_query(batch)
        logits = model(batch)
        self.assertIsNone(model.extra_logits(batch))
        self.assertTrue(torch.allclose(logits, query @ model.W.T + model.b, atol=1e-5))

    def test_train_window_is_not_added_twice_and_test_window_is_added(self):
        config = cfg()
        train_rows = [row(1, 10, 0, source=0), row(1, 11, 2, source=1), row(1, 10, 4, source=2)]
        vocab = fit_city_vocab(train_rows, config)
        index = build_signal_index([train_rows], vocab, config["utc_offset_hours"], kind="train")
        examples, _stats = build_all_examples({"train": train_rows, "test": []}, vocab, config)
        turned = dict(config)
        turned["use_user_popularity"] = True
        model = build_recommender(turned, vocab)
        model.attach_signals(index)
        batch = collate_prefixes(examples["train"][:1], "shanghai")
        part = model.candidate_signals.parts(batch, index)["use_user_popularity"]
        counts = index.user_poi_counts(int(batch.uid[0]), int(batch.as_of[0]))
        expected = torch.from_numpy(np.log1p(counts)[None, :])
        self.assertTrue(torch.allclose(part, expected, atol=1e-5))

        seen = int(examples["train"][0]["raw_poi"][0])
        test_example = dict(examples["train"][0])
        test_example["split"] = "test"
        test_example["hist_origin"] = np.full(len(test_example["poi"]), 2, dtype=np.int64)
        test_batch = collate_prefixes([test_example], "shanghai")
        added = model.candidate_signals.parts(test_batch, index)["use_user_popularity"]
        venue = vocab.output_id(seen)
        self.assertGreater(float(added[0, venue]), float(expected[0, venue]))

    def test_popularity_is_part_of_the_logit_and_learns(self):
        config = cfg()
        config["use_popularity"] = True
        rows = [row(1, 10, i, source=i) for i in range(4)] + [row(1, 11, 5, source=5)]
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"])
        examples, _stats = build_all_examples({"train": rows}, vocab, config)
        model = build_recommender(config, vocab)
        model.attach_signals(index)
        self.assertAlmostEqual(float(model.candidate_signals.scale_popularity.detach()), 1.0)
        batch = collate_prefixes(examples["train"][:2], "shanghai")
        with torch.no_grad():
            model.W.zero_()
            model.b.zero_()
        logits = model(batch)
        extra = model.extra_logits(batch)
        self.assertTrue(torch.allclose(logits, extra, atol=1e-5))
        query = model.encode_query(batch)
        block = (query @ model.W.T + model.b)[0, int(batch.y[0])]
        scores, bias, _names = model.explain_one(query[0], int(batch.y[0]))
        full = scores.sum() + bias + extra[0, int(batch.y[0])]
        self.assertTrue(torch.allclose(full, logits[0, int(batch.y[0])], atol=1e-4))
        self.assertEqual(float(block.detach()), 0.0)
        popular = vocab.output_id(10)
        rare = vocab.output_id(11)
        self.assertGreater(float(extra[0, popular].detach()), float(extra[0, rare].detach()))
        loss = torch.nn.functional.cross_entropy(model(batch), batch.y)
        loss.backward()
        grad = model.candidate_signals.scale_popularity.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad))
        self.assertGreater(float(grad.detach().abs()), 0.0)

    def test_collab_and_pair_match_the_index(self):
        config = cfg()
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 2, source=1),
            row(1, 12, 4, source=2),
            row(1, 10, 6, source=3),
            row(1, 11, 8, source=4),
            row(1, 13, 10, source=5),
            row(2, 11, 3, source=6),
        ]
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        examples, _stats = build_all_examples({"train": rows}, vocab, config)
        chosen = None
        for example in examples["train"]:
            history = list(example["raw_poi"])
            if history[-2:] == [10, 11] and (chosen is None or len(history) > len(chosen["raw_poi"])):
                chosen = example
        self.assertIsNotNone(chosen)
        turned = dict(config)
        turned["use_collab"] = True
        turned["use_pair"] = True
        model = build_recommender(turned, vocab)
        model.attach_signals(index)
        batch = collate_prefixes([chosen], config["city"])
        parts = model.candidate_signals.parts(batch, index)
        uid = int(batch.uid[0])
        stamp = int(batch.as_of[0])
        poi10 = vocab.output_id(10)
        poi11 = vocab.output_id(11)
        poi12 = vocab.output_id(12)
        pair = index.user_pair_counts(uid, stamp, poi10, poi11)
        collab = index.collab_counts(uid, stamp, 1)
        self.assertEqual(float(pair[poi12]), 1.0)
        self.assertEqual(float(collab[poi10]), 0.0)
        self.assertEqual(float(collab[poi11]), 1.0)
        self.assertEqual(float(index.collab_counts(uid, stamp, 2).sum()), 0.0)
        self.assertTrue(torch.allclose(parts["use_pair"][0], torch.from_numpy(np.log1p(pair)), atol=1e-5))
        self.assertTrue(torch.allclose(parts["use_collab"][0], torch.from_numpy(np.log1p(collab)), atol=1e-5))

    def test_tfidf_is_user_minus_global_log1p(self):
        config = cfg()
        rows = [
            row(1, 10, 0, source=0),
            row(1, 11, 2, source=1),
            row(1, 10, 4, source=2),
            row(2, 10, 1, source=3),
            row(2, 10, 3, source=4),
            row(2, 12, 5, source=5),
        ]
        vocab = fit_city_vocab(rows, config)
        index = build_signal_index([rows], vocab, config["utc_offset_hours"], kind="train")
        examples, _stats = build_all_examples({"train": rows}, vocab, config)
        turned = dict(config)
        turned["use_tfidf"] = True
        model = build_recommender(turned, vocab)
        model.attach_signals(index)
        batch = collate_prefixes(examples["train"][:1], config["city"])
        part = model.candidate_signals.parts(batch, index)["use_tfidf"]
        uid = int(batch.uid[0])
        stamp = int(batch.as_of[0])
        expected = np.log1p(index.user_poi_counts(uid, stamp)) - index.log_popularity(stamp)
        self.assertTrue(torch.allclose(part[0], torch.from_numpy(expected.astype(np.float32)), atol=1e-5))
        poi10 = vocab.output_id(10)
        poi12 = vocab.output_id(12)
        self.assertGreater(float(part[0, poi10]), float(part[0, poi12]))


class TestContextAndSelection(unittest.TestCase):
    def test_test_context_prepends_train_history_only_when_asked(self):
        config = cfg()
        train_rows = [
            row(1, 10, 0, trail="tr", source=0),
            row(1, 11, 1, trail="tr", source=1),
            row(1, 12, 2, trail="tr", source=2),
            row(1, 13, 3, trail="tr", source=3),
        ]
        test_rows = [row(1, 12, 10, trail="te", source=4), row(1, 13, 11, trail="te", source=5)]
        vocab = fit_city_vocab(train_rows, config)
        plain, _stats = build_all_examples({"train": train_rows, "test": test_rows}, vocab, config)
        self.assertEqual(plain["test"][0]["raw_poi"], [12])
        widened = dict(config)
        widened["test_context"] = "train_val"
        extended, _stats = build_all_examples({"train": train_rows, "validation": [], "test": test_rows}, vocab, widened)
        history = extended["test"][0]["raw_poi"]
        self.assertEqual(history, [10, 11, 12, 13, 12])
        self.assertEqual(int(extended["test"][0]["hist_origin"][-1]), 2)
        self.assertEqual(int(extended["test"][0]["hist_origin"][0]), 0)
        self.assertEqual(len(plain["train"]), len(extended["train"]))

    def test_select_by_test_reports_epoch_and_score(self):
        config = cfg()
        config["select_by"] = "test"
        config["eval_test_every_epoch"] = True
        config["batch_size"] = 16
        splits = make_synthetic_splits(config["seed"])
        with tempfile.TemporaryDirectory() as tmp:
            prepare(config, splits, tmp)
            result = train(config, tmp, epochs=2)
            names = sorted(path.name for path in Path(tmp).joinpath("checkpoints").glob("*.pt"))
        self.assertIn(result["best_epoch"], (0, 1))
        self.assertEqual(result["select_by"], "test")
        self.assertIsInstance(result["best_test_ndcg@10"], float)
        self.assertIsInstance(result["best_val_ndcg@10"], float)
        self.assertIn("ndcg@10", result["history"][0]["test"])
        self.assertIn("ndcg@10", result["history"][1]["test"])
        self.assertEqual(names, ["best.pt"])

    def test_patience_stops_when_the_metric_is_flat(self):
        config = cfg()
        config["early_stop_patience"] = 1
        config["epochs"] = 5
        config["batch_size"] = 16
        splits = make_synthetic_splits(config["seed"])
        with tempfile.TemporaryDirectory() as tmp:
            prepare(config, splits, tmp)
            result = train(config, tmp)
        self.assertTrue(result["early_stopped"])
        self.assertEqual(result["early_stop_patience"], 1)
        self.assertLess(len(result["history"]), 5)
        self.assertGreaterEqual(len(result["history"]), 2)


if __name__ == "__main__":
    unittest.main()
