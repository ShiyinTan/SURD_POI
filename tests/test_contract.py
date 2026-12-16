"""Acceptance checks from the scoring spec. Run from the repo root:

    python3 tests/test_contract.py
"""

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import evaluate
from scripts.prepare import prepare
from scripts.train import train
from src.config import load_config, set_seed
from src.data.features import collate_prefixes, haversine_km, prefix_arrays
from src.data.massive_steps import (
    build_split,
    depends_on_tie,
    fit_city_vocab,
    load_eval_manifest,
    reconcile_manifest,
    target_positions,
    tie_spans,
)
from src.data.surd import TorchPrior, allocate_26, make_26d_prior_from_marginals
from src.data.synthetic import make_synthetic_splits
from src.evaluate import exact_blockwise_topk, ranking_metrics, true_ranks
from src.model.blocks import DEFAULT_HISTORY_WIDTHS, MULTIS, history_widths
from src.model.objectives import history_shares, predicted_surd, prior_loss, training_step
from src.model.objectives import PriorDecoder
from src.model.recommender import build_recommender
from src.model.users import Snapshot, SnapshotStore, SnapshotUserProvider, load_snapshot, save_snapshot
from src.data.features import Batch


def cfg():
    return load_config(ROOT / "configs" / "city.yaml")


def row(trail, user, venue, category, hour, lat=31.2, lon=121.4, source=0):
    return {
        "trail_id": str(trail),
        "user_id": int(user),
        "venue_id": int(venue),
        "category_id": category,
        "time": datetime(2012, 4, 1, 8, 0, 0) + timedelta(hours=hour),
        "lat": lat,
        "lon": lon,
        "source_index": source,
    }


class TestLayout(unittest.TestCase):
    def test_widths(self):
        widths = DEFAULT_HISTORY_WIDTHS
        self.assertEqual(len(widths), 16)
        self.assertEqual(sum(widths), 112)
        self.assertEqual(12 + 4 * 8 + 6 * 8 + 5 * 4, 112)
        self.assertEqual(sum(widths) + 16, 128)
        self.assertEqual(len(MULTIS), 11)
        self.assertEqual(history_widths(None), widths)


class TestFeatures(unittest.TestCase):
    def test_window_flags_and_geometry(self):
        start = datetime(2012, 4, 1, 8, 0, 0)
        events = [
            {"venue_id": 1, "category_id": "food", "time": start, "lat": 0.0, "lon": 0.0},
            {"venue_id": 2, "category_id": "food", "time": start + timedelta(hours=1), "lat": 0.0, "lon": 0.0},
            {"venue_id": 3, "category_id": None, "time": start + timedelta(hours=3), "lat": 0.0, "lon": 1.0},
            {"venue_id": 4, "category_id": "park", "time": start + timedelta(hours=4), "lat": None, "lon": None},
        ]
        _, cats, time, loc = prefix_arrays(events)
        self.assertEqual(time[0, 5], 0.0)
        self.assertEqual(loc[0, 7], 0.0)
        self.assertAlmostEqual(loc[0, 0], 1.0, places=5)
        self.assertAlmostEqual(loc[0, 1], 0.0, places=5)
        self.assertAlmostEqual(loc[0, 2], 0.0, places=5)
        self.assertEqual(time[1, 5], 1.0)
        self.assertEqual(loc[1, 7], 1.0)
        self.assertEqual(loc[1, 3], 0.0)
        self.assertEqual(loc[1, 4], 0.0)
        self.assertEqual(loc[1, 5], 0.0)
        self.assertAlmostEqual(loc[2, 4], 1.0, places=4)
        self.assertAlmostEqual(loc[2, 5], 0.0, places=4)
        dist = haversine_km(0.0, 0.0, 0.0, torch.deg2rad(torch.tensor(1.0)).item())
        self.assertAlmostEqual(float(loc[2, 3]), torch.log1p(torch.tensor(dist)).item(), places=4)
        self.assertEqual(loc[3, 6], 0.0)
        self.assertEqual(loc[3, 7], 0.0)
        self.assertEqual(cats[2], "")
        bad = [{"venue_id": 1, "category_id": "food", "time": start, "lat": 999.0, "lon": 10.0}]
        _, _, _, bad_loc = prefix_arrays(bad)
        self.assertEqual(float(bad_loc[0, 6]), 0.0)
        self.assertEqual(float(bad_loc[0, 3]), 0.0)

    def test_all_prefix_and_future_does_not_enter_history(self):
        rows = []
        for index, venue in enumerate((17, 42, 19, 83)):
            rows.append(row("t", 7, venue, "food", index, source=index))
        other = [dict(item) for item in rows]
        other[3] = row("t", 7, 27, "shop", 9, lat=10.0, lon=10.0, source=3)
        config = cfg()
        vocab = fit_city_vocab(rows + other, config)
        examples, stats = build_split(rows, "train", vocab, config, {})
        self.assertEqual(stats["n_closed"], 3)
        self.assertEqual([ex["target_index"] for ex in examples], [1, 2, 3])
        last = examples[-1]
        self.assertEqual(last["raw_poi"], [17, 42, 19])
        self.assertEqual(int(last["y"]), vocab.output_id(83))
        alt, _ = build_split(other, "train", vocab, config, {})
        self.assertEqual(last["raw_poi"], alt[-1]["raw_poi"])
        self.assertTrue(torch.equal(torch.from_numpy(last["time"]), torch.from_numpy(alt[-1]["time"])))
        self.assertTrue(torch.equal(torch.from_numpy(last["loc"]), torch.from_numpy(alt[-1]["loc"])))
        self.assertNotEqual(int(last["y"]), int(alt[-1]["y"]))

    def test_truncated_window_clears_the_first_step(self):
        config = cfg()
        config["max_history"] = 2
        rows = [row("t", 1, 10 + i, "food", i, lat=31.2 + 0.01 * i, lon=121.4, source=i) for i in range(5)]
        vocab = fit_city_vocab(rows, config)
        examples, _ = build_split(rows, "train", vocab, config, {})
        last = examples[-1]
        self.assertEqual(last["raw_poi"], [12, 13])
        self.assertEqual(float(last["time"][0, 5]), 0.0)
        self.assertEqual(float(last["loc"][0, 7]), 0.0)
        self.assertEqual(float(last["time"][1, 5]), 1.0)
        self.assertEqual(float(last["loc"][1, 7]), 1.0)

    def test_tie_exclusion_and_duplicates(self):
        config = cfg()
        config["trust_row_order"] = False
        tied = [
            row("t", 1, 1, "food", 0, source=0),
            row("t", 1, 2, "food", 2, source=1),
            row("t", 1, 3, "food", 4, source=2),
            row("t", 1, 4, "food", 4, source=3),
            row("t", 1, 5, "food", 6, source=4),
        ]
        spans = tie_spans(sorted(tied, key=lambda item: (item["time"], item["source_index"])))
        self.assertEqual(spans, [(2, 4)])
        self.assertFalse(depends_on_tie(1, 0, spans))
        self.assertTrue(depends_on_tie(2, 0, spans))
        vocab = fit_city_vocab(tied, config)
        _, stats = build_split(tied, "train", vocab, config, {})
        self.assertEqual(stats["n_tie_excluded"], 3)
        self.assertEqual(stats["n_closed"], 1)
        repeated = [
            row("t", 1, 5, "food", 0, source=0),
            row("t", 1, 5, "food", 2, source=1),
            row("t", 1, 6, "food", 4, source=2),
        ]
        duplicate = dict(repeated[0])
        duplicate["source_index"] = 9
        vocab = fit_city_vocab(repeated, config)
        config["trust_row_order"] = True
        _, stats = build_split(repeated + [duplicate], "train", vocab, config, {})
        self.assertEqual(stats["n_duplicate_rows"], 1)
        self.assertEqual(stats["n_closed"], 2)

    def test_oov_history_and_padding(self):
        train_rows = [row("a", 1, 10, "food", 0, source=0), row("a", 1, 11, "food", 1, source=1)]
        config = cfg()
        vocab = fit_city_vocab(train_rows, config)
        # Known user, OOV history POI/category: keep the closed target and map history to UNK.
        test_rows = [
            row("b", 1, 10, "", 0, source=0),
            row("b", 1, 999, "food", 1, source=1),
            row("b", 1, 11, "missing-cat", 2, source=2),
        ]
        examples, stats = build_split(test_rows, "test", vocab, config, {})
        self.assertEqual(stats["n_closed"], 1)
        self.assertEqual(stats["n_unseen_user_targets"], 0)
        example = examples[0]
        self.assertEqual(int(example["uid"]), vocab.uid(1))
        self.assertEqual(example["poi"].tolist(), [vocab.poi_input_id(10), vocab.UNK])
        self.assertEqual(example["category"].tolist(), [vocab.UNK, vocab.category_input_id("food")])
        short = dict(example)
        short["poi"] = example["poi"][:1]
        short["category"] = example["category"][:1]
        short["time"] = example["time"][:1]
        short["loc"] = example["loc"][:1]
        short["hist_origin"] = example["hist_origin"][:1]
        short["event_key"] = "short"
        batch = collate_prefixes([short, example], "shanghai")
        self.assertEqual(tuple(batch.poi.shape), (2, 2))
        # Right-aligned: short row pads on the left; last POI at the right end.
        self.assertTrue(torch.equal(batch.valid[0], torch.tensor([False, True])))
        self.assertEqual(int(batch.poi[0, 0]), 0)
        self.assertEqual(int(batch.poi[0, 1]), int(short["poi"][0]))

    def test_remove_unseen_user_poi_drops_unseen_users(self):
        train_rows = [row("a", 1, 10, "food", 0, source=0), row("a", 1, 11, "food", 1, source=1)]
        config = cfg()
        self.assertIs(config["remove_unseen_user_poi"], True)
        vocab = fit_city_vocab(train_rows, config)
        test_rows = [
            row("b", 9, 10, "food", 0, source=0),
            row("b", 9, 11, "food", 1, source=1),
        ]
        examples, stats = build_split(test_rows, "test", vocab, config, {})
        self.assertEqual(examples, [])
        self.assertEqual(stats["n_unseen_user_targets"], 1)
        self.assertEqual(stats["n_oov_targets"], 0)
        self.assertEqual(stats["n_closed"], 0)
        config["remove_unseen_user_poi"] = False
        kept, legacy = build_split(test_rows, "test", vocab, config, {})
        self.assertEqual(legacy["n_closed"], 1)
        self.assertEqual(legacy["n_unseen_user_targets"], 0)
        self.assertEqual(int(kept[0]["uid"]), 0)

    def test_manifest_reconcile(self):
        rows = [row("t", 7, venue, "food", index, source=index) for index, venue in enumerate((17, 42, 19, 83))]
        config = cfg()
        config["eval_targets"] = "manifest"
        vocab = fit_city_vocab(rows, config)
        declared = [("validation", 7, "t", 3, 83), ("validation", 7, "t", 3, 999)]
        index = {("validation", 7, "t"): [3]}
        examples, _ = build_split(rows, "validation", vocab, config, index)
        report = reconcile_manifest(examples, declared[:1], vocab)
        self.assertEqual(
            report, {"manifest": 1, "matched": 1, "oov": 0, "venue_mismatch": 0, "missing": 0}
        )
        self.assertEqual(target_positions(4, "train", config, {}, 7, "t"), [1, 2, 3])
        wrong = {("validation", 7, "t", 3): 27}
        dropped, bad = build_split(rows, "validation", vocab, config, index, wrong)
        self.assertEqual(bad["n_manifest_venue_mismatch"], 1)
        self.assertEqual(bad["n_closed"], 0)
        self.assertEqual(bad["n_valid_targets"], 0)
        books = reconcile_manifest(
            dropped, [("validation", 7, "t", 3, 27)], vocab, {("validation", 7, "t", 3)}
        )
        self.assertEqual(books["venue_mismatch"], 1)
        self.assertEqual(
            books["matched"] + books["oov"] + books["missing"] + books["venue_mismatch"],
            books["manifest"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "split": "test",
                            "user_id": 7,
                            "trail_id": "t",
                            "target_index": 3,
                            "venue_id": 83,
                            "city": "beijing",
                        }
                    ]
                )
            )
            with self.assertRaises(ValueError):
                load_eval_manifest(path, "shanghai")


class TestSurd(unittest.TestCase):
    def test_hand_allocation(self):
        single = [1.0, 3.0, 2.0, 0.0]
        multi = [3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 5]
        raw = allocate_26(single, multi)
        expected = [0, 1, 0, 0] + [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0] + [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1]
        self.assertEqual(len(raw), 26)
        self.assertTrue(torch.allclose(torch.tensor(raw), torch.tensor(expected, dtype=torch.float64)))
        self.assertAlmostEqual(float(raw.sum()), 5.0)
        self.assertTrue(bool((raw >= -1e-12).all()))

    def test_joint_conserves_and_shrinks(self):
        joint = {}
        joint[(0, 0, 0, 0, 0)] = 4
        joint[(1, 1, 0, 0, 0)] = 4
        prior = make_26d_prior_from_marginals(joint, n_poi=3, kappa_n=4.0, kappa_I=1.0, cutoff=10)
        self.assertLess(prior["max_abs_gap"], 1e-8)
        self.assertAlmostEqual(prior["info"][0], 1.0, places=6)
        self.assertAlmostEqual(prior["raw"][0, 0], 1.0, places=6)
        self.assertAlmostEqual(prior["weight"][0], 0.25, places=6)
        self.assertFalse(bool(prior["valid"][2]))
        self.assertAlmostEqual(float(prior["teacher"][0].sum()), 1.0, places=6)
        self.assertAlmostEqual(float(prior["teacher"][2].sum()), 1.0, places=6)


class TestModel(unittest.TestCase):
    def setUp(self):
        set_seed(0)
        self.config = cfg()
        rows = []
        source = 0
        for user in (1, 2):
            for step, venue in enumerate((10, 11, 12, 13)):
                rows.append(row(f"u{user}", user, venue, "food" if step % 2 == 0 else "shop", source, source=source))
                source += 1
        self.vocab = fit_city_vocab(rows, self.config)
        self.examples, _ = build_split(rows, "train", self.vocab, self.config, {})
        self.model = build_recommender(self.config, self.vocab)
        self.decoder = PriorDecoder(self.model.widths[0], len(MULTIS))

    def test_query_ignores_future_and_explains_logit(self):
        batch = collate_prefixes(self.examples[:2], "shanghai")
        query = self.model.encode_query(batch)
        logits = self.model(batch)
        scores, bias, names = self.model.explain_one(query[0], int(batch.y[0]))
        self.assertEqual(len(names), 17)
        self.assertEqual(names[-1], "user")
        total = scores.sum() + bias
        self.assertTrue(torch.allclose(total, logits[0, int(batch.y[0])], atol=1e-4))
        self.assertEqual(query.shape[-1], 128)
        again = self.model.encode_query(batch)
        self.assertTrue(torch.allclose(query, again))

    def test_gates_start_open(self):
        for gate in self.model.blocks.gate:
            self.assertEqual(float(gate.weight.detach().abs().sum()), 0.0)
            self.assertEqual(float(gate.bias.detach().abs().sum()), 0.0)
        self.assertEqual(float(self.model.user_gate.weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(self.model.user_gate.bias.detach().abs().sum()), 0.0)

    def test_sources_do_not_cross_and_attention_is_causal(self):
        example = max(self.examples, key=lambda item: len(item["poi"]))
        self.assertGreaterEqual(len(example["poi"]), 2)
        batch = collate_prefixes([example], "shanghai")
        _, before = self.model.encoder(batch, return_states=True)
        query = self.model.encode_query(batch)
        mutated = collate_prefixes([example], "shanghai")
        mutated.poi = mutated.poi.clone()
        last = int(mutated.poi[0, -1])
        mutated.poi[0, -1] = 1 if last != 1 else 2
        _, after = self.model.encoder(mutated, return_states=True)
        self.assertTrue(torch.allclose(before["P"][:, :-1], after["P"][:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(before["P"][:, -1], after["P"][:, -1], atol=1e-5))
        for name in ("C", "T", "L"):
            self.assertTrue(torch.allclose(before[name], after[name], atol=1e-6))
        query2 = self.model.encode_query(mutated)

        def sl(name):
            start = 0
            for spec in self.model.signature["blocks"]:
                width = spec["width"]
                if spec["name"] == name:
                    return slice(start, start + width)
                start += width
            raise AssertionError(name)

        self.assertTrue(torch.allclose(query[:, sl("TL")], query2[:, sl("TL")], atol=1e-5))
        self.assertTrue(torch.allclose(query[:, sl("C")], query2[:, sl("C")], atol=1e-5))
        self.assertFalse(torch.allclose(query[:, sl("P")], query2[:, sl("P")], atol=1e-5))

    def test_user_block_difference_and_unknown_user(self):
        base = self.examples[0]
        known = dict(base)
        other = dict(base)
        unknown = dict(base)
        known["uid"] = 1
        other["uid"] = 2
        unknown["uid"] = 0
        known["event_key"] = "a"
        other["event_key"] = "b"
        unknown["event_key"] = "c"
        pair = collate_prefixes([known, other], "shanghai")
        query = self.model.encode_query(pair)
        self.assertTrue(torch.allclose(query[0, :112], query[1, :112], atol=1e-5))
        logits = query @ self.model.W.T + self.model.b
        delta = (query[1, 112:] - query[0, 112:]) @ self.model.W[:, 112:].T
        self.assertTrue(torch.allclose(logits[1] - logits[0], delta, atol=1e-4))
        mixed = collate_prefixes([known, unknown], "shanghai")
        mixed_q = self.model.encode_query(mixed)
        self.assertTrue(torch.allclose(mixed_q[0, :112], mixed_q[1, :112], atol=1e-5))
        self.assertTrue(torch.allclose(mixed_q[1, 112:], torch.zeros(16), atol=1e-6))

    def test_mechanism_table(self):
        # Same history. User block is (1, 0, ...) or (0, 1, ...). Venue user weights use the first two dims.
        history = {"theatre": 1.10, "breakfast": 1.25}
        theatre_w = torch.tensor([0.6, -0.1])
        breakfast_w = torch.tensor([0.0, 0.5])
        users = {"A": torch.tensor([1.0, 0.0]), "B": torch.tensor([0.0, 1.0]), "none": torch.tensor([0.0, 0.0])}
        scores = {
            name: (
                history["theatre"] + torch.dot(vector, theatre_w).item(),
                history["breakfast"] + torch.dot(vector, breakfast_w).item(),
            )
            for name, vector in users.items()
        }
        self.assertAlmostEqual(scores["A"][0], 1.70)
        self.assertAlmostEqual(scores["A"][1], 1.25)
        self.assertAlmostEqual(scores["B"][0], 1.00)
        self.assertAlmostEqual(scores["B"][1], 1.75)
        self.assertGreater(scores["A"][0], scores["A"][1])
        self.assertGreater(scores["B"][1], scores["B"][0])
        self.assertGreater(scores["none"][1], scores["none"][0])

    def test_prior_ignores_user_columns(self):
        teacher = torch.full((self.vocab.n_poi, 26), 1.0 / 26)
        prior = TorchPrior(teacher, torch.ones(self.vocab.n_poi), torch.ones(self.vocab.n_poi, dtype=torch.bool), 0)
        with torch.no_grad():
            self.model.W.zero_()
            self.model.W[:, :12] = 0.2
            self.model.W[:, 12:20] = 1.0
            self.model.W[:, 112:] = 3.0
        labels = torch.tensor([0, 1])
        first = prior_loss(self.model.W, labels, prior, self.model.widths, self.decoder)
        modified = self.model.W.detach().clone()
        modified[:, 112:] += 1.0
        second = prior_loss(modified, labels, prior, self.model.widths, self.decoder)
        self.assertTrue(torch.allclose(first, second))
        prediction = predicted_surd(self.model.W[:, :112], self.model.widths, self.decoder)
        self.assertTrue(torch.allclose(prediction.sum(-1), torch.ones(self.vocab.n_poi), atol=1e-5))
        shares, _ = history_shares(self.model.W[:, :112], self.model.widths)
        self.assertTrue(torch.allclose(prediction[:, 4:15].sum(-1), shares[:, 0], atol=1e-5))
        self.model.zero_grad()
        self.decoder.zero_grad()
        first.backward()
        self.assertTrue(torch.all(self.model.W.grad[:, 112:] == 0))
        self.assertIsNone(self.model.encoder.poi.weight.grad)
        self.assertGreater(float(self.decoder.linear.weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.model.W.grad[:, :112].abs().sum()), 0.0)
        blank = TorchPrior(teacher, torch.ones(self.vocab.n_poi), torch.zeros(self.vocab.n_poi, dtype=torch.bool), 0)
        self.assertEqual(float(prior_loss(self.model.W, labels, blank, self.model.widths, self.decoder)), 0.0)

    def test_training_step_matches_cross_entropy(self):
        batch = collate_prefixes(self.examples[:4], "shanghai")
        teacher = torch.full((self.vocab.n_poi, 26), 1.0 / 26)
        prior = TorchPrior(teacher, torch.ones(self.vocab.n_poi), torch.ones(self.vocab.n_poi, dtype=torch.bool), 0)
        batch.as_of[:] = 10
        prior.cutoff = 100
        _, recommendation, auxiliary = training_step(self.model, self.decoder, batch, prior, 0.1)
        self.assertTrue(torch.allclose(recommendation, F.cross_entropy(self.model(batch), batch.y)))
        self.assertEqual(float(auxiliary.detach()), 0.0)
        prior.cutoff = 0
        loss, recommendation, auxiliary = training_step(self.model, self.decoder, batch, prior, 0.1)
        self.assertGreater(float(auxiliary.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(self.model.W.grad)


class TestRanking(unittest.TestCase):
    def test_ties_and_block_topk(self):
        query = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        weight = torch.tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [0.5, 0.5],
            ]
        )
        bias = torch.zeros(4)
        scores, index = exact_blockwise_topk(query, weight, bias, k=2, chunk=1)
        full_scores = query @ weight.T + bias
        full_index = torch.arange(4).view(1, -1).expand(2, -1)
        expect_s, expect_i = scores, index
        reference_s, reference_i = _full_order(full_scores, full_index, 2)
        self.assertTrue(torch.equal(expect_i, reference_i))
        self.assertTrue(torch.equal(expect_s, reference_s))
        # Rows 0 and 1 have the same score for query 0. The smaller row wins.
        self.assertEqual(int(index[0, 0]), 0)
        ranks = true_ranks(query, weight, bias, torch.tensor([1, 2]), chunk=2)
        self.assertEqual(int(ranks[0]), 2)
        self.assertEqual(int(ranks[1]), 1)
        metrics = ranking_metrics(torch.tensor([1.0, 2.0]), ks=(1,))
        self.assertAlmostEqual(metrics["recall@1"], 0.5)
        self.assertAlmostEqual(metrics["mrr"], 0.5 * (1.0 + 0.5))
        self.assertAlmostEqual(metrics["ndcg@1"], 0.5)
        self.assertAlmostEqual(metrics["mean_rank"], 1.5)
        self.assertAlmostEqual(metrics["median_rank"], 1.5)


def _full_order(scores, indices, k):
    by_index = torch.argsort(indices, dim=-1, stable=True)
    scores = scores.gather(1, by_index)
    indices = indices.gather(1, by_index)
    by_score = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k]
    return scores.gather(1, by_score), indices.gather(1, by_score)


class TestSnapshots(unittest.TestCase):
    def test_earlier_sample_cannot_read_later_snapshot(self):
        early_vec = torch.zeros(16)
        early_vec[0] = 1.0
        late_vec = torch.zeros(16)
        late_vec[1] = 1.0
        early = Snapshot("early", "shanghai", early_vec.numpy()[None, :], {7: 0}, 2, 2, 2, "v")
        late = Snapshot("late", "shanghai", late_vec.numpy()[None, :], {7: 0}, 5, 5, 5, "v")
        unpublished = Snapshot("held", "shanghai", late_vec.numpy()[None, :], {7: 0}, 1, 1, 3, "v")
        store = SnapshotStore([early, late, unpublished])
        self.assertIsNone(store.latest("shanghai", 1))
        self.assertEqual(store.latest("shanghai", 2).snapshot_id, "early")
        # held is published by time 4, and its graph is older than early. early wins.
        self.assertTrue(unpublished.usable("shanghai", 4))
        self.assertEqual(store.latest("shanghai", 4).snapshot_id, "early")
        self.assertEqual(store.latest("shanghai", 5).snapshot_id, "late")
        config = cfg()
        rows = [row("t", 7, 1, "food", 0, source=0), row("t", 7, 2, "food", 1, source=1)]
        vocab = fit_city_vocab(rows, config)
        provider = SnapshotUserProvider(store, int(config["user_dim"]))
        with torch.no_grad():
            provider.adapter.weight.copy_(torch.eye(16))
        batch = Batch(
            poi=torch.ones(2, 2, dtype=torch.long),
            category=torch.ones(2, 2, dtype=torch.long),
            time=torch.zeros(2, 2, 6),
            loc=torch.zeros(2, 2, 8),
            valid=torch.ones(2, 2, dtype=torch.bool),
            uid=torch.zeros(2, dtype=torch.long),
            raw_user_key=[7, 7],
            as_of=torch.tensor([2, 5]),
            y=torch.zeros(2, dtype=torch.long),
            city="shanghai",
        )
        embedding, mask = provider(batch)
        self.assertEqual(float(mask[0, 0]), 1.0)
        self.assertEqual(float(mask[1, 0]), 1.0)
        self.assertTrue(torch.allclose(embedding[0], early_vec, atol=1e-5))
        self.assertTrue(torch.allclose(embedding[1], late_vec, atol=1e-5))
        too_early = Batch(
            poi=batch.poi[:1],
            category=batch.category[:1],
            time=batch.time[:1],
            loc=batch.loc[:1],
            valid=batch.valid[:1],
            uid=batch.uid[:1],
            raw_user_key=[7],
            as_of=torch.tensor([1]),
            y=batch.y[:1],
            city="shanghai",
        )
        embedding, mask = provider(too_early)
        self.assertEqual(float(mask[0, 0]), 0.0)
        self.assertTrue(torch.allclose(embedding, torch.zeros_like(embedding)))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "early.npz"
            save_snapshot(path, early)
            loaded = load_snapshot(path)
            self.assertEqual(loaded.user_to_row[7], 0)
            self.assertEqual(loaded.available_time, 2)


class TestPipeline(unittest.TestCase):
    def test_synthetic_prepare_train_eval(self):
        config = cfg()
        config["epochs"] = 1
        config["batch_size"] = 16
        splits = make_synthetic_splits(config["seed"])
        with tempfile.TemporaryDirectory() as tmp:
            manifest = prepare(config, splits, tmp)
            self.assertGreater(manifest["n_reference"], 0)
            self.assertGreater(manifest["n_prior_rows"], 0)
            self.assertEqual(manifest["conflicts"], [])
            self.assertLess(manifest["coverage"]["test"]["coverage"], 1.0)
            result = train(config, tmp, epochs=1, max_steps=2)
            self.assertTrue(Path(result["best"]).exists())
            report = evaluate(tmp, result["best"], "test")
            self.assertGreater(report["metrics"]["n"], 0)
            self.assertIn("mrr", report["metrics"])
            self.assertIn("head_poi", report["grouped"])
            self.assertGreaterEqual(report["user_vector_coverage"], 0.0)


if __name__ == "__main__":
    unittest.main()
