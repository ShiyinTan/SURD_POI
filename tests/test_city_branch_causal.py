"""Time-cutoff regression tests for the city branches, including legacy config flags."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from scripts.run_all import can_resume_report
from scripts.tune_fusion import _cache_path, load_score_cache
from src.city_branch.causal import CausalDepart, TIME_POLICY, train_visits
from src.city_branch.departure import DepartModel
from src.city_branch.fusion import fit_city_branch, load_city_branch
from src.city_branch.runtime import apply_city_branch
from src.city_branch.user_preference import PrefEvent, UserPreference
from src.data.features import collate_prefixes


def visit(trail, t, end, src, y, *, uid=1, step=1, x=1.0):
    loc = np.zeros((1, 8), np.float32)
    loc[0, [0, 1, 6]] = [x, .001, 1]
    return dict(uid=uid, raw_user_key=str(uid), trail_id=trail, target_index=step,
                poi=np.array([src + 2]), category=np.array([2]), loc=loc,
                time=np.zeros((1, 6), np.float32), as_of=t, target_time=end,
                y=y, split="train")


def components(state, times, uid=1):
    n = len(times)
    return state.components(
        np.zeros((n, 5), np.float32), uids=np.full(n, uid), as_of=np.array(times),
        last_poi=np.full(n, 4), last_cat=np.full(n, 2),
        last_xyz=np.tile(np.array([1., .001, 0], np.float32), (n, 1)),
        last_xyz_valid=np.ones(n, bool), want=dict(depart=True, pref=True),
    )


class CausalCityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.first = visit("a", 10, 20, 0, 1)
        self.next = visit("a", 20, 30, 1, 2, step=2)
        self.later = visit("b", 40, 50, 2, 3, uid=2, x=-1.)
        self.rows = [self.later, self.next, self.first]

    def fit(self, rows, name="city_branch"):
        return fit_city_branch(city="tokyo", train_examples=rows, n_poi=5, n_user=3,
                               n_cat_in=3, utc_offset_hours=9, out_dir=self.root / name,
                               fit_depart=True, fit_pref=True)

    def test_no_future_extension_coordinate_or_other_user(self):
        # Appending a suffix must not even change the weight of the previous arrival.
        a = components(self.fit([self.first]), [9, 10, 19, 20, 29])
        b = components(self.fit(self.rows), [9, 10, 19, 20, 29, 30, 50])
        c = components(self.fit([self.first, dict(self.next, y=4),
                                 visit("b", 40, 50, 4, 2, uid=2, x=.2)]),
                       [9, 10, 19, 20, 29, 30, 50])
        for key in ("depart", "pref"):
            np.testing.assert_array_equal(a[key], b[key][:5])
            np.testing.assert_array_equal(a[key], c[key][:5])
            self.assertFalse(np.array_equal(b[key][5], c[key][5]))
        # Even a different user's changes to a shared table must wait.
        d = components(self.fit([self.next, self.first]), [30, 50])
        np.testing.assert_array_equal(d["depart"][0], b["depart"][5])
        self.assertFalse(np.array_equal(d["depart"][1], b["depart"][6]))

    def test_arrival_boundary_and_independent_pref_reference(self):
        state = self.fit(self.rows)
        times = [50, 9, 10, 19, 20, 29, 30]
        actual = components(state, times)
        for i, cutoff in enumerate(times):
            model = UserPreference(3, 5)
            model.fit([PrefEvent(1, y) for t, y in [(10, 0), (20, 1), (30, 2)] if t <= cutoff])
            np.testing.assert_array_equal(actual["pref"][i], model.M[1])
        np.testing.assert_array_equal(components(state, times, uid=0)["pref"], 0)
        for key in ("depart", "pref"):
            np.testing.assert_array_equal(actual[key][2], actual[key][3])
            self.assertFalse(np.array_equal(actual[key][3], actual[key][4]))
        changed = components(self.fit([dict(self.first, y=4)]), [19])
        for key in ("depart", "pref"):
            np.testing.assert_array_equal(changed[key][0], actual[key][3])

    def test_rewind_repeated_cutoffs_and_saved_ledger(self):
        state = self.fit(self.rows)
        times = [20, 50, 9, 40, 20, 29, 10]
        expected = components(state, times)
        loaded = load_city_branch(self.root / "city_branch")
        for i, cutoff in enumerate(times):
            result = components(loaded, [cutoff])
            for key in ("depart", "pref"):
                np.testing.assert_array_equal(expected[key][i], result[key][0])
        self.assertEqual(loaded.depart.cursor, 1)
        self.assertEqual(loaded.depart.model.poi_xyz_valid.tolist(), [True, False, False, False, False])

    def test_scheduled_replay_uses_only_query_fields_and_keeps_output_order(self):
        s = self.fit(self.rows)
        times = [50, 10, 30, 19]
        expected = components(s, times)
        queries = [visit("q", t, t + 8, 4, 0) for t in times]
        for q in queries:
            del q["y"], q["target_time"]
        s.depart.plan(queries)
        for i, cutoff in enumerate(times):
            np.testing.assert_array_equal(components(s, [cutoff])["depart"][0], expected["depart"][i])
            self.assertEqual(s.depart.cursor, 5)
        self.assertFalse(s.depart._ready)

    def test_cache_keys_include_cutoff(self):
        state = self.fit(self.rows)
        state.cache_limit_bytes = 4096
        cfg = dict(use_city_fusion=True,
                   city_fusion_weights=dict(ppt=1., depart=1., tree=0., pref=1.))

        def score(t):
            q = dict(visit("query", t, 60, 4, 2), split="test")
            batch = collate_prefixes([q], "tokyo")
            batch.y = None
            return apply_city_branch(torch.zeros(1, 5), batch, state, cfg).numpy()

        later = score(50)
        early = score(10)
        self.assertFalse(np.array_equal(later, early))
        np.testing.assert_array_equal(later, score(50))
        np.testing.assert_array_equal(early, score(10))

    def test_incomplete_history_and_shared_trail_name(self):
        rows = [self.first, dict(self.first, uid=2), visit("c", 10, 30, 3, 2, step=4)]
        v = train_visits(rows, 5, 9)
        self.assertEqual(len(v), 5)
        self.assertEqual(v["uid"][v["start"]].tolist(), [1, 2])
        for bad in [dict(self.first, split="test"), dict(self.first, hist_origin=[1]),
                    dict(self.first, target_time=9), {k:v for k,v in self.first.items() if k != "target_time"}]:
            with self.assertRaises(ValueError):
                train_visits([bad], 5, 9)

    def test_static_files_and_old_cached_scores_are_rejected(self):
        directory = self.root / "city_branch"
        directory.mkdir()
        (directory / "meta.json").write_text(json.dumps(dict(city="tokyo")))
        DepartModel(5, 3, 3).save(directory / "depart.npz")
        UserPreference(3, 5).save(directory / "preference.npy")
        for cfg in (dict(use_tokyo_depart=True), dict(use_beijing_user_pref=True)):
            with self.assertRaisesRegex(ValueError, "fit_city_branch"):
                load_city_branch(directory, cfg)
        old = self.root / "tokyo_test.npz"
        np.savez(old, meta=np.asarray("{}"))
        with self.assertRaisesRegex(ValueError, "stale"):
            load_score_cache(old)
        self.fit(self.rows)
        self.assertIsInstance(load_city_branch(directory, dict(use_tokyo_depart=True)).depart, CausalDepart)
        with self.assertRaisesRegex(ValueError, "unbounded"):
            load_city_branch(directory, dict(use_tokyo_depart=True, test_context="causal_all"))

    def test_partial_upgrade_preserves_causal_branch_and_tree_metadata(self):
        directory = self.root / "city_branch"
        directory.mkdir()
        (directory / "meta.json").write_text(json.dumps(dict(city="tokyo", use_tree=True, use_pref=True)))
        (directory / "tree.txt").write_bytes(b"tree-unchanged")
        (directory / "evidence.npz").write_bytes(b"evidence-unchanged")
        UserPreference(3, 5).save(directory / "preference.npy")
        args = dict(city="tokyo", train_examples=self.rows, n_poi=5, n_user=3,
                    n_cat_in=3, utc_offset_hours=9, out_dir=directory)
        fit_city_branch(**args, fit_depart=True)
        self.assertFalse(json.loads((directory / "meta.json").read_text())["use_pref"])
        fit_city_branch(**args, fit_pref=True)
        meta = json.loads((directory / "meta.json").read_text())
        self.assertTrue(meta["use_tree"] and meta["use_depart"] and meta["use_pref"])
        self.assertEqual((directory / "tree.txt").read_bytes(), b"tree-unchanged")
        self.assertEqual((directory / "evidence.npz").read_bytes(), b"evidence-unchanged")

    def test_mixed_visit_times_rejected_even_with_matching_counts(self):
        self.fit(self.rows)
        changed = self.fit([self.first, self.next, dict(self.later, target_time=55)], "other")
        changed.pref.save(self.root / "city_branch" / "preference.npz")
        with self.assertRaisesRegex(ValueError, "training visits differ"):
            load_city_branch(self.root / "city_branch")

    def test_resume_does_not_reuse_static_fusion_reports(self):
        old = dict(fusion_weights=dict(ppt=1., depart=2., tree=1., pref=1.))
        current = dict(old, city_branch_time_policy=TIME_POLICY)
        self.assertFalse(can_resume_report(dict(status="ok", validation=old, test=current)))
        self.assertFalse(can_resume_report(dict(status="ok", validation=current, test=old)))
        self.assertTrue(can_resume_report(dict(status="ok", validation=current, test=current)))
        self.assertTrue(can_resume_report(dict(status="ok", test=dict(fusion_weights={"tree": 1.}))))
        self.assertFalse(can_resume_report(dict(status="error")))

    def test_replay_allocates_only_used_adagrad_rows_and_matches_dense_fit(self):
        from src.city_branch.departure import DepartEvent

        state = self.fit([self.first])
        components(state, [20])
        replay = state.depart
        self.assertEqual(set(replay.acc[2]), {0})
        reference = DepartModel(5, 3, 3)
        acc = tuple(np.full_like(a, .25) for a in
                    (reference.b, reference.U, reference.P, reference.C, reference.H))
        xyz = self.first["loc"][0, :3]
        reference.poi_xyz[0] = xyz
        reference.poi_xyz_valid[0] = True
        for src, y, w in [(-1, 0, .35), (0, 1, 1.)]:
            ev = DepartEvent(1, y, w, src, 2, 3, xyz, src >= 0)
            reference.update_event(ev, acc, reference.eta0)
        for field in ("b", "U", "P", "C", "H"):
            np.testing.assert_array_equal(getattr(replay.model, field), getattr(reference, field))

    def test_cache_is_bound_to_branch_and_examples(self):
        self.fit(self.rows)
        ckpt = self.root / "best.pt"
        torch.save({"config": {}}, ckpt)
        files = ["vocab.json", "examples.pt", "city_branch/tree.txt", "city_branch/evidence.npz"]
        for name in files:
            (self.root / name).touch()

        def path():
            return _cache_path(self.root, "tokyo", "test", self.root, ckpt, None)

        first = path()
        self.assertIn(TIME_POLICY, first.parts)
        (self.root / "examples.pt").write_bytes(b"different as_of")
        second = path()
        self.assertNotEqual(first, second)
        self.fit([self.first])
        self.assertNotEqual(second, path())
