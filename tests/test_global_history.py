"""Behavioral checks on raw event visibility and prediction timing."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pybind11")
from scripts.global_history import build

build()
from src.city_branch.global_history import NAMES, batches, schedule, metrics, topk
from src.city_branch.global_online import Online
from src.city_branch.global_blend import Ballot
from src.data.global_replay import FIELDS, ledger
from src.data.global_prior import priors
from src.city_branch.compact_surd import compact_prior
from src.data.surd import make_26d_prior_from_marginals
from collections import Counter


def record(trail, p, t, u=5):
    return [u, trail, p, f"2013-01-01 {t:02}:00:00", "c", 35.0, 139.0]


def fixture(future=20, tied=20, early=20):
    frames = [
        [
            record("query", 10, 1),
            record("query", 20, 5),
            record("catalogue", 30, 8),
            record("future", future, 9),
        ],
        [record("v", early, 2), record("v", 10, 3), record("tie", tied, 5)],
        [record("t", 20, 4), record("outside", 900, 3, 9)],
    ]
    return ledger("unit", [pd.DataFrame(x, columns=FIELDS) for x in frames])


def run(a, path, mode):
    for s in ("train", "all"):
        np.savez(path / f"{s}_prior.npz", cut=np.empty(0, dtype="i8"), values=np.empty((0, 3, 8)))
    q = a["q"][a["part"][a["q"]] == 0]
    assert len(q) == 1
    _, ids, g, x = next(batches(a, path, q, mode))
    return ids, x


def test_train_query_reads_prior_val_and_test_and_no_future_train(tmp_path):
    a = fixture()
    ids, x = run(a, tmp_path, "all_target")
    assert ids.tolist() == [0, 1]
    assert x[1, NAMES.index("u_seen")] == 2
    assert x[1, NAMES.index("pop")] == 2
    assert x[1, NAMES.index("back")] == 1  # 20 -> 10 from the earlier validation trail
    assert x[1, NAMES.index("direct")] == 0  # no 10 -> 20 from the query itself
    assert run(a, tmp_path, "train_target")[0].tolist() == [0]
    assert run(a, tmp_path, "all_prefix")[0].tolist() == [0]
    assert len(np.unique(a["p"])) == 4  # outside train vocabulary is retained


@pytest.mark.parametrize("change", [dict(future=10), dict(tied=10)])
def test_future_or_tied_changes_do_not_affect_query(change, tmp_path):
    a, b = run(fixture(), tmp_path, "all_target"), run(fixture(**change), tmp_path, "all_target")
    for v, w in zip(a, b):
        np.testing.assert_equal(v, w)


def test_past_perturbation_does_change_features(tmp_path):
    _, a = run(fixture(), tmp_path, "all_target")
    _, b = run(fixture(early=10), tmp_path, "all_target")
    assert a[1, NAMES.index("u_seen")] - b[1, NAMES.index("u_seen")] == 1


def test_same_strict_cut_for_every_split():
    a = fixture()
    for part in range(3):
        a["part"][:] = part
        t, order = schedule(a, a["q"], "all_target")
        np.testing.assert_equal(t, a["t"][a["q"]])
        assert len(order) == len(a["p"])


def test_empty_context_never_gets_a_hit():
    top, _ = topk(np.array([-1, 2, 3]), np.array([1, 2]), np.array([1.0, 3.0, 3.0]))
    assert top[1, :2].tolist() == [2, 3]
    m = metrics(np.array([0, 3]), top)
    assert m["acc1"] == 0 and m["acc5"] == 0.5


def test_snapshot_publication_consults_train_and_held_out_arrivals():
    a = fixture()
    p = list(priors(a, True, start=1))
    assert all(x[2].shape == (3, 8) for x in p)
    assert p[0][0] < list(priors(a, False, start=1))[0][0]


def test_compact_matches_26d_reference():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 10, 400)
    codes = rng.integers(0, 4, (400, 4))
    joint = Counter(map(tuple, np.column_stack([y, codes])))
    ref = make_26d_prior_from_marginals(joint, 12, 10.0, 0.5, 10, 1.0)
    cfg = dict(kappa_n=10.0, kappa_I=0.5, n_clusters=4, surd_prior_improved=True)
    np.testing.assert_allclose(
        compact_prior(y, codes, 12, cfg), ref["teacher"] * ref["weight"][:, None], atol=2e-7
    )


def test_delayed_update_never_reads_val_test_labels():
    h = Online()
    x = np.eye(2, len(h.w))
    earlier = h.predict(300, x)
    with pytest.raises(ValueError):
        h.observe(300, x, earlier, np.array([1, 0]), 2)
    h.observe(300, x, earlier, np.array([1, 0]), 0)
    np.testing.assert_array_equal(earlier, h.predict(300, x))
    np.testing.assert_array_equal(earlier, h.predict(80000, x))
    assert not np.array_equal(h.predict(87000, x), earlier)
    assert h.last_update == 300
    with pytest.raises(ValueError):
        h.predict(10, x)


def test_ballot_union_and_zero_weight_reproduce_reference():
    b = np.arange(5)[None, :]
    f = Ballot(b, np.arange(3, 9)[None, :], -np.arange(6)[None, :].astype(float))
    np.testing.assert_array_equal(f.top(dict(first=(0, 1), rest=(0, 1))), b)
    z = f.top(f.fit(np.array([3])))
    assert len(np.unique(z)) == 5 and z[0, 0] == 3
