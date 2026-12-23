"""Model and data invariants of the integrated route/attention experiment."""

from types import SimpleNamespace
import numpy as np
import pytest
import torch

pytest.importorskip("pybind11")
pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
from scripts.global_history import build

build()
from src.data.attention_cache import CityRows, build_city, snapshot_ids
from src.data.global_replay import ROOT
from src.model.route_attention import make_config, RouteAttention, teacher_lookup, combine
from src.model.fast_xattn import fused_logits
from src.model.surd_inject import blockwise_gated_logits
from src.model.objectives import _pi_fifteen, _us_loss_rows, _red_loss_rows
from src.city_branch.global_history import metrics
from scripts.train_route_attention import predict, ranks
from src.data.sthgcn_filter import visibility, scored_positions


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    path = build_city(
        "beijing",
        ROOT / "replay_data",
        ROOT / "SURD_POI_GlobalHistory/models/all_target.txt",
        tmp_path_factory.mktemp("cache"),
    )
    return CityRows(path, "beijing", "cpu", 50)


def example(real):
    torch.manual_seed(7)
    model = RouteAttention(make_config("beijing"), real.sizes)
    _, ix, b = next(real.batches(real.train, 64, True))
    return model, b, ix


def test_history_boundaries():
    cut = np.array([5, 10, 23])
    np.testing.assert_array_equal(
        snapshot_ids(cut, np.array([3, 5, 6, 10, 11, 23, 24])), [-1, -1, 0, 0, 1, 1, 2]
    )
    table = torch.zeros(3, 4, 26)
    table[1, 1, 0] = 0.7
    table[2, 1, 1] = 0.3
    ids = torch.tensor([[-1, 1, 4]] * 3)
    h, w = teacher_lookup(table, torch.tensor([-1, 0, 1]), ids)
    assert w[0].sum() == 0 and w[:, [0, 2]].sum() == 0
    assert h[1, 1, 0] == 1 and h[2, 1, 1] == 1


def test_candidate_order_and_coverage(real):
    left = real.ids[real.test, :5].numpy()
    m = metrics(real.y[real.test].numpy(), left)
    assert (m["n"], m["hits1"], m["hits5"]) == (75, 38, 50)
    assert real.hit[real.test].sum() == 59
    assert np.all(real.part[real.train] == 0)
    assert np.all(real.part[real.val] == 1)


@pytest.mark.parametrize("widths", [(4,) * 16, (6,) + (4,) * 10 + (2,) * 5])
def test_factorized_moe_equivalence(widths):
    torch.manual_seed(4)
    n = sum(widths) + 3
    args = [
        torch.randn(*s, dtype=torch.float64, requires_grad=True)
        for s in [(8, n), (47, n), (47,), (8, 16), (47, 16)]
    ]

    def f(fn):
        z = fn(*args[:3], widths, 3, *args[3:])
        return (z, *torch.autograd.grad(z.square().mean(), args))

    for x, y in zip(f(blockwise_gated_logits), f(fused_logits)):
        torch.testing.assert_close(x, y, atol=1e-10, rtol=1e-10)


def test_fast_query_logits_and_all_gradients(real):
    model, b, ix = example(real)
    net = model.net
    teacher = torch.rand(net.W.shape[0], 26)
    net.attach_surd_prior(SimpleNamespace(teacher=teacher))
    torch.nn.init.normal_(net.surd_moe.mlp[-1].weight, std=0.01)

    def go(fast):
        net.set_fast_xattn(fast)
        net.zero_grad(set_to_none=True)
        z = net(b)
        z.square().mean().backward()
        return z.detach(), {
            k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None
        }

    ref, old = go(False)
    new, current = go(True)
    assert net.blocks.packed_xattn
    torch.testing.assert_close(ref, new, atol=2e-6, rtol=1e-5)
    assert old.keys() == current.keys()
    for k in old:
        torch.testing.assert_close(old[k], current[k], atol=1e-6, rtol=1e-4, msg=k)


def test_original_redundancy_and_synergy_math(real):
    model, b, ix = example(real)
    y = real.y[ix]
    sid = real.sid[ix]
    t, w = teacher_lookup(real.atoms, sid, y[:, None])
    pi = _pi_fifteen(model.net.W[y, :256], model.net.widths)
    ref = ((_us_loss_rows(t[:, 0], pi) + _red_loss_rows(t[:, 0], pi)) * w.flatten()).mean()
    torch.testing.assert_close(ref, model.regularizer(y, sid, real.atoms))


def test_no_label_input_and_gradient_reaches_xattn_and_router(real):
    model, b, ix = example(real)
    inputs = (b, real.ids[ix], real.context[ix], real.sid[ix], real.atoms)
    assert b.y is None
    z = model(*inputs)
    b.y = torch.full_like(real.y[ix], -123)
    torch.testing.assert_close(z, model(*inputs))
    logits = combine(real.z[ix], z, real.ids[ix], 1.0)
    target = (real.ids[ix] == real.y[ix, None]).long().argmax(1)
    torch.nn.functional.cross_entropy(logits, target).backward()
    for p in (
        model.net.blocks.seq_xattn.xq.weight,
        model.net.blocks.seq_xattn.xv.weight,
        model.net.surd_moe.mlp[-1].weight,
        model.net.encoder.poi.weight,
        model.context.weight,
    ):
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    model.eval()
    assert not torch.allclose(z, model(*inputs, drop_cross=True))


def test_prefix_excludes_target_and_batch_padding(real):
    model, b, ix = example(real)
    r = real.q[ix]
    assert (b.as_of < real.stamps[r]).all()
    assert (b.poi[:, -1] == real.poi[r - 1]).all()
    assert (b.valid.sum(1) == real.lengths[ix]).all()
    one = predict(model, real, real.test, 1)
    many = predict(model, real, real.test, 64)
    np.testing.assert_allclose(one[2], many[2], atol=2e-6, rtol=1e-5)
    assert ranks(many, 0)[0]["hits1"] == 38


def test_sthgcn_filter_use_rank_two_and_later_train_rows():
    # POI 0 occurs in Train only as a first step. User 2 has no usable Train row.
    # A prior held-out observation of POI 0 must not make it a scoring candidate.
    a = dict(
        u=np.array([0, 0, 1, 1, 2, 0, 0, 0, 0, 2, 2]),
        p=np.array([0, 1, 1, 2, 2, 0, 0, 0, 2, 2, 1]),
        part=np.array([0, 0, 0, 0, 0, 1, 1, 2, 2, 2, 2]),
        t=np.array([1, 3, 1, 5, 1, 6, 7, 8, 9, 8, 9]),
        slot=np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1]),
        trip=np.array([0, 0, 1, 1, 2, 3, 3, 4, 4, 5, 5]),
        valid=np.ones(11, dtype=bool),
        n_train_user=3,
        n_train_poi=3,
    )
    keep, allowed, first, audit = visibility(a)
    assert np.flatnonzero(keep).tolist() == [1, 3, 8]
    assert allowed.tolist() == [False, True, True]
    assert audit["test"]["unseen_user"] == 1
    assert audit["validation"]["unseen_poi_after_user"] == 1
    ids = np.array([-1, 0, 1, 2, 2])
    ok = scored_positions(ids, np.array([0, 0, 0, 0, 1]), np.array([1, 2]), allowed, first)
    assert ok.tolist() == [False, False, False, False, True]


def test_sthgcn_beijing_counts(real):
    assert real.audit["train_pois"] == 373 and real.audit["raw_train_pois"] == 498
    assert real.audit["test"] == dict(before=115, unseen_user=0, unseen_poi_after_user=40, kept=75)
    assert len(real.val) == 40
    assert real.audit["rejected_candidate_rows"] > 0
    assert torch.isneginf(real.z[real.ids < 0]).all()


def test_scoring_never_promotes_invisible_or_missing_ids(monkeypatch):
    import src.data.attention_cache as module

    a = dict(t=np.array([3, 8, 10]), p=np.array([0, 1, 2]))

    def dummy(*args):
        # Query 0 has no eligible ID, query 1 has 2. Invalid rows have much higher scores.
        x = np.zeros((5, len(module.NAMES)), dtype="f")
        x[:, 0] = [50.0, 100.0, 3.0, 2.0, 99.0]
        yield np.array([0, 1]), np.array([-1, 0, 2, 1, 0]), np.array([2, 3]), x

    monkeypatch.setattr(module, "batches", dummy)
    monkeypatch.setattr(
        module,
        "visibility",
        lambda _: (None, np.array([False, True, True]), np.array([3, 8, 5]), {}),
    )

    class Model:
        def predict(self, x, **kwargs):
            assert x[:, 0].tolist() == [3.0, 2.0]
            return x[:, 0]

    ids, z, _, _ = module.retrieve(a, None, np.array([1, 2]), Model(), 5)
    assert ids.tolist() == [[-1] * 5, [2, 1, -1, -1, -1]]
    assert np.isneginf(z[0]).all()
