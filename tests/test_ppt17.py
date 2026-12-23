"""Regression tests on real packaged Beijing and small, hand-controlled streams."""

import json
import shutil
import sys

import numpy as np
import pytest
import torch

pytest.importorskip("pyarrow")
from scripts import train_route_attention as cli
from scripts import train_ppt17 as exp
from src.data.ppt17 import NAMES, SPARSE, SparseSignals, stage
from src.data.ppt_full import build_city, read_events
from src.model.full_tree import FIELDS, SHIFT, Links, pack


def config(tmp_path):
    _, cfg, _ = cli.parse_options([], default_config=cli.DYNAMIC_CONFIG)
    assert (cfg["history"], cfg["model"]) == ("train_isolated", "ppt17_dynamic")
    cfg.update(device="cpu", raw=cli.ROOT / "replay_data", cache=tmp_path)
    return cfg


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    cfg = config(tmp_path_factory.mktemp("ppt17"))
    profile = exp.profile_for("beijing", cfg, "dynamic")
    return cfg, profile, [stage("beijing", cfg, profile, k) for k in range(3)]


def test_scope_is_physical_and_val_test_cannot_change_train(real, tmp_path):
    cfg, profile, views = real
    isolated = dict(cfg, raw=tmp_path, cache=tmp_path / "cache")
    baseline = views[0]
    for phase, part in enumerate(("train", "validation", "test")):
        # Only these files exist. Neither future splits nor their metadata may be required.
        shutil.copy(cfg["raw"] / f"tab_beijing_{part}.parquet", tmp_path)
        test = stage("beijing", isolated, profile, phase)
        assert set(read_events(test.path)["part"]) == set(range(phase + 1))
        assert len(test.rows) == [400, 40, 75][phase]
        assert test.sizes == baseline.sizes
        torch.testing.assert_close(test.output_ids, baseline.output_ids)
        assert test.path.name == views[phase].path.name
        assert np.all(test.part == phase)
        cut = np.load(test.path / "cut.npy")
        ok = test.sid_np >= 0
        assert np.all(cut[test.sid_np[ok]] < test.time[ok])
        assert build_city("beijing", tmp_path, tmp_path / "cache", 0).name == baseline.path.name
    all_train = stage("beijing", dict(isolated, history="all_target"), profile, 0)
    assert all_train.path.name == views[2].path.name != baseline.path.name
    assert all_train.sizes == baseline.sizes
    torch.testing.assert_close(all_train.y, baseline.y)
    assert (all_train.signals.stop > baseline.signals.stop).any()


def test_sparse_strict_cut_and_zero_padding():
    a = dict(
        t=np.array([2, 3, 4, 5, 5, 9]),
        p=np.array([0, 1, 0, 1, 2, 2]),
        u=np.zeros(6, dtype=int),
        edge=np.array([0, 1, 1, 1, 1, 1], bool),
    )

    def build():
        return SparseSignals(a, np.arange(3), np.array([3, 1]), "cpu")

    s = build()
    assert list(s.widths) == [2, 1]
    cols, bits = s.gather(torch.arange(2), 2)
    assert bits[1, 1] == 0 and not s.decode(bits)[1, 1].any()
    assert ((bits[0, cols[0] == 1] >> SHIFT["direct"]) & 15).item() == 1
    a["p"][3:] = 0
    other = build()
    torch.testing.assert_close(other.bits, s.bits)
    torch.testing.assert_close(other.col, s.col)


def test_all_sparse_codes_match_tree_and_no_selection(real):
    _, profile, views = real
    alias = dict(
        popularity="pop",
        user_popularity="user_count",
        user_category="user_cat",
        cat_cat_transition="cat_transition",
        distance="proximity",
        knn="near",
    )
    assert len(set(NAMES)) == 16
    assert {alias.get(k, k) for k in NAMES} | {"singleton"} == set(dict(FIELDS))
    model = exp.make_model(profile, views[0].sizes)
    for d in views:
        d.prepare_sparse()
        cache = d.sparse
        d.prepare_sparse()
        assert d.sparse is cache
        links = Links(read_events(d.path), d.output_ids.numpy())
        for _, ix, b, sid, width in d.batches(d.rows, 64, training=True):
            f = list(d.signals.features(ix, b, width, model.net.candidate_signals))
            key = pack(f, d, ix, b, links, d.q_np[ix.numpy()])
            np.testing.assert_array_equal(key, pack(f, d, ix, b, None, None))
            assert key.shape == (len(ix), 373)
            np.testing.assert_array_equal(
                (key >> SHIFT["singleton"]) & 1,
                np.broadcast_to((d.true_length[ix, None] == 1).numpy(), key.shape),
            )
            col, raw = cache.gather(b.sparse_row, b.sparse_width)
            dense = torch.zeros(key.shape, dtype=torch.long).scatter_add_(1, col, raw).numpy()
            for name in SPARSE + ("user_count",):
                mask = (1 << dict(FIELDS)[name]) - 1
                np.testing.assert_array_equal(
                    (dense >> SHIFT[name]) & mask, (key >> SHIFT[name]) & mask
                )


def test_mlp_per_query_static_initialization_and_backward(real):
    cfg, profile, views = real
    data = views[0]
    data.prepare_sparse()
    torch.manual_seed(42)
    model = exp.make_model(profile, data.sizes).eval()
    torch.manual_seed(42)
    static = exp.make_model(exp.profile_for("beijing", cfg, "static"), data.sizes).eval()
    assert static.controller is None
    calls = []
    hook = model.controller.register_forward_hook(
        lambda m, args, z: calls.append((args[0].detach(), z.shape))
    )
    for _, ix, b, sid, width in data.batches(data.rows, 128, training=True):
        z = model(b, data, ix, sid, width)
        torch.testing.assert_close(z, static(b, data, ix, sid, width))
        x, shape = calls[-1]
        assert x.shape == (len(ix), 290) and shape == (len(ix), 16) and z.shape == (len(ix), 373)
        torch.testing.assert_close(x[:, -1], (data.true_length[ix] == 1).float())
        torch.testing.assert_close(x[:, -2], data.true_length[ix].float().log1p())
        torch.nn.functional.cross_entropy(z, data.labels[ix]).backward()
    hook.remove()
    assert sum(len(x) for x, _ in calls) == len(data.rows)
    assert model.base.grad.isfinite().all() and (model.base.grad.abs() > 0).all()
    assert (model.controller[-1].weight.grad.abs().sum(1) > 0).all()
    opt = exp.optimizer(model, cfg)
    opt.step()
    assert model.coefficients(x[:, :-2], data.true_length[ix]).std(0).max() > 0
    sample = torch.randn(2, 288, requires_grad=True)
    model.coefficients(sample, torch.tensor([1, 4])).sum().backward()
    assert sample.grad[:, :256].abs().sum() > 0 and sample.grad[:, 256:].abs().sum() > 0


def test_default_has_no_tree_import_and_full_replay(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("shortlist or tree must never be used")

    monkeypatch.setattr("src.data.attention_cache.retrieve", forbidden)
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    root = tmp_path / "run"
    args = [
        "--device",
        "cpu",
        "--cities",
        "beijing",
        "--epochs",
        "1",
        "--offline",
        "--raw",
        str(cli.ROOT / "replay_data"),
        "--cache",
        str(tmp_path / "cache"),
    ]
    cli.main(args + ["--out", str(root)], default_config=cli.DYNAMIC_CONFIG)
    report = json.loads((root / "beijing/report.json").read_text())
    assert set(report["results"]) == {"dynamic"}
    x = np.load(root / "beijing/predictions.npz")
    assert x["weights"].shape == (75, 16) and len(x["output_ids"]) == 373
    with pytest.raises(SystemExit):
        cli.parse_options(["--checkpoint", str(root), "--history", "all_target"], evaluation=True)


def test_compare_and_replay(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    run = tmp_path / "compare"
    pred = tmp_path / "replay"
    base = [
        "--device",
        "cpu",
        "--cache",
        str(tmp_path / "cache"),
        "--offline",
        "--ablate",
        "--raw",
        str(cli.ROOT / "replay_data"),
    ]
    cli.main(
        base + ["--city", "beijing", "--model", "ppt17_compare", "--epochs", "1", "--out", str(run)]
    )
    cli.main(base + ["--checkpoint", str(run), "--out", str(pred)], evaluation=True)
    assert (run / "metrics.csv").read_bytes() == (pred / "metrics.csv").read_bytes()
    a = np.load(run / "beijing/predictions.npz")
    b = np.load(pred / "beijing/predictions.npz")
    for key in a.files:
        np.testing.assert_array_equal(a[key], b[key])
    report = json.loads((run / "beijing/report.json").read_text())
    assert set(report["results"]) == {
        "original",
        "gated",
        "static",
        "dynamic",
        "tree",
        "fusion",
        "no_cross",
    }
    assert all(m["n"] == 75 for m in report["results"].values())
    assert report["tree_histogram"]["negative"] == 400 * 372
    assert len(set(report["cache"])) == 3
    assert all(x > 0 for x in report["controller"]["std"])

    # A comparison checkpoint can be deployed without a tree or a new fit.
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    single = tmp_path / "single"
    cli.main(
        base + ["--checkpoint", str(run), "--out", str(single), "--model", "ppt17_dynamic"],
        evaluation=True,
    )
    z = np.load(single / "beijing/predictions.npz")
    assert "tree_top" not in z
    for k in ("dynamic_rank", "dynamic_top", "weights"):
        np.testing.assert_array_equal(z[k], a[k])


@torch.inference_mode()
def test_cached_router_identical_and_not_shared_across_passes(real):
    _, profile, views = real
    d = views[-1]
    d.prepare_sparse()
    m = exp.make_model(profile, d.sizes).eval()
    saved = None
    for i in range(2):
        hits = 0
        for _, ix, b, sid, width in d.batches(d.rows, 4):
            if sid < 0:
                continue
            if (m, sid) in b.inference_cache:
                hits += 1
            elif saved is not None:
                assert b.inference_cache is not saved
            z = m(b, d, ix, sid, width)
            saved = b.inference_cache
            assert (m, sid) in saved
            del b.inference_cache
            uncached = m(b, d, ix, sid, width)
            torch.testing.assert_close(z, uncached, rtol=0, atol=0)
        assert hits > 0


def test_ablation_defaults_and_stat_masks(real):
    cfg, profile, views = real
    assert cfg["surd_route"] == "both" and cfg["stat_set"] == "all" and cfg["weight_decay"] == 0
    data = views[0]
    data.prepare_sparse()
    base = exp.make_model(profile, data.sizes).eval()
    first = exp.make_model(dict(profile, stat_set="first7"), data.sizes).eval()
    new = exp.make_model(dict(profile, stat_set="new"), data.sizes).eval()
    off = exp.make_model(dict(profile, surd_route="off"), data.sizes).eval()
    sample = exp.make_model(dict(profile, surd_route="sample"), data.sizes).eval()
    cand = exp.make_model(dict(profile, surd_route="candidate"), data.sizes).eval()
    length = data.true_length[data.rows[:4]]
    query = torch.zeros(4, base.net.history_dim + base.net.user_dim)
    assert torch.equal(first.coefficients(query, length)[:, 7:], torch.zeros(4, 9))
    assert torch.equal(new.coefficients(query, length)[:, :7], torch.zeros(4, 7))
    assert torch.equal(base.coefficients(query, length), first.base.expand(4, -1))
    assert off.surd_route == "off" and sample.surd_route == "sample" and cand.surd_route == "candidate"
    _, ix, batch, sid, width = next(data.batches(data.rows, 8, training=True))
    with torch.inference_mode():
        z0 = base(batch, data, ix, sid, width)
        z_off = off(batch, data, ix, sid, width)
        z_sample = sample(batch, data, ix, sid, width)
        z_cand = cand(batch, data, ix, sid, width)
    assert z0.shape == z_off.shape == z_sample.shape == z_cand.shape
    assert not torch.equal(z0, z_off)


def test_warm_freezes_static_and_trains_only_mlp(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    base = [
        "--device",
        "cpu",
        "--cache",
        str(tmp_path / "cache"),
        "--offline",
        "--raw",
        str(cli.ROOT / "replay_data"),
    ]
    out = tmp_path / "warm"
    cli.main(
        base + ["--model", "ppt17_warm", "--city", "beijing", "--epochs", "1", "--out", str(out)]
    )
    ck = torch.load(out / "beijing/best.pt", map_location="cpu", weights_only=True)
    st = ck["models"]["static"]["state"]
    dyn = ck["models"]["dynamic"]["state"]
    assert set(dyn) - set(st) == {
        "controller.0.weight",
        "controller.0.bias",
        "controller.2.weight",
        "controller.2.bias",
    }
    for k in st:
        torch.testing.assert_close(st[k], dyn[k], rtol=0, atol=0)
    assert dyn["controller.2.weight"].abs().sum() > 0
    assert "tree" not in ck
    dest = tmp_path / "only"
    cli.main(
        base + ["--model", "ppt17_dynamic", "--checkpoint", str(out), "--out", str(dest)],
        evaluation=True,
    )
    with np.load(out / "beijing/predictions.npz") as first, np.load(
        dest / "beijing/predictions.npz"
    ) as second:
        np.testing.assert_array_equal(first["dynamic_rank"], second["dynamic_rank"])
        np.testing.assert_array_equal(first["weights"], second["weights"])
