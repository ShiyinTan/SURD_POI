"""Full S_PPT dictionary, causal features, reference logits, training and checkpoint checks."""

from types import SimpleNamespace
import json
import numpy as np
import pytest
import torch

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
from scripts import train_route_attention as runner
from scripts import train_ppt as ppt
from src.data.ppt_full import HistorySignals, FullRows, build_city, read_events
from src.data.global_replay import ROOT
from src.data.sthgcn_filter import visibility
from src.model.surd_inject import blockwise_gated_logits


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    path = build_city("beijing", ROOT / "replay_data", tmp_path_factory.mktemp("ppt"))
    return read_events(path), FullRows(path, "beijing", "cpu", 50)


def profile():
    _, cfg, _ = runner.parse_options([], default_config=runner.PPT_CONFIG)
    return ppt.resolved_profile("beijing", cfg)


def test_all_ppt_profiles():
    _, cfg, cities = runner.parse_options([], default_config=runner.PPT_CONFIG)
    assert len(cities) == 15 and cfg["model"] == "ppt_full" and "tree" not in cfg
    assert cfg["epochs"] == 8 and "candidates" not in cfg
    for city in cities:
        conf = ppt.resolved_profile(city, cfg)
        assert conf["select_by"] == "val" and conf["surd_moe_mode"] == "both"
        assert conf["logit_fuse_mode"] == "norm_sum" and conf["logit_fuse_norm"] == "zscore"
        assert conf["train_targets"] == "last_only" and conf["rec_loss_mode"] == "full_ce"
        model = ppt.FullPPT(conf, dict(n_users=4, n_poi=7, n_poi_in=16, n_category_in=9))
        assert model.net.blocks.packed_xattn and model.net.W.shape == (7, 288)
        assert sum(model.net.candidate_signals.use.values()) == 7
    with pytest.raises(SystemExit):
        runner.parse_options(["--train-limit", "500"], default_config=runner.PPT_CONFIG)


def test_fixed_dictionary_no_retrieval(real):
    a, d = real
    keep, allowed, _, _ = visibility(a)
    assert (len(d.train), len(d.val), len(d.test)) == (400, 40, 75)
    assert d.sizes["n_poi"] == 373 and d.cold[d.test].sum() == 11
    np.testing.assert_array_equal(d.output_ids, np.flatnonzero(allowed))
    np.testing.assert_array_equal(d.q_np, a["q"][keep[a["q"]]])
    torch.testing.assert_close(d.output_ids[d.labels], d.y)
    times = []
    for local, ix, b, sid, width in d.batches(d.train, 64, True):
        assert (d.sid[ix] == sid).all()
        times.extend(d.time[ix.numpy()])
    assert times == sorted(times) and len(times) == len(d.train)


def test_exact_counts_against_all_split_prefix(real):
    a, d = real
    net = ppt.FullPPT(profile(), d.sizes).net
    ids = d.output_ids.numpy()
    all_seen = set()
    for _, ix, b, sid, width in d.batches(d.test, 23):
        f = dict(d.signals.features(ix, b, width, net.candidate_signals))
        assert len(f) == 7
        for j, r in enumerate(ix.tolist()):
            e = d.q_np[r]
            mask = a["t"] < a["t"][e]
            all_seen.update(a["part"][mask])
            p, u, c = a["p"], a["u"], a["c"]
            pop = np.bincount(p[mask], minlength=int(p.max()) + 1)[ids]
            user = mask & (u == u[e - 1])
            upop = np.bincount(p[user], minlength=int(p.max()) + 1)[ids]
            assert np.allclose(f["popularity"][j], np.log1p(pop))
            assert np.allclose(f["user_popularity"][j], np.log1p(upop))
            cat = d.signals.category.numpy()
            uc = np.bincount(c[user], minlength=c.max() + 1)[cat]
            edge = mask & a["edge"] & (np.roll(c, 1) == c[e - 1])
            cc = np.bincount(c[edge], minlength=c.max() + 1)[cat]
            assert np.allclose(f["user_category"][j], np.log1p(uc) * (pop > 0))
            assert np.allclose(f["cat_cat_transition"][j], np.log1p(cc) * (pop > 0))
            assert float(f["knn"][j].sum()) <= 20
            for col in f.values():
                assert (col[j, pop == 0] == 0).all()
    assert all_seen == {0, 1, 2}


def test_future_and_target_second_do_not_change_seven_signals():
    # Rows 1 and 4 share the cutoff. A second user visited the first three places earlier.
    a = dict(
        t=np.array([1, 5, 2, 3, 5, 9]),
        p=np.array([0, 1, 1, 2, 0, 3]),
        c=np.array([1, 0, 2, 0, 1, 2]),
        u=np.array([0, 0, 1, 1, 1, 1]),
        slot=np.array([0, 1, 0, 1, 2, 3]),
        edge=np.array([0, 1, 0, 1, 1, 1], bool),
        xyz=np.eye(3)[[0, 0, 1, 2, 1, 1]],
    )
    batch = SimpleNamespace(poi=torch.tensor([[2]]))
    cfg = SimpleNamespace(knn_m=2, repeat_decay=0.5, distance_km=7.0)

    def get():
        index = HistorySignals(a, np.array([1]), np.arange(4), 50, "cpu")
        return dict(index.features(torch.tensor([0]), batch, 1, cfg))

    before = get()
    a["p"][[1, 4]] = 2
    a["xyz"][[1, 4, 5]] = np.array([1.0, 0.0, 0.0])
    a["c"][[1, 4, 5]] = 1
    after = get()
    for key in before:
        torch.testing.assert_close(before[key], after[key])
    torch.testing.assert_close(
        before["popularity"], torch.log1p(torch.tensor([[1.0, 1.0, 1.0, 0.0]]))
    )
    assert before["distance"][0, 0] == 1 and before["distance"][0, 3] == 0


def test_reference_full_ppt_and_no_label_read(real):
    _, d = real
    model = ppt.FullPPT(profile(), d.sizes).eval()
    net = model.net
    _, ix, b, sid, width = list(d.batches(d.test, 32))[-1]
    assert sid >= 0
    z = model(b, d, ix, sid, width)
    assert z.shape == (len(ix), 373) and z.isfinite().all()
    x = d.atoms[sid + 1]
    teacher = torch.where(x.sum(1, True) > 0, x / x.sum(1, True).clamp_min(1e-12), d.fallback[sid])
    hist = net.surd_moe.pool_history(teacher, b.poi, b.valid, index_mode="output_id")
    sample, _ = net.surd_moe.route(hist)
    candidate, _ = net.surd_moe.route(teacher[d.output_ids])
    a = blockwise_gated_logits(
        net.encode_query(b), net.W, net.b, net.widths, net.user_dim, sample, candidate
    )
    sig = net.candidate_signals
    g = sum(getattr(sig, "scale_" + k) * v for k, v in d.signals.features(ix, b, width, sig))

    def norm(x):
        return (x - x.mean(1, True)) / x.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)

    alpha = net.logit_fuse.w_logits.softmax(0)
    torch.testing.assert_close(z, alpha[0] * norm(a) + alpha[1] * norm(g), atol=5e-6, rtol=1e-5)
    # The only data consumed by forward are the prior, output IDs and causal signal index.
    view = SimpleNamespace(
        atoms=d.atoms, fallback=d.fallback, output_ids=d.output_ids, signals=d.signals
    )
    torch.testing.assert_close(z, model(b, view, ix, sid, width))
    torch.nn.functional.cross_entropy(z, d.labels[ix]).backward()
    assert net.W.grad.abs().sum(1).gt(0).all()
    assert net.logit_fuse.w_logits.grad.abs().sum() > 0


def test_full_train_reload_and_optional_mask(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("retrieval or tree invoked")

    monkeypatch.setattr(runner, "build", fail)
    monkeypatch.setattr("src.data.attention_cache.retrieve", fail)
    root = tmp_path / "train"
    args = [
        "--city",
        "beijing",
        "--offline",
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--cache",
        str(tmp_path / "cache"),
        "--out",
        str(root),
    ]
    runner.main(args, default_config=runner.PPT_CONFIG)
    runner.main(args + ["--resume"], default_config=runner.PPT_CONFIG)
    out = tmp_path / "eval"
    runner.main(["--checkpoint", str(root), "--device", "cpu", "--out", str(out)], evaluation=True)
    assert (out / "metrics.csv").read_bytes() == (root / "metrics.csv").read_bytes()
    report = json.loads((out / "beijing/report.json").read_text())
    assert report["train_used"] == 400 and report["coverage"] == 1
    with np.load(out / "beijing/predictions.npz") as f:
        assert f["top"].shape == (75, 5) and ((f["rank"] >= 1) & (f["rank"] <= 373)).all()
        assert ((f["rank"] == 1) == (f["top"][:, 0] == f["y"])).all()
        np.savez(tmp_path / "pool.npz", ids=f["top"], key_hash=f["key_hash"], y=f["y"])
    from scripts.compare_ppt_pool import compare

    pair = compare(
        root / "beijing/best.pt",
        tmp_path / "pool.npz",
        ROOT / "replay_data",
        tmp_path / "cache",
        "cpu",
        256,
    )
    assert pair["at1"]["lost"] == pair["at5"]["lost"] == pair["at5"]["gained"] == 0


def test_linear_ranking_matches_stable_full_sort():
    rng = torch.Generator().manual_seed(0)
    scores = torch.randint(-3, 7, (37, 99), generator=rng).float()
    scores[0] = 0
    labels = torch.randint(0, 99, (37,), generator=rng)
    expected = scores.argsort(dim=1, descending=True, stable=True)
    top, rank = ppt.full_ranking(scores, labels)
    torch.testing.assert_close(top, expected[:, :5])
    torch.testing.assert_close(rank, (expected == labels[:, None]).long().argmax(1) + 1)
