"""Gate, dense dictionary, exact tree grouping and checkpoint tests."""

import json

import numpy as np
import pytest
import torch

pytest.importorskip("lightgbm")
pytest.importorskip("pyarrow")
from scripts import train_route_attention as runner
from scripts import train_ppt as ppt
from src.data.ppt_full import read_events
from src.model.blocks import MULTIS, SOURCES
from src.model.full_tree import histogram, FullTree, Links, pack, unpack, fit, FIELDS


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    _, cfg, _ = runner.parse_options([], default_config=runner.HYBRID_CONFIG)
    path = ppt.build_city("beijing", runner.ROOT / "replay_data", tmp_path_factory.mktemp("gated"))
    data = ppt.FullRows(path, "beijing", "cpu", 50)
    torch.manual_seed(7)
    model = ppt.FullPPT(ppt.resolved_profile("beijing", cfg), data.sizes).eval()
    return read_events(path), data, model, cfg


def test_single_step_gates_and_p_path(real):
    model = real[2]
    blocks = model.net.blocks
    attn = blocks.seq_xattn
    assert attn.query_residual and blocks.packed_xattn
    gen = torch.Generator().manual_seed(24)
    proj = {s: torch.randn(2, 1, 16, generator=gen, requires_grad=True) for s in SOURCES}
    mask = torch.ones(2, 1, dtype=torch.bool)
    ref = torch.randn(2, 1, 16, generator=gen)
    for name in MULTIS:
        seq = attn(proj, name, mask, torch.zeros_like(ref))
        grads = torch.autograd.grad(
            (ref * seq).sum(), [proj[name[0]], attn.xq.weight, attn.xk.weight, attn.xv.weight]
        )
        assert all(torch.isfinite(g).all() and g.abs().sum() > 1e-7 for g in grads), name

    # Isolate just the PC interaction. No P-only or base block to mask the original bug.
    def pc_grad():
        out = attn(proj, "PC", mask, torch.zeros_like(ref))
        return torch.autograd.grad((ref * out).sum(), [proj["P"], attn.xq.weight, attn.xk.weight])

    try:
        attn.query_residual = False
        assert all(g.abs().max() == 0 for g in pc_grad())
    finally:
        attn.query_residual = True
    assert all(g.abs().sum() > 0 for g in pc_grad())


def test_packed_equal_for_one_and_mixed_lengths(real):
    _, data, model, _ = real
    net = model.net
    for lengths in [[1, 1], [1, 2, 5]]:
        t = max(lengths)
        valid = torch.arange(t) >= t - torch.tensor(lengths)[:, None]
        d = net.blocks.to_interaction["P"].in_features
        states = {s: torch.randn(len(lengths), t, d, requires_grad=True) for s in SOURCES}

        def evaluate(packed):
            net.set_fast_xattn(packed)
            pieces, _, _ = net.blocks.forward_sequence(states, valid)
            loss = pieces[5][0, 0]
            attn = net.blocks.seq_xattn
            grads = torch.autograd.grad(loss, [states["P"], attn.xq.weight, attn.xk.weight])
            assert all(g.abs().sum() > 0 for g in grads)
            return torch.cat(pieces, 1), grads

        ref = evaluate(False)
        fast = evaluate(True)
        torch.testing.assert_close(fast, ref, atol=2e-6, rtol=1e-5)
        if t > 1:
            torch.testing.assert_close(fast[1][0][0, :-1], torch.zeros_like(fast[1][0][0, :-1]))


def test_histogram_matches_dense_no_truncation(real):
    events, data, model, cfg = real
    keys, pos, neg = histogram(data, model, events, 100)
    assert pos.sum() == 400 and neg.sum() == 400 * 372
    assert len(keys) == len(np.unique(keys))
    string, _ = fit(data, model, events, cfg)
    tree = FullTree(string)
    pairs = []
    truth = []
    stream = Links(events, data.output_ids.numpy())
    for local, ix, b, _, width in data.batches(data.train, 73, True):
        features = data.signals.features(ix, b, width, model.net.candidate_signals)
        matrix = pack(features, data, ix, b, stream, data.q_np[data.train[local]])
        pairs.extend(matrix.flatten())
        truth.extend(matrix[np.arange(len(ix)), data.labels[ix].numpy()])
        expected = tree.tree.predict(
            unpack(matrix.ravel()).astype("f"), raw_score=True, num_threads=1
        )
        np.testing.assert_allclose(tree.predict(matrix).ravel(), expected, rtol=1e-6, atol=1e-6)
    ids, n = np.unique(pairs, return_counts=True)
    np.testing.assert_array_equal(keys, ids)
    np.testing.assert_array_equal(pos + neg, n)
    np.testing.assert_array_equal(
        pos, np.bincount(np.searchsorted(keys, truth), minlength=len(keys))
    )


def test_tree_cutoff_excludes_ties_and_future():
    # Test observation at 2, Validation at 3, Train query at 5. All splits are on one tape.
    a = dict(
        t=np.array([1, 5, 2, 3, 5, 6]),
        u=np.array([0] * 6),
        p=np.array([0, 2, 0, 1, 2, 3]),
        edge=np.array([False, True, False, True, True, True]),
        part=np.array([0, 0, 2, 1, 1, 2]),
    )

    def extract():
        out = np.zeros((1, 4), np.int64)
        Links(a, np.arange(4)).add(out, [1])
        return dict(zip((k for k, _ in FIELDS), unpack(out[0]).T))

    before = extract()
    np.testing.assert_array_equal(before["direct"], [0, 1, 0, 0])
    np.testing.assert_array_equal(before["user_count"], [2, 1, 0, 0])
    a["p"][[1, 4, 5]] = 0
    a["u"][[1, 4, 5]] = 7
    after = extract()
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def test_hybrid_end_to_end(real, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("the hybrid must not run a candidate generator")

    monkeypatch.setattr(runner, "build", fail)
    monkeypatch.setattr("src.data.attention_cache.retrieve", fail)
    root = tmp_path / "train"
    runner.main(
        [
            "--city",
            "beijing",
            "--device",
            "cpu",
            "--offline",
            "--epochs",
            "1",
            "--cache",
            str(tmp_path / "cache"),
            "--out",
            str(root),
        ],
        default_config=runner.HYBRID_CONFIG,
    )
    test = tmp_path / "test"
    monkeypatch.setattr("scripts.ppt_fusion.fit", fail)
    runner.main(["--checkpoint", str(root), "--out", str(test), "--device", "cpu"], evaluation=True)
    assert (root / "metrics.csv").read_bytes() == (test / "metrics.csv").read_bytes()
    r = json.loads((root / "beijing/report.json").read_text())
    assert r["model"] == "surd_ppt_lgbm" and r["beta"] > 0 and r["coverage"] == 1.0
    assert r["surd_ppt_lgbm"]["singleton"]["n"] == 49
    with np.load(root / "beijing/predictions.npz") as pred, np.load(
        test / "beijing/predictions.npz"
    ) as pred2:
        for field in pred.files:
            np.testing.assert_array_equal(pred[field], pred2[field])
        assert all(k in pred for k in ["ppt_top", "tree_top", "top", "rank"])
        assert pred["output_ids"].shape == (373,)

    from scripts.probe_ppt_singleton import probe

    result = probe(root / "beijing/best.pt", runner.ROOT / "replay_data", tmp_path / "cache")
    assert result["n"] == 49 and result["all_changed"] == [0, 49]
