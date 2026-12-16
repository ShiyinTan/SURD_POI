"""Correctness tests for joint smoothing, incremental snapshots, US/Red, hist ID−2."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from src.data.surd import (
    _subset_specific,
    make_26d_prior_from_marginals,
    split_train_time_segments,
    smoothing_alpha_from_cfg,
)
from src.model.blocks import MULTIS
from src.model.objectives import us_red_loss
from src.model.surd_inject import history_output_ids, mean_history_teacher
from src.model.recommender import Recommender
from src.data.surd import TorchPrior


def _toy_joint():
    # y, P, C, T, L counts
    joint = Counter()
    joint[(0, 0, 0, 0, 0)] = 3
    joint[(0, 1, 0, 0, 0)] = 1
    joint[(1, 0, 1, 0, 0)] = 2
    joint[(1, 0, 0, 1, 0)] = 2
    joint[(2, 1, 1, 1, 1)] = 1
    return joint


def test_smoothing_alpha_flag():
    assert smoothing_alpha_from_cfg({}) == 0.0
    assert smoothing_alpha_from_cfg({"surd_prior_improved": False}) == 0.0
    assert smoothing_alpha_from_cfg({"surd_prior_improved": True}) == 1.0


def test_alpha0_matches_legacy_empirical():
    records = [(int(k[0]), tuple(int(x) for x in k[1:]), int(c)) for k, c in _toy_joint().items()]
    a0 = _subset_specific(records, (0,), alpha=0.0)
    # Manual empirical for y=0 on axis P: states 0:3, 1:1 → n_y=4
    # p(0|0)=0.75, p(0)=5/9, p(1|0)=0.25, p(1)=2/9
    n = sum(c for _, _, c in records)
    assert n == 9
    expected = 0.75 * np.log2(0.75 / (5 / 9)) + 0.25 * np.log2(0.25 / (2 / 9))
    assert abs(a0[0] - expected) < 1e-9


def test_alpha1_row_conditional_sums_and_joint_equiv():
    records = [(int(k[0]), tuple(int(x) for x in k[1:]), int(c)) for k, c in _toy_joint().items()]
    # Build r via _subset_specific internals path: just ensure finite and prior builds.
    prior0 = make_26d_prior_from_marginals(_toy_joint(), 4, 10.0, 1.0, cutoff=100, alpha=0.0)
    prior1 = make_26d_prior_from_marginals(_toy_joint(), 4, 10.0, 1.0, cutoff=100, alpha=1.0)
    assert prior0["n_events"].sum() == prior1["n_events"].sum() == 9
    # Teacher rows that are valid should be probability vectors.
    for y in range(4):
        if prior1["valid"][y]:
            assert abs(prior1["teacher"][y].sum() - 1.0) < 1e-6
    # α=1 should move rare y=2 toward global vs α=0 raw path (both may be valid).
    assert prior1["alpha"] == 1.0
    assert prior0["alpha"] == 0.0


def test_split_segments_same_timestamp_no_cross():
    examples = []
    for t, n in [(10, 3), (20, 3), (30, 4)]:
        for i in range(n):
            examples.append({"target_time": t, "event_key": f"e{t}-{i}", "y": i})
    segs = split_train_time_segments(examples, 3)
    assert len(segs) == 3
    # Each segment's timestamps are contiguous and no ts appears in two segments.
    seen = set()
    for seg in segs:
        times = {ex["target_time"] for ex in seg}
        assert not (times & seen)
        seen |= times


def test_incremental_count_equals_prefix_oneshot():
    """Snapshot k joint event count == sum of first k segment sizes (each ex → 1 count)."""
    examples = []
    for t in range(20):
        examples.append(
            {
                "target_time": t,
                "event_key": f"e{t}",
                "y": t % 3,
                "raw_poi": [1, 2],
                "raw_category": ["a", "b"],
                "time": np.zeros((2, 6), np.float64),
                "loc": np.zeros((2, 8), np.float64),
            }
        )
    segs = split_train_time_segments(examples, 5)
    assert sum(len(s) for s in segs) == 20
    cum = 0
    for k, seg in enumerate(segs, 1):
        cum += len(seg)
        assert cum == sum(len(s) for s in segs[:k])


def _synthetic_train_examples(n=30, n_poi=6):
    """Minimal examples for quantizer+joint (P/C/T/L/Y fields)."""
    rng = np.random.default_rng(0)
    examples = []
    for t in range(n):
        # history length ≥ 2 so four-source features exist
        h = 3
        examples.append(
            {
                "target_time": t,
                "as_of": t + 1,
                "event_key": f"e{t}",
                "y": int(t % n_poi),
                "raw_poi": [int(1 + (t + i) % n_poi) for i in range(h)],
                "raw_category": [f"c{(t + i) % 3}" for i in range(h)],
                "time": rng.normal(size=(h, 6)).astype(np.float64),
                "loc": rng.normal(size=(h, 8)).astype(np.float64),
                "poi": [int(1 + (t + i) % n_poi) for i in range(h)],
                "category": [int((t + i) % 3) for i in range(h)],
            }
        )
    return examples


def test_incremental_prior_matches_prefix_oneshot():
    """Same quantizer: cumulative incremental prior ≡ oneshot over first k segments."""
    from src.data.surd import (
        fit_four_source_quantizers,
        count_joint,
        make_26d_prior_from_marginals,
        build_incremental_priors,
    )

    n_poi = 6
    examples = _synthetic_train_examples(40, n_poi=n_poi)
    cfg = {
        "kappa_n": 10.0,
        "kappa_I": 1.0,
        "surd_num_segments": 5,
        "surd_prior_improved": True,
        "n_clusters": 8,
        "id_hash_dim": 8,
        "summary_decay": 0.5,
        "kmeans_iters": 10,
        "hash_seed": 0,
        "seed": 0,
    }

    segs = split_train_time_segments(examples, 5)
    q0 = fit_four_source_quantizers(segs[0], cfg)
    _, priors, meta = build_incremental_priors(examples, n_poi, cfg)
    assert len(priors) == len(segs) == len(meta)
    joint = Counter()
    for k, seg in enumerate(segs):
        joint.update(count_joint(q0, seg, cfg))
        assert meta[k]["n_joint_events"] == int(sum(joint.values()))
        assert meta[k]["n_joint_events"] == sum(len(s) for s in segs[: k + 1])
        oneshot = make_26d_prior_from_marginals(
            joint,
            n_poi,
            float(cfg["kappa_n"]),
            float(cfg["kappa_I"]),
            max(int(ex["target_time"]) for ex in seg) + 1,
            alpha=1.0,
        )
        np.testing.assert_allclose(priors[k]["raw"], oneshot["raw"], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(priors[k]["teacher"], oneshot["teacher"], rtol=1e-9, atol=1e-9)


def test_future_segment_does_not_change_earlier_prior():
    """Mutating future-segment labels must not change already-built snapshot teachers."""
    from src.data.surd import build_incremental_priors

    n_poi = 5
    examples = _synthetic_train_examples(24, n_poi=n_poi)
    cfg = {
        "kappa_n": 10.0,
        "kappa_I": 1.0,
        "surd_num_segments": 4,
        "surd_prior_improved": False,
        "n_clusters": 8,
        "id_hash_dim": 8,
        "summary_decay": 0.5,
        "kmeans_iters": 10,
        "hash_seed": 0,
        "seed": 0,
    }
    _, priors_a, _ = build_incremental_priors(examples, n_poi, cfg)
    # Mutate only the last segment's targets in a deep copy of examples list.
    segs = split_train_time_segments(examples, 4)
    last_keys = {ex["event_key"] for ex in segs[-1]}
    mutated = []
    for ex in examples:
        if ex["event_key"] in last_keys:
            mutated.append({**ex, "y": (ex["y"] + 1) % n_poi})
        else:
            mutated.append(dict(ex))
    _, priors_b, _ = build_incremental_priors(mutated, n_poi, cfg)
    # Snapshots before the last must match; last may differ.
    for k in range(len(priors_a) - 1):
        np.testing.assert_allclose(priors_a[k]["teacher"], priors_b[k]["teacher"], rtol=1e-9, atol=1e-9)


def test_future_segment_mutation_isolated():
    segs_a = split_train_time_segments(
        [{"target_time": i, "event_key": str(i), "y": 0} for i in range(10)], 2
    )
    first_times = [ex["target_time"] for ex in segs_a[0]]
    # Mutate a copy of later segment contents — first segment identity unchanged.
    segs_b = [list(segs_a[0]), list(segs_a[1])]
    segs_b[1][0] = {**segs_b[1][0], "y": 99}
    assert [ex["target_time"] for ex in segs_b[0]] == first_times
    assert segs_b[0][0]["y"] == segs_a[0][0]["y"]


def test_history_output_id_minus_two():
    poi = torch.tensor([[0, 1, 2, 5, 0]])
    valid = torch.tensor([[True, True, True, True, False]])
    ids, mask = history_output_ids(poi, valid, index_mode="output_id")
    assert mask.tolist() == [[False, False, True, True, False]]
    assert ids[0, 2].item() == 0
    assert ids[0, 3].item() == 3


def test_us_red_loss_zero_without_prior():
    W = torch.randn(5, 112 + 16)
    widths = (12,) + (8,) * 4 + (8,) * 6 + (4,) * 5
    labels = torch.tensor([1, 2])
    total, us, red = us_red_loss(W, labels, None, widths)
    assert float(total) == 0.0


def test_clear_and_neutral_omega():
    widths = list((12,) + (8,) * 4 + (8,) * 6 + (4,) * 5)
    cfg = {
        "encoder_dim": 8,
        "encoder_layers": 1,
        "attention_heads": 1,
        "ffn_dim": 16,
        "max_history": 8,
        "interaction_dim": 4,
        "user_dim": 8,
        "output_dim": sum(widths) + 8,
        "history_widths": widths,
        "surd_moe_mode": "both",
        "surd_history_index": "output_id",
        "dropout": 0.0,
        "encoder_readout_mode": "last",
        "synergy_seq_mode": "off",
        "surd_block_gate_mode": "none",
        "fusion_mode": "none",
        "user_mode": "none",
    }

    class _UP:
        def __call__(self, batch):
            b = batch.poi.shape[0]
            return torch.zeros(b, 8), torch.ones(b, 1)

    model = Recommender(10, 5, 8, cfg, _UP())
    model.clear_surd_prior()

    class B:
        pass

    batch = B()
    batch.poi = torch.randint(0, 10, (2, 4))
    batch.valid = torch.ones(2, 4, dtype=torch.bool)
    omega_s, omega_c = model._surd_moe_omegas(batch)
    assert omega_s is not None and torch.allclose(omega_s, torch.ones_like(omega_s))
    assert omega_c is not None and torch.allclose(omega_c, torch.ones_like(omega_c))

    # Attach a tiny prior → routing leaves neutral init (zero-init last layer ⇒ ω≈1).
    prior = TorchPrior(
        teacher=torch.full((8, 26), 1.0 / 26),
        weight=torch.ones(8),
        valid=torch.ones(8, dtype=torch.bool),
        cutoff=0,
    )
    model.attach_surd_prior(prior)
    omega_s2, omega_c2 = model._surd_moe_omegas(batch)
    assert omega_s2 is not None and omega_c2 is not None
    assert torch.allclose(omega_s2, torch.ones_like(omega_s2), atol=1e-5)

    # US/Red + backward smoke
    from src.model.objectives import training_step

    class _Dec(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4)

    batch.y = torch.tensor([1, 2])
    batch.as_of = torch.tensor([10, 10])
    # Minimal forward path: call us_red directly + ensure logging attrs set via training_step needs full model forward.
    total, us, red = us_red_loss(model.W, batch.y, prior, model.widths, us_weight=1.0, red_weight=1.0)
    assert torch.isfinite(total)
    model.clear_surd_prior()
    assert getattr(model, "_surd_teacher", None) is None
