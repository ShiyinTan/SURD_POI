"""Fit the city vocab, prefix examples, quantizer, and 26-d SURD prior.

    python3 scripts/prepare.py --config configs/city.yaml --out artifacts/shanghai
    python3 scripts/prepare.py --config configs/city.yaml --synthetic --out artifacts/synthetic
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data.massive_steps import (
    build_all_examples,
    fit_city_vocab,
    head_threshold,
    load_city_tabular,
    load_eval_manifest,
    reconcile_manifest,
    reference_examples,
    resolve_cutoff,
    save_examples,
    save_vocab,
    trail_key_conflicts,
    train_poi_counts,
)
from src.data.signals import build_signal_index, save_signal_index, signal_index_path
from src.data.surd import (
    build_incremental_priors,
    count_joint,
    fit_four_source_quantizers,
    make_26d_prior_from_marginals,
    save_prior,
    save_quantizer,
    smoothing_alpha_from_cfg,
)
from src.data.timed_dest import build_timed_dest_records, save_timed_dest, timed_dest_path
from src.data.synthetic import make_synthetic_splits
from src.data.user_gnn import ensure_user_gnn_snapshots
from src.evaluate import coverage_counts


def prepare(cfg, splits, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "train" not in splits:
        raise ValueError("splits need a train key")
    cfg = dict(cfg)
    vocab = fit_city_vocab(splits["train"], cfg)
    manifest_index = {}
    manifest_venues = {}
    declared = []
    if cfg["eval_targets"] == "manifest":
        manifest_index, declared, manifest_venues = load_eval_manifest(cfg["eval_manifest"], cfg["city"])
    examples, stats = build_all_examples(splits, vocab, cfg, manifest_index, manifest_venues)
    if not examples["train"]:
        raise ValueError("no closed-set training examples")
    prior_mode = str(cfg.get("surd_prior_mode", "legacy") or "legacy").lower()
    alpha = smoothing_alpha_from_cfg(cfg)
    incremental_meta = None
    if prior_mode in {"incremental", "incr", "snapshot", "segments"}:
        # Incremental: cancel fixed prior_cutoff_quantile; segment full train by time.
        quantizer, priors, incremental_meta = build_incremental_priors(
            examples["train"], vocab.n_poi, cfg
        )
        prior = priors[-1]
        cutoff = int(prior["cutoff"])
        reference = []
        for k, snap in enumerate(priors):
            save_prior(out_dir / f"prior_{k + 1:02d}.npz", snap)
        save_prior(out_dir / "prior.npz", prior)
        with open(out_dir / "prior_snapshots.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "mode": "incremental",
                    "n_snapshots": len(priors),
                    "alpha": alpha,
                    "snapshots": incremental_meta,
                },
                handle,
                indent=2,
            )
            handle.write("\n")
    else:
        cutoff = resolve_cutoff(examples["train"], cfg)
        reference = reference_examples(examples["train"], cutoff)
        quantizer = fit_four_source_quantizers(reference, cfg)
        # Rows in the fit satisfy target_time < cutoff. The loss later uses as_of >= cutoff.
        quantizer["meta"]["reference_cutoff"] = int(cutoff)
        joint = count_joint(quantizer, reference, cfg)
        prior = make_26d_prior_from_marginals(
            joint,
            vocab.n_poi,
            float(cfg["kappa_n"]),
            float(cfg["kappa_I"]),
            cutoff,
            alpha=alpha,
        )
        save_prior(out_dir / "prior.npz", prior)
    from src.data.signals import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL

    train_index = build_signal_index(
        [splits["train"]],
        vocab,
        cfg["utc_offset_hours"],
        kind="train",
        split_ids=[SPLIT_TRAIN],
    )
    save_signal_index(signal_index_path(out_dir, "train"), train_index)
    val_rows = splits.get("validation") or []
    val_index = build_signal_index(
        [splits["train"], val_rows],
        vocab,
        cfg["utc_offset_hours"],
        kind="train_val",
        split_ids=[SPLIT_TRAIN, SPLIT_VAL],
    )
    save_signal_index(signal_index_path(out_dir, "train_val"), val_index)
    test_rows = splits.get("test") or []
    # causal_index_scope=train builds the same code-path kind with train-only rows
    # (sanity: should match signals_train counts under strict_time).
    if cfg.get("causal_index_scope", "all") == "train":
        causal_groups = [splits["train"]]
        causal_split_ids = [SPLIT_TRAIN]
    else:
        causal_groups = [splits["train"], val_rows, test_rows]
        causal_split_ids = [SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST]
    causal_index = build_signal_index(
        causal_groups,
        vocab,
        cfg["utc_offset_hours"],
        kind="causal_all",
        split_ids=causal_split_ids,
    )
    save_signal_index(signal_index_path(out_dir, "causal_all"), causal_index)
    # Personal timed-destination index (always written; cheap; used when use_personal_timed).
    timed_payload = build_timed_dest_records(examples["train"], float(cfg["utc_offset_hours"]))
    save_timed_dest(timed_dest_path(out_dir), timed_payload)
    counts = train_poi_counts(examples["train"], vocab.n_poi)
    threshold = head_threshold(counts, cfg["head_quantile"])
    conflicts = trail_key_conflicts(splits)
    coverage = {
        split: coverage_counts(stats[split]["n_valid_targets"], stats[split]["n_closed"]) for split in stats
    }
    manifest_report = None
    if declared:
        flat = [example for rows in examples.values() for example in rows]
        mismatch_keys = [
            tuple(key)
            for split_stats in stats.values()
            for key in split_stats["manifest_venue_mismatch_keys"]
        ]
        manifest_report = reconcile_manifest(flat, declared, vocab, mismatch_keys)
    manifest = {
        "city": cfg["city"],
        "cutoff": cutoff,
        "head_min_count": threshold,
        "poi_train_count": counts.tolist(),
        "conflicts": conflicts,
        "stats": stats,
        "coverage": coverage,
        "manifest_report": manifest_report,
        "n_reference": len(reference) if prior_mode not in {"incremental", "incr", "snapshot", "segments"} else int(
            sum(m["n_segment"] for m in (incremental_meta or []))
        ),
        "prior_max_abs_gap": prior["max_abs_gap"],
        "n_prior_rows": int(prior["valid"].sum()),
        "vocab_fingerprint": vocab.fingerprint(),
        "test_context": cfg.get("test_context", "train"),
        "causal_train_val_mode": cfg.get("causal_train_val_mode", "include_all"),
        "causal_apply_to_train": bool(cfg.get("causal_apply_to_train", False)),
        "causal_index_scope": cfg.get("causal_index_scope", "all"),
        "causal_widen_history": bool(cfg.get("causal_widen_history", True)),
        "protocol": cfg.get("protocol", "sthgcn"),
        "remove_unseen_user_poi": bool(cfg.get("remove_unseen_user_poi", True)),
        "select_by": cfg.get("select_by", "test"),
        "select_metric": cfg.get("select_metric", "recall@1"),
        "surd_prior_mode": prior_mode,
        "surd_prior_improved": bool(cfg.get("surd_prior_improved", False)),
        "timed_dest_n_records": int(timed_payload.get("n_records", 0) or 0),
        "surd_alpha": alpha,
        "surd_num_segments": (
            len(incremental_meta) if incremental_meta is not None else None
        ),
        "comparability_note": (
            "causal_all is not strictly comparable to train-only protocol; "
            "closer to STHGCN static all-trajectory graph"
            if cfg.get("test_context") == "causal_all"
            else None
        ),
    }
    save_vocab(out_dir / "vocab.json", vocab)
    save_examples(out_dir / "examples.pt", examples, vocab.fingerprint())
    save_quantizer(out_dir / "quantizer.npz", quantizer)
    # prior.npz already written above for both legacy and incremental paths.
    # Train-only user–user graph for user_mode: gnn. Skipped for lookup/none.
    cfg = ensure_user_gnn_snapshots(cfg, out_dir, splits["train"], vocab)
    if cfg.get("user_mode") == "gnn":
        manifest["snapshot_dir"] = cfg["snapshot_dir"]
        manifest["user_mode"] = "gnn"
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return manifest


def main():
    parser = argparse.ArgumentParser(description="Prepare one city for SURD scoring")
    parser.add_argument("--config", default="configs/city.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.synthetic:
        splits = make_synthetic_splits(cfg["seed"])
    else:
        splits = load_city_tabular(
            cfg["dataset_id"], cfg["dataset_config"], cfg.get("revision"), cfg["category_field"]
        )
    manifest = prepare(cfg, splits, args.out)
    print(json.dumps({k: manifest[k] for k in ("cutoff", "coverage", "n_reference", "n_prior_rows", "prior_max_abs_gap", "conflicts")}, indent=2))


if __name__ == "__main__":
    main()
