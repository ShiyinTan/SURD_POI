"""Replay full S_PPT or joint checkpoints, or use --data for legacy full-vocabulary ranks.

    python3 scripts/evaluate.py --data artifacts/synthetic --ckpt artifacts/synthetic/checkpoints/best.pt
    python3 scripts/evaluate.py --data artifacts/synthetic --ckpt ... --split test
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Prepared --data directories and their full-vocabulary checkpoints retain
# the original interface. Import the shared trainer before torch initializes.
if __name__ == "__main__" and not any(arg.split("=", 1)[0] == "--data" for arg in sys.argv[1:]):
    from scripts.train_route_attention import main as experiment_main, DYNAMIC_CONFIG

    experiment_main(evaluation=True, default_config=DYNAMIC_CONFIG)
    raise SystemExit(0)

import torch

from src.data.features import FEATURE_VERSION, LOC_FIELDS, TIME_FIELDS
from src.data.signals import (
    SIGNAL_VERSION,
    load_signal_index,
    signal_index_needed,
    signal_index_path,
)
from src.data.massive_steps import load_examples, load_vocab
from src.data.surd import load_prior, torch_prior
from src.data.timed_dest import load_timed_dest, timed_dest_path
from src.evaluate import run_ranking
from src.model.blocks import MULTIS, block_signature, resolve_history_widths
from src.model.objectives import PriorDecoder
from src.model.recommender import build_recommender
from src.model.users import dumps_manifest, load_snapshot_dir


def load_for_eval(data_dir, ckpt_path):
    data_dir = Path(data_dir)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    vocab = load_vocab(data_dir / "vocab.json")
    if ckpt["vocab_fingerprint"] != vocab.fingerprint():
        raise ValueError("checkpoint vocab fingerprint != vocab.json")
    if ckpt["feature_version"] != FEATURE_VERSION:
        raise ValueError("checkpoint feature version != this code")
    if list(ckpt.get("time_fields", [])) != list(TIME_FIELDS) or list(ckpt.get("loc_fields", [])) != list(LOC_FIELDS):
        raise ValueError("checkpoint time/location columns do not match this code")
    # Must match build_recommender: history_width_profile wins over history_widths.
    expected = block_signature(resolve_history_widths(cfg), int(cfg["user_dim"]))
    if ckpt["block_signature"] != expected:
        raise ValueError("checkpoint block layout does not match its config")
    if ckpt["user_mode"] != cfg["user_mode"]:
        raise ValueError("checkpoint user_mode does not match its config")
    if signal_index_needed(cfg) and ckpt.get("signal_version") != SIGNAL_VERSION:
        raise ValueError("checkpoint signal version does not match this code; retrain")
    examples = load_examples(data_dir / "examples.pt", vocab.fingerprint())
    with open(data_dir / "manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    store = None
    graph_seconds = None
    if cfg["user_mode"] == "gnn":
        started = time.perf_counter()
        store = load_snapshot_dir(cfg["snapshot_dir"])
        graph_seconds = time.perf_counter() - started
        if dumps_manifest(store) != ckpt.get("snapshot_manifest"):
            raise ValueError("checkpoint snapshot manifest does not match snapshot_dir")
    model = build_recommender(cfg, vocab, store)
    model.load_state_dict(ckpt["model"])
    # Restore final SURD prior so bilateral routing / model_forward eval match train.
    prior_path = data_dir / "prior.npz"
    if prior_path.is_file() and hasattr(model, "attach_surd_prior"):
        model.attach_surd_prior(torch_prior(load_prior(prior_path)))
    timed_path = timed_dest_path(data_dir)
    if bool(cfg.get("use_personal_timed", False)) and timed_path.is_file() and hasattr(model, "attach_timed_dest"):
        model.attach_timed_dest(load_timed_dest(timed_path))
    # Ranking does not use the redundancy head. Loading it checks the checkpoint is complete.
    decoder = PriorDecoder(model.widths[0], len(MULTIS))
    decoder.load_state_dict(ckpt["decoder"])
    return cfg, vocab, examples, manifest, model, graph_seconds


def _attach_for_split(model, data_dir, cfg, split):
    if not signal_index_needed(cfg):
        return None
    from src.data.signals import resolve_signal_kind

    kind = resolve_signal_kind(cfg, split)
    path = signal_index_path(data_dir, kind)
    if not path.is_file():
        raise FileNotFoundError(f"missing {path.name}; run prepare.py again for this city")
    index = load_signal_index(path, kind=kind)
    if kind == "causal_all":
        index.set_query_policy(cfg.get("causal_train_val_mode", "include_all"))
    else:
        index.set_query_policy("strict_time")
    model.attach_signals(index)
    return path.name


def _load_city_branch(data_dir, cfg):
    from src.city_branch.fusion import branch_dir_from_cfg, city_branch_enabled, load_city_branch

    if not city_branch_enabled(cfg):
        return None
    directory = branch_dir_from_cfg(cfg, Path(data_dir))
    if not (directory / "meta.json").is_file():
        raise FileNotFoundError(
            f"city branch enabled but missing {directory}/meta.json; run scripts/fit_city_branch.py first"
        )
    return load_city_branch(directory, cfg)


def evaluate(data_dir, ckpt_path, split, *, fusion_weights=None, valid_positions=False):
    cfg, _vocab, examples, manifest, model, graph_seconds = load_for_eval(data_dir, ckpt_path)
    from src.city_branch.causal import TIME_POLICY
    from src.city_branch.fusion import resolve_fusion_weights
    from src.city_branch.fusion_weights import read_weights

    # Override only the post-hoc scorer. Do not replace the checkpoint config.
    if fusion_weights is not None:
        weights = read_weights(fusion_weights)
        cfg = dict(cfg, use_city_fusion=True, city_fusion_weights=weights, city_fusion_mix=None)
    active_weights = resolve_fusion_weights(cfg)
    if active_weights is not None and str(cfg.get("surd_eval_mode", "")).lower() not in {
        "model_forward", "forward", "model"
    }:
        raise ValueError("City fusion requires a model_forward checkpoint")
    if valid_positions:
        model.encoder.valid_positions = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    signal_index = _attach_for_split(model, data_dir, cfg, split)
    city_branch = _load_city_branch(data_dir, cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    metrics, grouped, timing, user_coverage = run_ranking(
        model,
        examples.get(split, []),
        manifest["poi_train_count"],
        manifest["head_min_count"],
        cfg,
        device,
        city_branch=city_branch,
    )
    if device.type == "cuda":
        timing["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    else:
        timing["peak_memory_bytes"] = None
    timing["graph_prep_seconds"] = graph_seconds
    report = {
        "split": split,
        "fusion_weights": active_weights,
        "city_branch_time_policy": TIME_POLICY if city_branch is not None and (
            city_branch.use_depart or city_branch.use_pref
        ) else None,
        "encoder_valid_positions": model.encoder.valid_positions,
        "metrics": metrics,
        "grouped": grouped,
        "user_vector_coverage": user_coverage,
        "coverage": manifest["coverage"].get(split),
        "timing": timing,
        "known_user_note": "known_user is the provider mask (a usable user vector). user_vector_coverage is that mask's mean.",
        "signal_index": signal_index,
        "test_context": cfg.get("test_context", "train"),
        "causal_train_val_mode": cfg.get("causal_train_val_mode", "include_all"),
        "causal_apply_to_train": bool(cfg.get("causal_apply_to_train", False)),
        "causal_index_scope": cfg.get("causal_index_scope", "all"),
        "causal_widen_history": bool(cfg.get("causal_widen_history", True)),
        "select_by": cfg.get("select_by", "val"),
        "comparability_note": (
            "not strictly comparable to train-only protocol; closer to STHGCN static all-trajectory graph"
            if cfg.get("test_context") == "causal_all"
            else None
        ),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate the SURD scorer on one split")
    parser.add_argument("--data", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--fusion-weights", help="Post-training fusion YAML, e.g. configs/fusion/shared.yaml")
    parser.add_argument("--valid-positions", action="store_true",
                        help="Number real steps from zero for old right-padded PPT checkpoints")
    args = parser.parse_args()
    report = evaluate(args.data, args.ckpt, args.split,
                      fusion_weights=args.fusion_weights, valid_positions=args.valid_positions)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
