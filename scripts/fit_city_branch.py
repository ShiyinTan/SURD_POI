#!/usr/bin/env python3
"""Fit Tokyo Depart and/or Beijing tree+preference on prepared data.

Backbone PPT weights are not updated. Artifacts write to <data>/city_branch/ by default.

  python3 scripts/fit_city_branch.py --data results/tokyo/.../prepared --city tokyo --depart
  python3 scripts/fit_city_branch.py --data results/beijing/.../prepared --city beijing --tree --pref
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.city_branch.causal import validate_history
from src.city_branch.fusion import fit_city_branch
from src.config import load_config
from src.data.massive_steps import load_examples, load_vocab


def main() -> int:
    ap = argparse.ArgumentParser(description="Fit city post-PPT branches")
    ap.add_argument("--data", required=True, help="prepared data dir with examples.pt + vocab.json")
    ap.add_argument(
        "--city",
        required=True,
        help="city name (tokyo/beijing presets; any city ok with --config for utc offset)",
    )
    ap.add_argument("--out", default=None, help="output dir (default: <data>/city_branch)")
    ap.add_argument("--depart", action="store_true", help="index training visits for chronological Depart updates")
    ap.add_argument("--tree", action="store_true", help="fit LightGBM tree")
    ap.add_argument("--pref", action="store_true", help="index training visits for as-of preference lookup")
    ap.add_argument("--all", action="store_true", help="fit depart+tree+pref (Unified four-way)")
    ap.add_argument("--weights", default=None, help="fusion YAML; fit branches with weight>0")
    ap.add_argument("--ppt-scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-trails",
        type=int,
        default=None,
        help="optional tree trail cap; omit to use all last-transfer trails",
    )
    ap.add_argument("--config", default=None, help="optional city/setting yaml for utc offset")
    args = ap.parse_args()

    weights = None
    if args.weights:
        from src.city_branch.fusion_weights import read_weights

        weights = read_weights(args.weights)
    if args.all:
        args.depart = args.tree = args.pref = True
    if weights is None and not (args.depart or args.tree or args.pref):
        # city defaults for convenience
        if args.city == "tokyo":
            args.depart = True
        elif args.city == "beijing":
            args.tree = args.pref = True
        else:
            # four-way Unified for other Massive-STEPS cities (Bandung climb etc.)
            args.depart = args.tree = args.pref = True

    data_dir = Path(args.data)
    needs_visits = args.depart or args.pref or (weights and (weights["depart"] or weights["pref"]))
    prepared_cfg = data_dir / "config.yaml"
    if needs_visits and prepared_cfg.is_file():
        validate_history(yaml.safe_load(prepared_cfg.read_text(encoding="utf-8")) or {})
    vocab = load_vocab(data_dir / "vocab.json")
    examples = load_examples(data_dir / "examples.pt", vocab.fingerprint())
    train = examples.get("train", [])
    if not train:
        raise SystemExit("no train examples")

    utc_defaults = {"tokyo": 9.0, "beijing": 8.0, "bandung": 7.0, "jakarta": 7.0}
    utc = float(utc_defaults.get(args.city, 0.0))
    if args.config:
        cfg = load_config(args.config)
        if needs_visits:
            validate_history(cfg)
        utc = float(cfg.get("utc_offset_hours", utc))
    elif args.city not in utc_defaults:
        raise SystemExit(f"--config required for city={args.city} (need utc_offset_hours)")

    signals = data_dir / "signals_train.npz"
    signals_path = signals if signals.is_file() else None
    if signals_path is None and (args.tree or (weights and weights["tree"])):
        print(f"warning: missing {signals}; tree place table will be empty", flush=True)

    out = Path(args.out) if args.out else data_dir / "city_branch"
    state = fit_city_branch(
        city=args.city,
        train_examples=train,
        n_poi=vocab.n_poi,
        n_user=vocab.n_users,
        n_cat_in=vocab.n_category_in,
        utc_offset_hours=utc,
        out_dir=out,
        fit_depart=bool(args.depart),
        fit_tree=bool(args.tree),
        fit_pref=bool(args.pref),
        ppt_scale=float(args.ppt_scale),
        seed=int(args.seed),
        weights=weights,
        max_trails=args.max_trails,
        signals_path=signals_path,
        vocab_fingerprint=vocab.fingerprint(),
    )
    report = {
        "out": str(out),
        "city": state.city,
        "use_depart": state.meta.get("use_depart", state.use_depart),
        "use_tree": state.meta.get("use_tree", state.use_tree),
        "use_pref": state.meta.get("use_pref", state.use_pref),
        "meta": state.meta,
        "n_train": len(train),
        "n_poi": vocab.n_poi,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
