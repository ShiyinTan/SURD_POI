"""Preflight and result checks for the global history CLI."""

import csv
import json
from importlib.metadata import version
from pathlib import Path
import sys
import numpy as np


def validate(args, cities, parts):
    if args.frozen and (args.tune_test or not args.base):
        raise ValueError("frozen weights require base and tune_test=false")
    if args.models and (args.training or args.train_device != "cpu"):
        raise ValueError("models replays saved trees, use train.yaml for training options")
    for key in ("batch_size", "chunk_rows"):
        if type(getattr(args, key)) is not int or getattr(args, key) < 1:
            raise ValueError(f"{key} must be a positive integer")
    if args.out and args.out.exists() and not args.check:
        raise FileExistsError(
            f"{args.out} exists. Omit --out with --config or use a new directory."
        )
    paths = []
    if args.raw:
        paths.extend(args.raw / f"tab_{city}_{part}.parquet" for city in cities for part in parts)
    elif not args.check:
        import datasets  # optional dependency for direct Hub access
    if args.models:
        paths.extend(args.models / (m + ".txt") for m in args.modes)
    if args.base:
        paths.extend(args.base / (city + ".npz") for city in cities)
    for path in [*paths, args.frozen, args.reference]:
        if path and not path.is_file():
            raise FileNotFoundError(
                f"{path} missing. Run python scripts/fetch_replay_data.py from the repository root, "
                "or set the data and model paths in the YAML."
            )
    if args.frozen:
        frozen = json.loads(args.frozen.read_text())
        if set(cities) - set(frozen):
            raise ValueError("missing city in frozen weights")
        return frozen
    return {}


def preflight(args, names):
    import lightgbm as lgb
    import torch
    from src.city_branch.global_device import TorchForest, probe_cuda_training

    info = {
        name: version(name)
        for name in (
            "torch",
            "numpy",
            "pandas",
            "pyarrow",
            "pybind11",
            "lightgbm",
            "scipy",
            "pyyaml",
        )
    }
    info.update(python=sys.version.split()[0], torch_cuda=torch.version.cuda)
    if args.device != "cpu":
        info["gpu"] = torch.cuda.get_device_name(args.device)
    print("Environment", info, flush=True)
    if args.train_device != "cpu":
        probe_cuda_training(args.train_device)
    if args.models:
        for mode in args.modes:
            model = lgb.Booster(model_file=str(args.models / (mode + ".txt")))
            if model.feature_name() != names:
                raise ValueError("tree feature mismatch")
            # Exercise actual inference even in --check mode, with zero and missing values.
            if args.check or args.device != "cpu":
                x = np.random.default_rng(0).normal(size=(256, len(names))).astype("f")
                x[0] = 0
                x[1::3, ::4] = np.nan
                z = TorchForest(model, args.device, args.chunk_rows).predict(x)
                np.testing.assert_allclose(
                    z, model.predict(x, raw_score=True, num_threads=1), rtol=0, atol=1e-12
                )
                print(f"{mode}: {model.num_trees()} trees, {model.num_feature()} features OK")
    return info


def report(rows, reference):
    if reference:

        def key(row):
            return tuple(row[k] for k in ("city", "split", "history", "model"))

        with Path(reference).open(newline="") as f:
            ref = {key(r): r for r in csv.DictReader(f)}
        for row in rows:
            expected = ref.get(key(row))
            if expected is None:
                raise ValueError(f"missing reference for {key(row)}")
            for k in ("n", "hits1", "hits5", "acc1", "acc5", "ndcg5", "covered", "seen"):
                if k in row and not np.isclose(float(expected[k]), row[k], rtol=0, atol=1e-12):
                    raise ValueError(
                        f"mismatch {key(row)} {k}: expected {expected[k]}, got {row[k]}"
                    )
        print(f"Reference OK: {len(rows)} metric rows", flush=True)
    for model in ("all_target", "blend_val", "blend_test"):
        values = [
            r
            for r in rows
            if r["model"] == model and r["history"] == "all_target" and r["split"] == "test"
        ]
        if values:
            scores = " / ".join(
                f"{100*np.mean([r[k] for r in values]):.2f}%" for k in ("acc1", "acc5", "ndcg5")
            )
            label = " (exploratory, selected on test)" if model == "blend_test" else ""
            print(
                f"{model}{label}: {len(values)} cities, macro Acc@1 / Acc@5 / NDCG@5 = {scores}, "
                f"top1 {sum(r['hits1'] for r in values)}/{sum(r['n'] for r in values)}"
            )
