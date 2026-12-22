"""Standalone historical controls and frozen replays. Use train.py for the full-dictionary default."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"


def build():
    """Build the pybind11 index locally. Avoid shipping a platform-specific binary."""
    folder = ROOT / "src/city_branch"
    source = folder / "global_stream.cpp"
    module = folder / ("_global_stream" + sysconfig.get_config_var("EXT_SUFFIX"))
    if module.exists() and module.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    import pybind11
    import shutil

    if shutil.which(os.environ.get("CXX", "c++")) is None:
        raise RuntimeError("C++17 compiler missing. Install g++/build-essential or set CXX.")
    if not (Path(sysconfig.get_paths()["include"]) / "Python.h").is_file():
        raise RuntimeError("Python.h missing. Install matching Python development headers.")

    flags = [
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-I" + sysconfig.get_paths()["include"],
        "-I" + pybind11.get_include(),
    ]
    if sys.platform == "darwin":
        flags += ["-undefined", "dynamic_lookup"]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        binary = Path(tmp) / module.name
        subprocess.run(
            [os.environ.get("CXX", "c++"), *flags, str(source), "-o", str(binary)], check=True
        )
        binary.replace(module)
    importlib.invalidate_caches()


def run(args):
    from src.city_branch.global_device import resolve_device
    from src.data.global_replay import REVISIONS, PARTS, prepare, audit
    from scripts.global_repro import validate, preflight, report

    args.device = resolve_device(args.device)
    args.train_device = resolve_device(args.train_device)

    if args.tune_test and args.base is None:
        raise ValueError("--tune-test applies only to optional --base reranking")
    if args.base and "all_target" not in args.modes:
        raise ValueError("all_target required for reranking")
    cities = sorted(set(args.cities or REVISIONS))
    if set(cities) - set(REVISIONS):
        raise ValueError("unknown city")
    if not args.models and args.base and cities != sorted(REVISIONS):
        raise ValueError("the archived comparison uses the shared 15-city model")
    frozen = validate(args, cities, PARTS)
    build()
    from src.city_branch.global_history import train, evaluate, TRAIN_DEFAULTS, NAMES
    from src.data.global_prior import save_priors, CFG

    if not isinstance(args.training, dict) or set(args.training) - set(TRAIN_DEFAULTS):
        raise ValueError("invalid training settings; see configs/global/train.yaml")
    training = {} if args.models else {**TRAIN_DEFAULTS, **args.training}
    for key, value in training.items():
        if (
            type(value) not in (int, float)
            or type(TRAIN_DEFAULTS[key]) is int
            and type(value) is not int
            or value < 0
            or (
                value == 0
                and key
                not in (
                    "limit",
                    "seed",
                    "sample_seed",
                    "lambda_l2",
                    "min_sum_hessian_in_leaf",
                    "max_delta_step",
                    "min_data_in_leaf",
                )
            )
        ):
            raise ValueError(f"invalid training.{key}")
    info = preflight(args, NAMES)
    print(
        "Scoring:",
        args.device,
        "Training:",
        "frozen" if args.models else args.train_device,
        "Cities:",
        len(cities),
        "Modes:",
        args.modes,
        flush=True,
    )
    if args.check:
        print("Preflight passed. No data was processed.")
        return
    out = args.out or Path("artifacts") / ("global_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print("Output:", out.resolve(), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "cache"
    dest = out / "results"
    models = args.models or out / "models"
    meta = {}
    for i, c in enumerate(cities, 1):
        print(f"[{i}/{len(cities)}] CPU: events and SURD priors for {c}", flush=True)
        path = cache / c
        a = prepare(c, path, args.raw)
        meta[c] = audit(a)
        save_priors(a, path, sorted({mode.split("_")[0] for mode in args.modes}))
        del a
    (out / "audit.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "run.json").write_text(
        json.dumps(
            dict(
                cities=cities,
                args={**vars(args), "out": out},
                training=training,
                surd=CFG,
                environment=info,
                frozen_weights={c: frozen[c] for c in cities} if frozen else {},
                uses_test_selected_weights=args.tune_test
                or any("test" in frozen[c] for c in cities if c in frozen),
                modes=args.modes,
                revisions={c: REVISIONS[c] for c in cities},
                trained_here=not bool(args.models),
                online=args.online,
                blend=bool(args.base),
                test_tuning=args.tune_test,
            ),
            indent=2,
            default=str,
        )
        + "\n"
    )
    if not args.models:
        for mode in args.modes:
            train(cache, models, cities, mode, train_device=args.train_device, **training)
    for i, city in enumerate(cities, 1):
        for mode in args.modes:
            print(
                f"[{i}/{len(cities)}] {city} {mode}: CPU retrieval, {args.device} tree scoring",
                flush=True,
            )
            evaluate(
                cache,
                models,
                dest,
                city,
                mode,
                compare_fixed="all_target" in args.modes,
                device=args.device,
                batch_size=args.batch_size,
                chunk_rows=args.chunk_rows,
            )
            if args.online and mode in ("train_target", "all_target"):
                from src.city_branch.global_online import prequential

                prequential(cache / city, dest / city, mode)
        if args.base:
            from src.city_branch.global_blend import blend

            blend(dest / city, args.base / (city + ".npz"), args.tune_test, frozen=frozen.get(city))
    from scripts.global_summary import summarize

    report(summarize(out), args.reference)
    print("Saved", (out / "metrics.csv").resolve())


def parse_args(argv=None):
    import yaml

    modes = ["train_prefix", "train_target", "all_prefix", "all_target"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="YAML defaults; CLI options take precedence")
    p.add_argument("--check", action="store_true", help="probe runtime without preparing data")
    p.add_argument("--out", type=Path, help="new output directory (automatic with --config)")
    p.add_argument("--cities", nargs="+", help="default: all 15, e.g. beijing tokyo")
    p.add_argument("--raw", type=Path, help="local tab_CITY_SPLIT.parquet directory")
    p.add_argument("--models", type=Path, help="replay saved trees instead of fitting them")
    p.add_argument("--base", type=Path, help="optional previous fusion ballots directory")
    p.add_argument("--reference", type=Path, help="compare every metric to this CSV")
    p.add_argument("--frozen", type=Path, help="previously selected fusion weights in JSON")
    p.add_argument("--modes", nargs="+", default=modes, choices=modes)
    p.add_argument("--online", action="store_true", help="also run the forward-only linear control")
    p.add_argument(
        "--tune-test", action="store_true", help="explicit exploratory selection on test"
    )
    p.add_argument("--device", default="cpu", help="scoring: cpu, auto or cuda:N")
    p.add_argument("--train-device", default="cpu", help="native LightGBM training: cpu or cuda:N")
    p.add_argument("--chunk-rows", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=1024)
    p.set_defaults(training={})
    args = p.parse_args(argv)
    if args.config:
        cfg = yaml.safe_load(args.config.read_text())
        allowed = set(vars(args)) - {"config", "check"}
        if not isinstance(cfg, dict) or set(cfg) - allowed:
            p.error(
                f"invalid YAML keys: {set(cfg)-allowed if isinstance(cfg,dict) else 'expected mapping'}"
            )
        p.set_defaults(**cfg)
        args = p.parse_args(argv)
    if not (args.config or args.out or args.check):
        p.error("--out is required without --config")
    for key in ("out", "raw", "models", "base", "reference", "frozen"):
        value = getattr(args, key)
        if value is not None and not isinstance(value, Path):
            p.error(f"{key} must be a path or null")
    for key in ("tune_test", "online"):
        if type(getattr(args, key)) is not bool:
            p.error(f"{key} must be a boolean")
    if not isinstance(args.modes, list) or not args.modes or set(args.modes) - set(modes):
        p.error("invalid modes")
    if args.cities is not None and (not isinstance(args.cities, list) or not args.cities):
        p.error("cities must be a non-empty list or null")
    if len(set(args.modes)) != len(args.modes):
        p.error("duplicate mode")
    if args.train_device == "auto":
        p.error("select --train-device cpu or cuda:N explicitly")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (
        ModuleNotFoundError,
        FileNotFoundError,
        FileExistsError,
        RuntimeError,
        ValueError,
    ) as exc:
        raise SystemExit(f"global_history: {exc}") from exc
