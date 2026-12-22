"""Run split-blind history experiments without changing existing train/evaluate defaults."""

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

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
    build()
    from src.city_branch.global_history import train, evaluate
    from src.data.global_replay import REVISIONS, prepare, audit
    from src.data.global_prior import save_priors

    if args.tune_test and args.base is None:
        raise ValueError("--tune-test applies only to optional --base reranking")
    if args.base and "all_target" not in args.modes:
        raise ValueError("all_target required for reranking")
    cities = sorted(set(args.cities or REVISIONS))
    if set(cities) - set(REVISIONS):
        raise ValueError("unknown city")
    if not args.models and args.base and cities != sorted(REVISIONS):
        raise ValueError("the archived comparison uses the shared 15-city model")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    cache = out / "cache"
    dest = out / "results"
    models = args.models or out / "models"
    meta = {}
    for c in cities:
        path = cache / c
        a = prepare(c, path, args.raw)
        meta[c] = audit(a)
        save_priors(a, path)
        del a
    (out / "audit.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "run.json").write_text(
        json.dumps(
            dict(
                cities=cities,
                modes=args.modes,
                revisions={c: REVISIONS[c] for c in cities},
                trained_here=not bool(args.models),
                online=args.online,
                blend=bool(args.base),
                test_tuning=args.tune_test,
            ),
            indent=2,
        )
        + "\n"
    )
    if not args.models:
        for mode in args.modes:
            train(cache, models, cities, mode)
    for city in cities:
        for mode in args.modes:
            evaluate(cache, models, dest, city, mode, compare_fixed="all_target" in args.modes)
            if args.online and mode in ("train_target", "all_target"):
                from src.city_branch.global_online import prequential

                prequential(cache / city, dest / city, mode)
        if args.base:
            from src.city_branch.global_blend import blend

            blend(dest / city, args.base / (city + ".npz"), args.tune_test)
    from scripts.global_summary import summarize

    summarize(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    p.add_argument("--cities", nargs="+", help="default: all 15, e.g. beijing tokyo")
    p.add_argument(
        "--raw", type=Path, help="local tab_CITY_SPLIT.parquet directory (default: pinned datasets)"
    )
    p.add_argument("--models", type=Path, help="replay trained trees instead of fitting them")
    p.add_argument("--base", type=Path, help="optional previous fusion ballots directory")
    p.add_argument(
        "--modes",
        nargs="+",
        default=["train_prefix", "train_target", "all_prefix", "all_target"],
        choices=["train_prefix", "train_target", "all_prefix", "all_target"],
    )
    p.add_argument("--online", action="store_true", help="also run the forward-only linear control")
    p.add_argument("--tune-test", action="store_true", help="explicit exploratory selection on test")
    run(p.parse_args())
