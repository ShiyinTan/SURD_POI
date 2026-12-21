#!/usr/bin/env python3
"""Post-hoc city-fusion weight sweep (Unified §8).

Caches ppt / depart / tree / pref score matrices once per city+split, then
recombines with each weight row. Does not retrain the PPT backbone.

  python3 scripts/tune_fusion.py \\
    --city tokyo --data results/tokyo/tokyo-t625-timed/prepared \\
    --ckpt results/tokyo/tokyo-t625-timed/prepared/checkpoints/best.pt \\
    --grid configs/fusion/preset_grid.yaml \\
    --out results/fusion_tune/tokyo --include-test

  # Joint Tokyo+Beijing selection (equal-city mean val NDCG@5):
  python3 scripts/tune_fusion.py \\
    --run tokyo=results/tokyo/.../prepared \\
    --run beijing=results/beijing/.../prepared \\
    --grid configs/fusion/preset_grid.yaml \\
    --out results/fusion_tune/joint --include-test

Defaults: seed=0 selection order; city fusion remains OFF in configs/city.yaml.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import _attach_for_split, _load_city_branch, load_for_eval
from src.city_branch.causal import TIME_POLICY
from src.city_branch.fusion import branch_dir_from_cfg
from src.city_branch.fusion_weights import WEIGHT_KEYS, combine, read_grid, validate
from src.city_branch.runtime import _batch_last_fields, _prefix_lists
from src.data.features import iter_batches
from src.evaluate import _ranks_from_scores, ranking_metrics

STHGCN = {
    "tokyo": {"recall@1": 0.250, "recall@5": 0.432, "ndcg@5": 0.350},
    "beijing": {"recall@1": 0.453, "recall@5": 0.640, "ndcg@5": 0.552},
}


def pct_above(value: float, baseline: float) -> float:
    return (float(value) - float(baseline)) / float(baseline) * 100.0


def _ranks_numpy(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    scores_t = torch.as_tensor(scores, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)
    return _ranks_from_scores(scores_t, labels_t).detach().cpu().numpy()


def _metrics_from_ranks(ranks: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    return ranking_metrics(torch.as_tensor(ranks, dtype=torch.float32), ks)


def _cache_path(cache_dir: Path, city: str, split: str, data_dir: Path,
                ckpt_path: Path, valid_positions: bool | None) -> Path:
    """Keep distinct query intervals, branch fits and checkpoints in separate caches."""
    cfg = torch.load(ckpt_path, map_location="cpu", weights_only=False)["config"]
    directory = branch_dir_from_cfg(cfg, data_dir)
    digest = hashlib.sha256(str(valid_positions).encode())
    sources = [Path(ckpt_path), data_dir / "examples.pt", data_dir / "vocab.json"]
    sources.extend(directory / name for name in (
        "meta.json", "depart.npz", "preference.npz", "tree.txt", "evidence.npz"
    ))
    sources.extend(p for p in (data_dir / "prior.npz", data_dir / "timed_dest.npz") if p.is_file())
    sources.extend(sorted(data_dir.glob("signals_*.npz")))
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}; rebuild the prepared data or run scripts/fit_city_branch.py --all")
        digest.update(str(path.resolve()).encode())
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
    return Path(cache_dir) / TIME_POLICY / f"{city}_{split}_{digest.hexdigest()[:20]}.npz"


def save_score_cache(cache: dict[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Pass an open handle so NumPy does not append another ".npz" to a *.tmp path.
    tmp = path.parent / f".{path.name}.partial"
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            labels=cache["labels"],
            ppt=cache["parts"]["ppt"],
            depart=cache["parts"]["depart"],
            tree=cache["parts"]["tree"],
            pref=cache["parts"]["pref"],
            topk=np.asarray(cache["topk"], dtype=np.int64),
            meta=np.asarray(
                json.dumps(
                    {
                        "time_policy": TIME_POLICY,
                        "city": cache["city"],
                        "split": cache["split"],
                        "n": cache["n"],
                        "encoder_valid_positions": cache["encoder_valid_positions"],
                        "data_dir": cache["data_dir"],
                        "ckpt": cache["ckpt"],
                    }
                )
            ),
        )
    tmp.replace(path)


def load_score_cache(path: Path) -> dict[str, Any]:
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        meta_raw = z["meta"]
        meta = json.loads(str(meta_raw.item() if getattr(meta_raw, "shape", ()) == () else meta_raw))
        if meta.get("time_policy") != TIME_POLICY:
            raise ValueError("stale fusion score cache; rebuild from timestamped branches")
        return {
            "city": meta["city"],
            "split": meta["split"],
            "n": int(meta["n"]),
            "labels": np.asarray(z["labels"], dtype=np.int64),
            "parts": {
                "ppt": np.asarray(z["ppt"], dtype=np.float32),
                "depart": np.asarray(z["depart"], dtype=np.float32),
                "tree": np.asarray(z["tree"], dtype=np.float32),
                "pref": np.asarray(z["pref"], dtype=np.float32),
            },
            "topk": tuple(int(x) for x in np.asarray(z["topk"]).tolist()),
            "encoder_valid_positions": bool(meta["encoder_valid_positions"]),
            "data_dir": meta["data_dir"],
            "ckpt": meta["ckpt"],
        }


def get_score_cache(
    city: str,
    data_dir: Path,
    ckpt_path: Path,
    split: str,
    *,
    device: torch.device,
    valid_positions: bool | None,
    cache_dir: Path | None,
    wait_seconds: float = 7200.0,
) -> dict[str, Any]:
    """Load score matrices from cache_dir if present; else build (and save)."""
    if cache_dir is None:
        return cache_parts(data_dir, ckpt_path, split, device=device, valid_positions=valid_positions)
    cache_dir = Path(cache_dir)
    path = _cache_path(cache_dir, city, split, Path(data_dir), Path(ckpt_path), valid_positions)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    if path.is_file():
        print(f"[cache] load {path}", flush=True)
        return load_score_cache(path)

    # Exclusive builder: first process creates lock; others wait for npz.
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"pid={os.getpid()} city={city} split={split}\n".encode())
        os.close(fd)
        builder = True
    except FileExistsError:
        builder = False

    if builder:
        try:
            print(f"[cache] build {city} {split} -> {path}", flush=True)
            cache = cache_parts(data_dir, ckpt_path, split, device=device, valid_positions=valid_positions)
            save_score_cache(cache, path)
            return cache
        finally:
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                pass

    deadline = time.perf_counter() + float(wait_seconds)
    print(f"[cache] wait for {path}", flush=True)
    while time.perf_counter() < deadline:
        if path.is_file():
            print(f"[cache] load {path}", flush=True)
            return load_score_cache(path)
        time.sleep(5.0)
    raise TimeoutError(f"timed out waiting for score cache {path}")


@torch.no_grad()
def cache_parts(
    data_dir: Path,
    ckpt_path: Path,
    split: str,
    *,
    device: torch.device,
    valid_positions: bool | None = None,
) -> dict[str, Any]:
    """Score ppt once and materialize all city-branch components for `split`."""
    cfg, _vocab, examples, manifest, model, _graph = load_for_eval(data_dir, ckpt_path)
    if str(cfg.get("surd_eval_mode", "")).lower() not in {"model_forward", "forward", "model"}:
        raise ValueError("City fusion tuning requires a model_forward checkpoint")
    # Force four-way components so zero-weight rows still recombine from cache.
    cfg = dict(
        cfg,
        use_city_fusion=True,
        city_fusion_weights={"ppt": 1.0, "depart": 1.0, "tree": 1.0, "pref": 1.0},
        city_fusion_mix=None,
    )
    if valid_positions is not None:
        model.encoder.valid_positions = bool(valid_positions)
    model.to(device)
    model.eval()
    _attach_for_split(model, data_dir, cfg, split)
    city_branch = _load_city_branch(data_dir, cfg)
    if city_branch is None:
        raise FileNotFoundError(f"city_branch missing under {data_dir}; fit branches first")

    ppt_rows: list[np.ndarray] = []
    depart_rows: list[np.ndarray] = []
    tree_rows: list[np.ndarray] = []
    pref_rows: list[np.ndarray] = []
    labels: list[int] = []
    split_examples = examples.get(split, [])
    if not split_examples:
        raise ValueError(f"no examples for split={split}")

    city_branch.depart.plan(split_examples)
    for batch in iter_batches(split_examples, int(cfg["batch_size"]), cfg["city"]):
        batch.to(device)
        scores = model(batch)
        uids = batch.uid.detach().cpu().numpy().astype(np.int64)
        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        last_poi, last_cat, last_xyz, last_xyz_valid = _batch_last_fields(batch)
        prefix_poi, prefix_cat, prefix_loc, prefix_valid = _prefix_lists(batch)
        trail_ids = list(batch.trail_id)
        ppt = scores.detach().cpu().numpy().astype(np.float32)
        parts = city_branch.components(
            ppt,
            uids=uids,
            last_poi=last_poi,
            last_cat=last_cat,
            as_of=as_of,
            last_xyz=last_xyz,
            last_xyz_valid=last_xyz_valid,
            want={"ppt": True, "depart": True, "tree": True, "pref": True},
            prefix_poi=prefix_poi,
            prefix_cat=prefix_cat,
            prefix_loc=prefix_loc,
            prefix_valid=prefix_valid,
            trail_ids=trail_ids,
        )
        ppt_rows.append(parts["ppt"])
        depart_rows.append(parts["depart"])
        tree_rows.append(parts["tree"])
        pref_rows.append(parts["pref"])
        labels.extend(int(y) for y in batch.y.detach().cpu().tolist())

    return {
        "city": str(cfg.get("city") or data_dir.parent.name),
        "split": split,
        "n": len(labels),
        "labels": np.asarray(labels, dtype=np.int64),
        "parts": {
            "ppt": np.concatenate(ppt_rows, axis=0),
            "depart": np.concatenate(depart_rows, axis=0),
            "tree": np.concatenate(tree_rows, axis=0),
            "pref": np.concatenate(pref_rows, axis=0),
        },
        "topk": tuple(int(k) for k in cfg.get("topk", [1, 5, 10])),
        "encoder_valid_positions": bool(model.encoder.valid_positions),
        "data_dir": str(data_dir),
        "ckpt": str(ckpt_path),
    }


def eval_weights(cache: dict[str, Any], weights: dict[str, float]) -> dict[str, float]:
    w = validate(weights)
    active = {k: cache["parts"][k] for k in WEIGHT_KEYS if w[k] > 0.0}
    if not active:
        raise ValueError("all fusion weights are zero")
    # ppt-only: combine still works; identity scale handled by combine.
    scores = combine(active, w)
    ranks = _ranks_numpy(scores, cache["labels"])
    return _metrics_from_ranks(ranks, cache["topk"])


def _selection_key(row: dict[str, Any], cities: list[str], *, select_metric: str = "ndcg@5") -> tuple:
    """Equal-city mean on ``select_metric`` (validation), then Acc@1/5/NDCG fillers, L1, lex.

    ``select_metric`` is one of ``ndcg@5`` (default), ``recall@1`` (Acc@1), ``recall@5``.
    """
    metric = str(select_metric)
    if metric not in {"ndcg@5", "recall@1", "recall@5"}:
        raise ValueError(f"unsupported select_metric {metric!r}")
    primary = [float(row["cities"][c]["validation"][metric]) for c in cities]
    a1 = [float(row["cities"][c]["validation"]["recall@1"]) for c in cities]
    a5 = [float(row["cities"][c]["validation"]["recall@5"]) for c in cities]
    ndcgs = [float(row["cities"][c]["validation"]["ndcg@5"]) for c in cities]
    w = row["weights"]
    l1 = sum(float(w[k]) for k in WEIGHT_KEYS)
    lex = tuple(float(w[k]) for k in WEIGHT_KEYS)
    # Always keep Acc@1 / Acc@5 / NDCG@5 as tie-breakers after the chosen primary.
    if metric == "ndcg@5":
        return (-float(np.mean(primary)), -float(np.mean(a1)), -float(np.mean(a5)), l1, lex)
    if metric == "recall@1":
        return (-float(np.mean(primary)), -float(np.mean(a5)), -float(np.mean(ndcgs)), l1, lex)
    return (-float(np.mean(primary)), -float(np.mean(a1)), -float(np.mean(ndcgs)), l1, lex)


def _parse_run(spec: str) -> tuple[str, Path, Path | None]:
    """city=data_dir or city=data_dir:ckpt_path."""
    if "=" not in spec:
        raise ValueError(f"--run expects city=path, got {spec!r}")
    city, rest = spec.split("=", 1)
    city = city.strip().lower()
    if ":" in rest and not rest.startswith("/"):
        # rare; prefer explicit --ckpt via trailing :absolute
        pass
    parts = rest.split(":", 1)
    data = Path(parts[0]).expanduser().resolve()
    ckpt = Path(parts[1]).expanduser().resolve() if len(parts) == 2 else None
    return city, data, ckpt


def main() -> int:
    ap = argparse.ArgumentParser(description="Sweep city-fusion weights on cached branch scores")
    ap.add_argument("--grid", default="configs/fusion/preset_grid.yaml")
    ap.add_argument("--out", required=True, help="output directory under results/")
    ap.add_argument("--split", default="validation", help="selection split (default validation)")
    ap.add_argument("--include-test", action="store_true", help="also score selected + full grid on test")
    ap.add_argument("--device", default=None, help="cuda:0 / cpu (default: cuda if available)")
    ap.add_argument("--valid-positions", action="store_true", help="force encoder_valid_positions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--run",
        action="append",
        default=[],
        help="city=prepared_dir[:ckpt]; repeat for joint tune. ckpt defaults to <data>/checkpoints/best.pt",
    )
    ap.add_argument("--city", default=None, help="single-city mode (with --data/--ckpt)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="reuse/save per-city score matrices here (npz); enables packing without re-scoring",
    )
    ap.add_argument(
        "--cache-wait-seconds",
        type=float,
        default=7200.0,
        help="when another process holds the cache lock, wait this long for the npz",
    )
    ap.add_argument(
        "--select-metric",
        default="ndcg@5",
        choices=("ndcg@5", "recall@1", "recall@5"),
        help="validation metric for joint/per-city selection (default ndcg@5; use recall@1 for Acc@1 climb)",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(int(args.seed))  # reserved; selection is deterministic
    del rng

    runs: list[tuple[str, Path, Path]] = []
    if args.run:
        for spec in args.run:
            city, data, ckpt = _parse_run(spec)
            ckpt = ckpt or (data / "checkpoints" / "best.pt")
            runs.append((city, data, ckpt))
    elif args.city and args.data:
        data = Path(args.data).expanduser().resolve()
        ckpt = Path(args.ckpt).expanduser().resolve() if args.ckpt else data / "checkpoints" / "best.pt"
        runs.append((args.city.strip().lower(), data, ckpt))
    else:
        ap.error("provide --run city=data ... or --city/--data")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    grid_path = Path(args.grid)
    if not grid_path.is_absolute():
        grid_path = ROOT / grid_path
    grid = read_grid(grid_path)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_pos = True if args.valid_positions else None
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    caches_val: dict[str, dict[str, Any]] = {}
    caches_test: dict[str, dict[str, Any]] = {}

    started = time.perf_counter()
    for city, data, ckpt in runs:
        print(f"[cache] {city} {args.split} data={data} ckpt={ckpt} device={device}", flush=True)
        caches_val[city] = get_score_cache(
            city,
            data,
            ckpt,
            args.split,
            device=device,
            valid_positions=valid_pos,
            cache_dir=cache_dir,
            wait_seconds=float(args.cache_wait_seconds),
        )
        if args.include_test:
            print(f"[cache] {city} test", flush=True)
            caches_test[city] = get_score_cache(
                city,
                data,
                ckpt,
                "test",
                device=device,
                valid_positions=valid_pos,
                cache_dir=cache_dir,
                wait_seconds=float(args.cache_wait_seconds),
            )

    cities = [c for c, _, _ in runs]
    rows: list[dict[str, Any]] = []
    for i, weights in enumerate(grid):
        row: dict[str, Any] = {
            "index": i,
            "weights": dict(weights),
            "cities": {},
        }
        for city in cities:
            metrics_val = eval_weights(caches_val[city], weights)
            entry: dict[str, Any] = {"validation": metrics_val}
            if city in caches_test:
                entry["test"] = eval_weights(caches_test[city], weights)
            row["cities"][city] = entry
        # Joint scalars
        row["mean_val_ndcg@5"] = float(
            np.mean([row["cities"][c]["validation"]["ndcg@5"] for c in cities])
        )
        row["mean_val_recall@1"] = float(
            np.mean([row["cities"][c]["validation"]["recall@1"] for c in cities])
        )
        rows.append(row)
        print(
            f"[{i+1}/{len(grid)}] ppt={weights['ppt']} D={weights['depart']} "
            f"F={weights['tree']} M={weights['pref']} mean_val_ndcg@5={row['mean_val_ndcg@5']:.4f} "
            f"mean_val_recall@1={row['mean_val_recall@1']:.4f}",
            flush=True,
        )

    select_metric = str(args.select_metric)
    rows_sorted = sorted(rows, key=lambda r: _selection_key(r, cities, select_metric=select_metric))
    best = rows_sorted[0]
    # Per-city best on the same validation select_metric.
    per_city_best: dict[str, dict[str, Any]] = {}
    for city in cities:
        def _city_key(r, _city=city):
            val = r["cities"][_city]["validation"]
            primary = float(val[select_metric])
            a1 = float(val["recall@1"])
            a5 = float(val["recall@5"])
            nd = float(val["ndcg@5"])
            l1 = sum(float(r["weights"][k]) for k in WEIGHT_KEYS)
            lex = tuple(-float(r["weights"][k]) for k in WEIGHT_KEYS)
            if select_metric == "ndcg@5":
                return (primary, a1, a5, -l1, lex)
            if select_metric == "recall@1":
                return (primary, a5, nd, -l1, lex)
            return (primary, a1, nd, -l1, lex)

        best_c = max(rows, key=_city_key)
        per_city_best[city] = {
            "weights": best_c["weights"],
            "validation": best_c["cities"][city]["validation"],
            "test": best_c["cities"][city].get("test"),
        }

    # % above STHGCN for joint-selected weights on test when available
    vs_sthgn: dict[str, Any] = {}
    for city in cities:
        ref = STHGCN.get(city)
        if not ref:
            continue
        split_key = "test" if city in caches_test else "validation"
        metrics = best["cities"][city][split_key]
        vs_sthgn[city] = {
            "split": split_key,
            "metrics": metrics,
            "sthgn": ref,
            "pct_above": {
                "Acc@1": pct_above(metrics["recall@1"], ref["recall@1"]),
                "Acc@5": pct_above(metrics["recall@5"], ref["recall@5"]),
                "NDCG@5": pct_above(metrics["ndcg@5"], ref["ndcg@5"]),
            },
        }

    select_by = {
        "ndcg@5": "mean_val_ndcg@5 then mean_val_Acc@1/5 then smaller L1",
        "recall@1": "mean_val_Acc@1 then mean_val_Acc@5/NDCG@5 then smaller L1",
        "recall@5": "mean_val_Acc@5 then mean_val_Acc@1/NDCG@5 then smaller L1",
    }[select_metric]
    selection = {
        "grid": str(grid_path),
        "n_grid": len(grid),
        "seed": int(args.seed),
        "select_metric": select_metric,
        "select_by": select_by,
        "joint_best": {
            "weights": best["weights"],
            "mean_val_ndcg@5": best["mean_val_ndcg@5"],
            "mean_val_recall@1": best["mean_val_recall@1"],
            "cities": best["cities"],
        },
        "per_city_best": per_city_best,
        "vs_sthgn": vs_sthgn,
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device),
        "runs": [{"city": c, "data": str(d), "ckpt": str(k)} for c, d, k in runs],
    }

    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    (out_dir / "weights.yaml").write_text(
        yaml.safe_dump({"weights": best["weights"]}, sort_keys=False), encoding="utf-8"
    )
    (out_dir / "grid_results.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    # Flat CSV for the selection split
    fieldnames = ["index", "ppt", "depart", "tree", "pref", "mean_val_ndcg@5", "mean_val_recall@1"]
    for city in cities:
        for metric in ("recall@1", "recall@5", "ndcg@5"):
            fieldnames.append(f"{city}_val_{metric}")
        if args.include_test:
            for metric in ("recall@1", "recall@5", "ndcg@5"):
                fieldnames.append(f"{city}_test_{metric}")
    with (out_dir / "validation.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat = {
                "index": row["index"],
                "ppt": row["weights"]["ppt"],
                "depart": row["weights"]["depart"],
                "tree": row["weights"]["tree"],
                "pref": row["weights"]["pref"],
                "mean_val_ndcg@5": row["mean_val_ndcg@5"],
                "mean_val_recall@1": row["mean_val_recall@1"],
            }
            for city in cities:
                for metric in ("recall@1", "recall@5", "ndcg@5"):
                    flat[f"{city}_val_{metric}"] = row["cities"][city]["validation"][metric]
                if args.include_test and "test" in row["cities"][city]:
                    for metric in ("recall@1", "recall@5", "ndcg@5"):
                        flat[f"{city}_test_{metric}"] = row["cities"][city]["test"][metric]
            writer.writerow(flat)

    print(json.dumps({"out": str(out_dir), "joint_best": selection["joint_best"]["weights"], "vs_sthgn": vs_sthgn}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
