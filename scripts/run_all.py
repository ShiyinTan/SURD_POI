"""Download, prepare, train, and evaluate every Massive-STEPS city.

Cities are dealt round-robin across GPU ids 0,1,2,3. Each GPU runs its own cities,
one after another. The script does not look at whether a card is free.

Missing cities are downloaded from the Hugging Face hub and prepared in this process.
Prepared files and metrics are written under results/<city>/. Hub files go to
results/hf-cache (or --hf-cache / SURD_HF_CACHE), not whatever HF_HOME already says.
HF_TOKEN is optional and is only read from the environment.

    python3 scripts/run_all.py
    python3 scripts/run_all.py --cities shanghai,tokyo --gpus 0,1
    python3 scripts/run_all.py --resume

One relevant POI per sample, so Acc@K and Recall@K are the same number. The summary
writes both names. mean_rank and median_rank are over the full training vocabulary.
"""

import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import threading
import time
import traceback
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOKYO = timezone(timedelta(hours=9))
PREPARED_FILES = ("vocab.json", "examples.pt", "quantizer.npz", "prior.npz", "manifest.json")
# Paper order. A fixed offset is enough: hour and weekday use the naive civil clock,
# and this number only places as_of on the same unix timeline as a snapshot cutoff.
CITIES = (
    ("bandung", "CRUISEResearchGroup/Massive-STEPS-Bandung", 7, "Asia/Jakarta"),
    ("beijing", "CRUISEResearchGroup/Massive-STEPS-Beijing", 8, "Asia/Shanghai"),
    ("istanbul", "CRUISEResearchGroup/Massive-STEPS-Istanbul", 3, "Europe/Istanbul"),
    ("jakarta", "CRUISEResearchGroup/Massive-STEPS-Jakarta", 7, "Asia/Jakarta"),
    ("kuwait-city", "CRUISEResearchGroup/Massive-STEPS-Kuwait-City", 3, "Asia/Kuwait"),
    ("melbourne", "CRUISEResearchGroup/Massive-STEPS-Melbourne", 10, "Australia/Melbourne"),
    ("moscow", "CRUISEResearchGroup/Massive-STEPS-Moscow", 3, "Europe/Moscow"),
    ("new-york", "CRUISEResearchGroup/Massive-STEPS-New-York", -5, "America/New_York"),
    ("palembang", "CRUISEResearchGroup/Massive-STEPS-Palembang", 7, "Asia/Jakarta"),
    ("petaling-jaya", "CRUISEResearchGroup/Massive-STEPS-Petaling-Jaya", 8, "Asia/Kuala_Lumpur"),
    ("sao-paulo", "CRUISEResearchGroup/Massive-STEPS-Sao-Paulo", -3, "America/Sao_Paulo"),
    ("shanghai", "CRUISEResearchGroup/Massive-STEPS-Shanghai", 8, "Asia/Shanghai"),
    ("sydney", "CRUISEResearchGroup/Massive-STEPS-Sydney", 10, "Australia/Sydney"),
    ("tangerang", "CRUISEResearchGroup/Massive-STEPS-Tangerang", 7, "Asia/Jakarta"),
    ("tokyo", "CRUISEResearchGroup/Massive-STEPS-Tokyo", 9, "Asia/Tokyo"),
)
City = namedtuple("City", "name dataset_id utc_offset_hours timezone_name")
CITIES = tuple(City(*row) for row in CITIES)

_PRINT = threading.Lock()


def tokyo_now():
    return datetime.now(TOKYO).isoformat(timespec="seconds")


def log(message):
    with _PRINT:
        print(message, flush=True)


def select_cities(text):
    by_name = {city.name: city for city in CITIES}
    if not text.strip():
        return list(CITIES)
    wanted = [part.strip().lower() for part in text.split(",") if part.strip()]
    missing = [name for name in wanted if name not in by_name]
    if missing:
        known = ", ".join(city.name for city in CITIES)
        raise SystemExit(f"unknown city {missing}. known: {known}")
    return [by_name[name] for name in wanted]


def parse_gpus(text):
    gpus = [int(part) for part in text.split(",") if part.strip() != ""]
    if not gpus:
        raise SystemExit("pass at least one GPU id, for example --gpus 0,1,2,3")
    return gpus


def parse_topk(text):
    values = [int(part) for part in text.split(",") if part.strip() != ""]
    if not values or any(k < 1 for k in values):
        raise SystemExit("topk needs positive integers, for example 1,5,10,20")
    return values


def assign_cities(cities, gpus):
    """City i runs on gpus[i % len(gpus)]. Busy cards are still used."""
    buckets = {gpu: [] for gpu in gpus}
    for index, city in enumerate(cities):
        buckets[gpus[index % len(gpus)]].append(city)
    return buckets


def prepared_ready(path):
    return all((Path(path) / name).is_file() for name in PREPARED_FILES)


def write_city_config(base, city, path, topk):
    cfg = dict(base)
    cfg["dataset_id"] = city.dataset_id
    cfg["city"] = city.name
    cfg["utc_offset_hours"] = city.utc_offset_hours
    cfg["timezone_name"] = city.timezone_name
    cfg["topk"] = list(topk)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return cfg


def _read_status_kb(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None, None
    hwm = rss = None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            hwm = int(line.split()[1])
        elif line.startswith("VmRSS:"):
            rss = int(line.split()[1])
    return hwm, rss


def _number(text):
    text = text.strip()
    if text in {"", "[N/A]", "[Not Supported]", "N/A"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def query_gpu(gpu_index):
    """Whole-card memory and this process's memory. None when nvidia-smi is absent."""
    device = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(gpu_index),
            "--query-gpu=memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if device.returncode != 0 or not device.stdout.strip():
        return None
    used, total, util = [part.strip() for part in device.stdout.strip().splitlines()[0].split(",")]
    process_mib = None
    apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if apps.returncode == 0:
        me = os.getpid()
        for line in apps.stdout.splitlines():
            cells = [part.strip() for part in line.split(",")]
            if len(cells) >= 2 and cells[0].isdigit() and int(cells[0]) == me:
                process_mib = _number(cells[1])
    return {
        "device_memory_used_mib": _number(used),
        "device_memory_total_mib": _number(total),
        "device_util_pct": _number(util),
        "process_gpu_memory_mib": process_mib,
    }


class GpuSampler:
    def __init__(self, gpu_index):
        self.gpu_index = gpu_index
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.note = None

    def start(self):
        self._once()
        self.thread.start()

    def _once(self):
        try:
            sample = query_gpu(self.gpu_index)
        except (OSError, subprocess.TimeoutExpired) as exc:
            self.note = str(exc)
            return
        if sample is None:
            self.note = "nvidia-smi returned no row for this GPU id"
            return
        self.samples.append(sample)

    def _loop(self):
        while not self.stop.wait(1.0):
            self._once()

    def finish(self):
        self._once()
        self.stop.set()
        self.thread.join(timeout=5)

    def summary(self):
        def peak(key):
            values = [sample[key] for sample in self.samples if sample.get(key) is not None]
            return max(values) if values else None

        total = next(
            (sample["device_memory_total_mib"] for sample in self.samples if sample.get("device_memory_total_mib") is not None),
            None,
        )
        return {
            "device_memory_used_mib_max": peak("device_memory_used_mib"),
            "device_memory_total_mib": total,
            "device_util_pct_max": peak("device_util_pct"),
            "process_gpu_memory_mib_max": peak("process_gpu_memory_mib"),
            "gpu_samples": len(self.samples),
            "gpu_note": self.note
            or "device memory is the whole card, including other programs. The runner does not check whether the card is free.",
        }


def _mb_from_kb(value):
    if value is None:
        return None
    return value / 1024.0


def _torch_peaks():
    import torch

    if not torch.cuda.is_available():
        return {"cuda": False, "allocated_mb": None, "reserved_mb": None}
    return {
        "cuda": True,
        "allocated_mb": torch.cuda.max_memory_allocated() / (1024.0 ** 2),
        "reserved_mb": torch.cuda.max_memory_reserved() / (1024.0 ** 2),
    }


def _reset_torch_peak():
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _data_summary(manifest, vocab):
    stats = {}
    for split, row in manifest.get("stats", {}).items():
        stats[split] = {key: value for key, value in row.items() if key != "manifest_venue_mismatch_keys"}
    return {
        "n_poi": vocab.n_poi,
        "n_users": vocab.n_users,
        "n_categories": len(vocab.categories),
        "cutoff": manifest.get("cutoff"),
        "head_min_count": manifest.get("head_min_count"),
        "n_reference": manifest.get("n_reference"),
        "n_prior_rows": manifest.get("n_prior_rows"),
        "prior_max_abs_gap": manifest.get("prior_max_abs_gap"),
        "n_conflicts": len(manifest.get("conflicts") or []),
        "coverage": manifest.get("coverage"),
        "stats": stats,
    }


def _count_parameters(ckpt_path):
    import torch

    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = sum(value.numel() for value in blob["model"].values() if hasattr(value, "numel"))
    decoder = sum(value.numel() for value in blob["decoder"].values() if hasattr(value, "numel"))
    return {"model": int(model), "decoder": int(decoder), "total": int(model + decoder)}


def _write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_city(city_name, config_path, out_dir, gpu, synthetic=False, epochs=None, max_steps=None, reprepare=False):
    """Prepare if needed, train, then score validation and test. Writes run.json."""
    from src.config import load_config
    from src.data.massive_steps import load_city_tabular, load_vocab
    from src.data.synthetic import make_synthetic_splits
    from scripts.evaluate import evaluate
    from scripts.prepare import prepare
    from scripts.train import train

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = out_dir / "prepared"
    cfg = load_config(config_path)
    report = {
        "city": city_name,
        "dataset_id": cfg["dataset_id"],
        "gpu": int(gpu),
        "status": "ok",
        "device": None,
        "started_at_tokyo": tokyo_now(),
        "finished_at_tokyo": None,
        "prepare": None,
        "seconds": {},
        "memory": {},
        "data": {},
        "parameters": {},
        "train": {},
        "validation": None,
        "test": None,
        "error": None,
    }
    sampler = GpuSampler(int(gpu))
    sampler.start()
    started = time.perf_counter()
    try:
        stage = time.perf_counter()
        if prepared_ready(prepared) and not reprepare:
            report["prepare"] = "skipped"
        else:
            if synthetic:
                splits = make_synthetic_splits(cfg["seed"])
            else:
                splits = load_city_tabular(
                    cfg["dataset_id"], cfg["dataset_config"], cfg.get("revision"), cfg["category_field"]
                )
            prepare(cfg, splits, prepared)
            report["prepare"] = "ran"
        report["seconds"]["prepare"] = time.perf_counter() - stage

        manifest_path = prepared / "manifest.json"
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        vocab = load_vocab(prepared / "vocab.json")
        report["data"] = _data_summary(manifest, vocab)

        _reset_torch_peak()
        stage = time.perf_counter()
        trained = train(cfg, prepared, epochs=epochs, max_steps=max_steps)
        report["seconds"]["train"] = time.perf_counter() - stage
        train_peak = _torch_peaks()
        report["memory"]["torch_train_peak_allocated_mb"] = train_peak["allocated_mb"]
        report["memory"]["torch_train_peak_reserved_mb"] = train_peak["reserved_mb"]
        report["memory"]["cuda"] = train_peak["cuda"]
        report["device"] = trained.get("device")
        history = trained.get("history") or []
        last = history[-1] if history else {}
        report["train"] = {
            "best": trained.get("best"),
            "best_ndcg@10": trained.get("best_ndcg@10"),
            "epochs_ran": len(history),
            "train_loss": last.get("train_loss"),
            "history": history,
        }
        ckpt = prepared / "checkpoints" / "best.pt"
        report["parameters"] = _count_parameters(ckpt)

        for split in ("validation", "test"):
            _reset_torch_peak()
            stage = time.perf_counter()
            report[split] = evaluate(prepared, ckpt, split)
            report["seconds"][f"eval_{split}"] = time.perf_counter() - stage
            peak = _torch_peaks()
            report["memory"][f"torch_eval_{split}_allocated_mb"] = peak["allocated_mb"]
            report["memory"][f"torch_eval_{split}_reserved_mb"] = peak["reserved_mb"]
    except Exception:
        report["status"] = "error"
        report["error"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        sampler.finish()
        usage = resource.getrusage(resource.RUSAGE_SELF)
        hwm_kb, rss_kb = _read_status_kb(os.getpid())
        report["seconds"]["total"] = time.perf_counter() - started
        report["seconds"]["cpu"] = float(usage.ru_utime + usage.ru_stime)
        report["memory"].update(sampler.summary())
        report["memory"]["ru_maxrss_mb"] = _mb_from_kb(usage.ru_maxrss)
        report["memory"]["vm_hwm_mb"] = _mb_from_kb(hwm_kb)
        report["memory"]["vm_rss_mb"] = _mb_from_kb(rss_kb)
        report["finished_at_tokyo"] = tokyo_now()
        _write_json(out_dir / "run.json", report)
    return 0 if report["status"] == "ok" else 1


def _run_bucket(gpu, cities, out_dir, base_cfg, topk, synthetic, epochs, max_steps, reprepare, resume, hf_cache):
    for city in cities:
        city_dir = Path(out_dir) / city.name
        run_path = city_dir / "run.json"
        if resume and run_path.is_file():
            try:
                previous = json.loads(run_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                previous = {}
            if previous.get("status") == "ok":
                log(f"gpu {gpu} skip {city.name}")
                continue
        city_dir.mkdir(parents=True, exist_ok=True)
        config_path = city_dir / "config.yaml"
        write_city_config(base_cfg, city, config_path, topk)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--city",
            city.name,
            "--config",
            str(config_path),
            "--out",
            str(city_dir),
            "--gpu",
            str(gpu),
        ]
        if synthetic:
            cmd.append("--synthetic")
        if reprepare:
            cmd.append("--reprepare")
        if epochs is not None:
            cmd.extend(["--epochs", str(epochs)])
        if max_steps is not None:
            cmd.extend(["--max-steps", str(max_steps)])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        from src.data.massive_steps import hf_cache_env

        env.update(hf_cache_env(hf_cache))
        token = env.get("HF_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            env["HF_TOKEN"] = token
            env["HUGGING_FACE_HUB_TOKEN"] = token
        log(f"gpu {gpu} start {city.name}")
        log_path = city_dir / "log.txt"
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0 and not run_path.is_file():
            _write_json(
                run_path,
                {
                    "city": city.name,
                    "dataset_id": city.dataset_id,
                    "gpu": int(gpu),
                    "status": "error",
                    "error": f"worker exit {proc.returncode} and no run.json; see log.txt",
                    "finished_at_tokyo": tokyo_now(),
                },
            )
        log(f"gpu {gpu} finish {city.name} exit {proc.returncode}")


def flat_row(report):
    row = {
        "city": report.get("city"),
        "dataset_id": report.get("dataset_id"),
        "gpu": report.get("gpu"),
        "status": report.get("status"),
        "device": report.get("device"),
        "prepare": report.get("prepare"),
        "started_at_tokyo": report.get("started_at_tokyo"),
        "finished_at_tokyo": report.get("finished_at_tokyo"),
        "best_ndcg@10": (report.get("train") or {}).get("best_ndcg@10"),
        "train_loss": (report.get("train") or {}).get("train_loss"),
        "n_parameters": (report.get("parameters") or {}).get("total"),
        "n_poi": (report.get("data") or {}).get("n_poi"),
        "n_users": (report.get("data") or {}).get("n_users"),
        "n_reference": (report.get("data") or {}).get("n_reference"),
        "n_prior_rows": (report.get("data") or {}).get("n_prior_rows"),
    }
    for key, value in (report.get("seconds") or {}).items():
        row[f"seconds_{key}"] = value
    for key, value in (report.get("memory") or {}).items():
        if key != "gpu_note":
            row[f"memory_{key}"] = value
    for split in ("validation", "test"):
        block = report.get(split) or {}
        if not isinstance(block, dict):
            continue
        metrics = block.get("metrics") or {}
        for key, value in metrics.items():
            row[f"{split}_{key}"] = value
            if isinstance(key, str) and key.startswith("recall@"):
                row[f"{split}_acc@{key.split('@', 1)[1]}"] = value
        for group, group_metrics in (block.get("grouped") or {}).items():
            if not isinstance(group_metrics, dict):
                continue
            for key, value in group_metrics.items():
                row[f"{split}_{group}_{key}"] = value
                if isinstance(key, str) and key.startswith("recall@"):
                    row[f"{split}_{group}_acc@{key.split('@', 1)[1]}"] = value
        coverage = block.get("coverage") or {}
        if isinstance(coverage, dict):
            for key, value in coverage.items():
                row[f"{split}_coverage_{key}"] = value
        for key, value in (block.get("timing") or {}).items():
            row[f"{split}_timing_{key}"] = value
        row[f"{split}_user_vector_coverage"] = block.get("user_vector_coverage")
    return row


def write_summary(out_dir):
    out_dir = Path(out_dir)
    reports = []
    for path in sorted(out_dir.glob("*/run.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as exc:
            reports.append({"city": path.parent.name, "status": "error", "error": str(exc)})
    _write_json(
        out_dir / "summary.json",
        {"written_at_tokyo": tokyo_now(), "n": len(reports), "runs": reports},
    )
    rows = [flat_row(report) for report in reports]
    columns = []
    seen = set()
    preferred = [
        "city",
        "status",
        "gpu",
        "device",
        "prepare",
        "seconds_total",
        "seconds_prepare",
        "seconds_train",
        "seconds_eval_validation",
        "seconds_eval_test",
        "seconds_cpu",
        "memory_ru_maxrss_mb",
        "memory_vm_hwm_mb",
        "memory_torch_train_peak_allocated_mb",
        "memory_device_memory_used_mib_max",
        "memory_device_memory_total_mib",
        "memory_device_util_pct_max",
        "memory_process_gpu_memory_mib_max",
        "n_poi",
        "n_parameters",
        "best_ndcg@10",
        "train_loss",
    ]
    for split in ("validation", "test"):
        preferred.extend(
            [
                f"{split}_n",
                f"{split}_mrr",
                f"{split}_mean_rank",
                f"{split}_median_rank",
                f"{split}_acc@1",
                f"{split}_acc@5",
                f"{split}_acc@10",
                f"{split}_acc@20",
                f"{split}_recall@1",
                f"{split}_recall@5",
                f"{split}_recall@10",
                f"{split}_recall@20",
                f"{split}_ndcg@1",
                f"{split}_ndcg@5",
                f"{split}_ndcg@10",
                f"{split}_ndcg@20",
                f"{split}_user_vector_coverage",
                f"{split}_coverage_coverage",
                f"{split}_coverage_n_closed",
                f"{split}_coverage_n_targets",
            ]
        )
    for name in preferred:
        if any(name in row for row in rows) and name not in seen:
            columns.append(name)
            seen.add(name)
    for row in rows:
        for name in row:
            if name not in seen:
                columns.append(name)
                seen.add(name)
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    lines = [
        f"# SURD city runs ({tokyo_now()} Asia/Tokyo)",
        "",
        "Acc@K equals Recall@K because each sample has one target. Device memory is the whole GPU.",
        "",
        "| city | status | gpu | seconds | RSS MiB | GPU MiB | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR | NDCG@10 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        def cell(key, digits=4):
            value = row.get(key)
            if isinstance(value, float):
                return f"{value:.{digits}f}"
            if value is None:
                return ""
            return str(value)

        lines.append(
            "| "
            + " | ".join(
                [
                    cell("city", 0),
                    cell("status", 0),
                    cell("gpu", 0),
                    cell("seconds_total", 1),
                    cell("memory_ru_maxrss_mb", 1),
                    cell("memory_process_gpu_memory_mib_max", 1),
                    cell("test_acc@1"),
                    cell("test_acc@5"),
                    cell("test_acc@10"),
                    cell("test_acc@20"),
                    cell("test_mrr"),
                    cell("test_ndcg@10"),
                ]
            )
            + " |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return reports


def chosen_hf_cache(out_dir, flag):
    """`--hf-cache`, else SURD_HF_CACHE, else <out>/hf-cache."""
    from src.data.massive_steps import hf_cache_dir

    if flag:
        return hf_cache_dir(flag)
    if os.environ.get("SURD_HF_CACHE"):
        return hf_cache_dir()
    return hf_cache_dir(Path(out_dir) / "hf-cache")


def launch(base_config, cities, gpus, out_dir, synthetic=False, epochs=None, max_steps=None, reprepare=False, resume=False, topk=None, hf_cache=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    topk = list(topk or [1, 5, 10, 20])
    hf_cache = chosen_hf_cache(out_dir, hf_cache)
    with open(base_config, encoding="utf-8") as handle:
        base_cfg = yaml.safe_load(handle)
    buckets = assign_cities(cities, gpus)
    log(f"HF cache: {hf_cache}")
    log("GPU assignment (round-robin, idle state ignored):")
    for gpu, bucket in buckets.items():
        names = ", ".join(city.name for city in bucket) or "(none)"
        log(f"  gpu {gpu}: {names}")
    threads = []
    for gpu, bucket in buckets.items():
        if not bucket:
            continue
        thread = threading.Thread(
            target=_run_bucket,
            args=(gpu, bucket, out_dir, base_cfg, topk, synthetic, epochs, max_steps, reprepare, resume, hf_cache),
            daemon=False,
        )
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    reports = write_summary(out_dir)
    failed = [report.get("city") for report in reports if report.get("status") != "ok"]
    log(f"wrote {out_dir / 'summary.csv'}")
    if failed:
        log(f"failed: {', '.join(str(name) for name in failed)}")
        return 1
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run every Massive-STEPS city on 4 GPUs")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", default="configs/city.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--cities", default="", help="comma-separated subset, default all 15 cities")
    parser.add_argument("--city", default="", help=argparse.SUPPRESS)
    parser.add_argument("--gpu", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--synthetic", action="store_true", help="tiny built-in city instead of Hugging Face")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--reprepare", action="store_true")
    parser.add_argument("--resume", action="store_true", help="skip a city whose run.json already says ok")
    parser.add_argument("--topk", default="1,5,10,20")
    parser.add_argument(
        "--hf-cache",
        default=None,
        help="Hugging Face download directory. Default: <out>/hf-cache. Overrides HF_HOME.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.worker:
        if not args.city:
            raise SystemExit("worker needs --city")
        code = run_city(
            args.city,
            args.config,
            args.out,
            args.gpu,
            synthetic=args.synthetic,
            epochs=args.epochs,
            max_steps=args.max_steps,
            reprepare=args.reprepare,
        )
        sys.exit(code)
    code = launch(
        args.config,
        select_cities(args.cities),
        parse_gpus(args.gpus),
        args.out,
        synthetic=args.synthetic,
        epochs=args.epochs,
        max_steps=args.max_steps,
        reprepare=args.reprepare,
        resume=args.resume,
        topk=parse_topk(args.topk),
        hf_cache=args.hf_cache,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
