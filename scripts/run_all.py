"""Default: gated S_PPT and LightGBM over all STHGCN POIs. Use --setting base for the old city pipeline.

Legacy city jobs:

Cities are dealt round-robin across the GPU ids you pass. One physical GPU runs at
most 3 SURD jobs at once, including jobs already started by another SURD launcher.
The launcher waits for a free seat instead of starting a third job.

Each city reads configs/<city>/base.yaml, which overlays configs/city.yaml.
--setting popularity reads configs/<city>/popularity.yaml and writes
results/<city>/popularity/. No setting writes results/<city>/base/.

    python3 scripts/run_all.py --cities palembang --setting base --gpus 0
    python3 scripts/run_all.py --cities palembang --setting popularity --gpus 0
    python3 scripts/run_all.py --cities shanghai,tokyo --setting base --gpus 0
    python3 scripts/run_all.py --setting base --resume

One relevant POI per sample, so Acc@K and Recall@K are the same number. The summary
writes both names. mean_rank and median_rank are over the full training vocabulary.

After each finished city/setting run, the launcher refreshes results/summary.{csv,json,md}
with one row per existing results/<city>/<setting>/run.json (every setting, not only the
setting just launched). It also appends a row to results/<city>/climb_history.csv.

Launcher status lines are also appended to logs/<city>-launch.log (one file per city,
gitignored). Each line is prefixed with Tokyo timestamp, setting, and GPU. Do not redirect
run_all.py stdout into per-setting launch files under results/ or logs/; per-run training
output still goes to results/<city>/<setting>/log.txt.
"""

import argparse
import csv
import fcntl
import json
import os
import resource
import subprocess
import sys
import tempfile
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


def append_city_launch_log(city, setting, gpu, message):
    """Append one prefixed line to logs/<city>-launch.log. Cross-process safe via flock."""
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"{city}-launch.log"
    stamp = tokyo_now()
    label = setting or "base"
    gpu_label = "-" if gpu is None else str(gpu)
    text = str(message).rstrip().replace("\n", "\n  ")
    line = f"[{stamp} setting={label} gpu={gpu_label}] {text}\n"
    with open(path, "a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def city_log(city, setting, gpu, message):
    """Print to stdout and append to the city launch log."""
    log(message)
    append_city_launch_log(city, setting, gpu, message)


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
    """City i runs on gpus[i % len(gpus)]. Duplicate ids share one bucket."""
    buckets = {gpu: [] for gpu in gpus}
    for index, city in enumerate(cities):
        buckets[gpus[index % len(gpus)]].append(city)
    return buckets


# A physical GPU runs at most this many SURD processes. The seat file plus the
# process scan enforce it across launchers. Do not raise it here.
MAX_SURD_JOBS_PER_GPU = 3
SEAT_ROOT = Path(tempfile.gettempdir()) / "surd_poi_gpu_slots"


def _seat_dir(root, gpu):
    path = Path(root) / f"gpu{int(gpu)}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pid_alive(pid):
    return Path(f"/proc/{int(pid)}").exists()


def reap_seats(root, gpu, alive_fn=None):
    alive_fn = _pid_alive if alive_fn is None else alive_fn
    live = []
    for seat in _seat_dir(root, gpu).iterdir():
        if not seat.name.isdigit():
            continue
        pid = int(seat.name)
        if alive_fn(pid):
            live.append(pid)
        else:
            try:
                seat.unlink()
            except FileNotFoundError:
                pass
    return live


def _cmdline(pid):
    raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    return raw.replace(b"\0", b" ").decode("utf-8", "ignore")


def _cuda_devices(pid):
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    for item in raw.split(b"\0"):
        if item.startswith(b"CUDA_VISIBLE_DEVICES="):
            text = item.split(b"=", 1)[1].decode("utf-8", "ignore")
            return [part.strip() for part in text.split(",") if part.strip() != ""]
    return []


def _is_surd_job(cmd):
    if "scripts/train_route_attention.py" in cmd:
        return True
    if "scripts/train.py" in cmd or "scripts/evaluate.py" in cmd or "scripts/prepare.py" in cmd:
        return True
    return "scripts/run_all.py" in cmd and "--worker" in cmd


def surd_pids_on_gpu(gpu):
    """SURD workers pinned to this physical GPU. The launcher itself is not one."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    found = []
    me = os.getpid()
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == me:
            continue
        try:
            cmd = _cmdline(pid)
            devices = _cuda_devices(pid)
        except OSError:
            continue
        if _is_surd_job(cmd) and str(int(gpu)) in devices:
            found.append(pid)
    return found


def occupied_pids(root, gpu, list_pids, alive_fn=None):
    seats = set(reap_seats(root, gpu, alive_fn=alive_fn))
    running = {int(pid) for pid in list_pids(gpu)}
    return seats | running


def admit_gpu(
    gpu,
    start_fn,
    root=None,
    list_pids=None,
    max_jobs=MAX_SURD_JOBS_PER_GPU,
    poll=0.5,
    alive_fn=None,
):
    """Start one job when this GPU has fewer than max_jobs SURD seats."""
    if int(max_jobs) < 1:
        raise ValueError("max_jobs per GPU must be >= 1")
    root = SEAT_ROOT if root is None else Path(root)
    list_pids = surd_pids_on_gpu if list_pids is None else list_pids
    Path(root).mkdir(parents=True, exist_ok=True)
    mutex = open(Path(root) / f"gpu{int(gpu)}.lock", "a+")
    try:
        while True:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            try:
                if len(occupied_pids(root, gpu, list_pids, alive_fn=alive_fn)) < int(max_jobs):
                    proc = start_fn()
                    seat = _seat_dir(root, gpu) / str(int(proc.pid))
                    seat.write_text(f"{int(proc.pid)}\n", encoding="utf-8")
                    return proc
            finally:
                fcntl.flock(mutex, fcntl.LOCK_UN)
            time.sleep(poll)
    finally:
        mutex.close()


def release_seat(gpu, pid, root=None):
    root = SEAT_ROOT if root is None else Path(root)
    seat = _seat_dir(root, gpu) / str(int(pid))
    try:
        seat.unlink()
    except FileNotFoundError:
        pass


def resolve_city_config(city_name, setting, template_path):
    """configs/<city>/<setting>.yaml, else an explicit yaml for this city, else configs/<city>/base.yaml."""
    from src.config import load_config

    configs = ROOT / "configs"
    city_dir = configs / city_name
    if setting:
        path = city_dir / f"{setting}.yaml"
        if not path.is_file():
            known = ", ".join(sorted(item.stem for item in city_dir.glob("*.yaml") if item.name != "base.yaml")) or "none"
            raise SystemExit(f"missing {path}. known for {city_name}: {known}")
        return path
    template = Path(template_path)
    if template.is_file() and template.name != "city.yaml":
        loaded = load_config(template)
        if str(loaded.get("city")) == str(city_name):
            return template
    base = city_dir / "base.yaml"
    if base.is_file():
        return base
    return None


def materialize_city_config(city, setting, template_path, dest, topk, keep_ckpt_on_breakthrough=None):
    from src.config import load_config

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    path = resolve_city_config(city.name, setting, template_path)
    if path is None:
        with open(template_path, encoding="utf-8") as handle:
            base = yaml.safe_load(handle)
        cfg = write_city_config(base, city, dest, topk)
    else:
        cfg = load_config(path)
        if str(cfg.get("city")) != city.name:
            raise SystemExit(f"{path} is city {cfg.get('city')}, not {city.name}")
        cfg["topk"] = list(topk)
    if keep_ckpt_on_breakthrough is True:
        cfg["keep_ckpt_on_breakthrough"] = True
    elif keep_ckpt_on_breakthrough is False:
        cfg["keep_ckpt_on_breakthrough"] = False
    elif os.environ.get("SURD_KEEP_CKPT_ON_BREAKTHROUGH", "").strip() in ("1", "true", "True", "yes"):
        cfg["keep_ckpt_on_breakthrough"] = True
    with open(dest, "w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
    return cfg


def _prepared_signal_version_ok(path):
    """False when a cached signal index was written by an older SIGNAL_VERSION.

    Fingerprints ignore the signal schema, so a v3 cache can be reused after the
    loader requires v4 (EMA/SWA settings hit this when they symlink a stale copy).
    """
    root = Path(path)
    try:
        from src.data.signals import SIGNAL_VERSION
    except Exception:
        return True
    names = ("signals_train.npz", "signals_train_val.npz", "signals_causal_all.npz")
    for name in names:
        blob_path = root / name
        if not blob_path.is_file():
            continue
        try:
            import numpy as np

            with np.load(blob_path, allow_pickle=False) as blob:
                if "version" not in blob.files:
                    return False
                version = str(blob["version"][0])
        except Exception:
            return False
        if version != str(SIGNAL_VERSION):
            return False
    return True


def prepared_ready(path):
    root = Path(path)
    if not all((root / name).is_file() for name in PREPARED_FILES):
        return False
    return _prepared_signal_version_ok(root)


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
            or "device memory is the whole card, including other programs. A card runs at most 3 SURD jobs.",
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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def can_resume_report(previous):
    """Do not let --resume pass off a static Depart/Pref run as a new result."""
    if previous.get("status") != "ok":
        return False
    for split in ("validation", "test"):
        result = previous.get(split) or {}
        weights = result.get("fusion_weights") or {}
        if weights.get("depart", 0) > 0 or weights.get("pref", 0) > 0:
            from src.city_branch.causal import TIME_POLICY

            if result.get("city_branch_time_policy") != TIME_POLICY:
                return False
    return True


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
    from src.data.signals import active_signal_names

    cfg = load_config(config_path)
    setting_name = out_dir.name or "base"
    report = {
        "city": city_name,
        "setting": setting_name,
        "dataset_id": cfg["dataset_id"],
        "gpu": int(gpu),
        "config": str(Path(config_path).resolve()) if config_path else "",
        "signals": ",".join(active_signal_names(cfg)),
        "protocol": cfg.get("protocol", "sthgcn"),
        "test_context": cfg.get("test_context", "train"),
        "remove_unseen_user_poi": bool(cfg.get("remove_unseen_user_poi", True)),
        "select_by": cfg.get("select_by", "test"),
        "select_metric": cfg.get("select_metric", "recall@1"),
        "eval_test_every_epoch": bool(cfg.get("eval_test_every_epoch", False)),
        "user_mode": cfg.get("user_mode"),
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
        from src.data.user_gnn import ensure_user_gnn_snapshots, snapshot_dir_for, snapshot_ready

        stage = time.perf_counter()
        splits = None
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
        # user_mode: gnn needs a train-only snapshot even when prepare was skipped.
        if cfg.get("user_mode") == "gnn":
            snap_dir = snapshot_dir_for(cfg, prepared)
            if not snapshot_ready(snap_dir):
                if splits is None:
                    if synthetic:
                        splits = make_synthetic_splits(cfg["seed"])
                    else:
                        splits = load_city_tabular(
                            cfg["dataset_id"],
                            cfg["dataset_config"],
                            cfg.get("revision"),
                            cfg["category_field"],
                        )
                cfg = ensure_user_gnn_snapshots(cfg, prepared, splits["train"], force=False)
                if report["prepare"] == "skipped":
                    report["prepare"] = "snapshot"
            else:
                cfg = dict(cfg)
                cfg["snapshot_dir"] = str(snap_dir)
            with open(config_path, "w", encoding="utf-8") as handle:
                yaml.safe_dump(cfg, handle, sort_keys=False)
            prepared_cfg = prepared / "config.yaml"
            if prepared_cfg.is_file():
                with open(prepared_cfg, "w", encoding="utf-8") as handle:
                    yaml.safe_dump(cfg, handle, sort_keys=False)
            report["snapshot_dir"] = cfg.get("snapshot_dir")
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
            "best_selection": trained.get("best_selection"),
            "best_epoch": trained.get("best_epoch"),
            "protocol": trained.get("protocol"),
            "select_by": trained.get("select_by"),
            "select_metric": trained.get("select_metric"),
            "best_val_ndcg@10": trained.get("best_val_ndcg@10"),
            "best_test_ndcg@10": trained.get("best_test_ndcg@10"),
            "epochs_ran": len(history),
            "early_stop_patience": trained.get("early_stop_patience"),
            "early_stopped": trained.get("early_stopped"),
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
        # Snapshot historical bests before this row is appended.
        prior_bests = None
        if bool(cfg.get("keep_ckpt_on_breakthrough", False)):
            prior_bests = climb_history_metric_bests(
                out_dir.parent,
                protocol=str(report.get("protocol") or cfg.get("protocol") or "sthgcn"),
            )
        _write_json(out_dir / "run.json", report)
        append_climb_history(out_dir.parent, report)
        try:
            ckpt_decision = maybe_drop_non_breakthrough_ckpt(
                prepared, cfg, report, out_dir.parent, prior_bests=prior_bests
            )
            report["checkpoint_kept"] = ckpt_decision.get("kept")
            report["checkpoint_keep_reason"] = ckpt_decision.get("reason")
            _write_json(out_dir / "run.json", report)
        except Exception as exc:  # noqa: BLE001 — never fail the run over ckpt cleanup
            report["checkpoint_kept"] = None
            report["checkpoint_keep_reason"] = f"error:{exc}"
            _write_json(out_dir / "run.json", report)
    return 0 if report["status"] == "ok" else 1


def _open_worker(city_name, config_path, city_dir, gpu, synthetic, epochs, max_steps, reprepare):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--city",
        city_name,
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
    handle = open(Path(city_dir) / "log.txt", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=handle, stderr=subprocess.STDOUT)
    proc._surd_log = handle
    return proc


def _run_bucket(
    gpu,
    cities,
    out_dir,
    template_path,
    setting,
    topk,
    synthetic,
    epochs,
    max_steps,
    reprepare,
    resume,
    keep_ckpt_on_breakthrough=None,
):
    """Up to MAX_SURD_JOBS_PER_GPU cities on this GPU at once. Each job takes one seat."""
    pending = list(cities)
    lock = threading.Lock()

    def take():
        with lock:
            if not pending:
                return None
            return pending.pop(0)

    def worker():
        while True:
            city = take()
            if city is None:
                return
            city_dir = Path(out_dir) / city.name / (setting or "base")
            run_path = city_dir / "run.json"
            if resume and run_path.is_file():
                try:
                    previous = json.loads(run_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    previous = {}
                if can_resume_report(previous):
                    city_log(city.name, setting, gpu, f"gpu {gpu} skip {city.name}")
                    continue
            city_dir.mkdir(parents=True, exist_ok=True)
            config_path = city_dir / "config.yaml"
            materialize_city_config(
                city,
                setting,
                template_path,
                config_path,
                topk,
                keep_ckpt_on_breakthrough=keep_ckpt_on_breakthrough,
            )
            city_log(city.name, setting, gpu, f"gpu {gpu} start {city.name}")

            def start(city_dir=city_dir, config_path=config_path, city=city):
                return _open_worker(
                    city.name, config_path, city_dir, gpu, synthetic, epochs, max_steps, reprepare
                )

            # Seat workers hold /tmp/surd_poi_gpu_slots for life; skip child admit/release.
            seat_held = os.environ.get("SURD_SEAT_HELD", "").strip() in {"1", "true", "yes"}
            if seat_held:
                proc = start()
            else:
                proc = admit_gpu(gpu, start)
            try:
                code = proc.wait()
            finally:
                if not seat_held:
                    release_seat(gpu, proc.pid)
                proc._surd_log.close()
            if code != 0 and not run_path.is_file():
                stub = {
                    "city": city.name,
                    "setting": setting or "base",
                    "dataset_id": city.dataset_id,
                    "gpu": int(gpu),
                    "config": str(config_path.resolve()),
                    "status": "error",
                    "error": f"worker exit {code} and no run.json; see log.txt",
                    "finished_at_tokyo": tokyo_now(),
                }
                _write_json(run_path, stub)
                append_climb_history(city_dir.parent, stub)
            city_log(city.name, setting, gpu, f"gpu {gpu} finish {city.name} exit {code}")

    width = min(MAX_SURD_JOBS_PER_GPU, len(cities))
    if width < 1:
        return
    threads = [threading.Thread(target=worker, daemon=False) for _ in range(width)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


CLIMB_HISTORY_COLUMNS = (
    "timestamp",
    "setting",
    "status",
    "config",
    "signals",
    "protocol",
    "select_by",
    "select_metric",
    "test_context",
    "remove_unseen_user_poi",
    "best_epoch",
    "best_ndcg@10",
    "best_selection",
    "test_acc@1",
    "test_acc@5",
    "test_acc@10",
    "test_acc@20",
    "test_mrr",
    "test_ndcg@5",
    "test_ndcg@10",
    "validation_ndcg@10",
    "seconds_total",
    "gpu",
    "error",
)

# Pre-STHGCN climb_history schema (no protocol / select_metric / remove_unseen / best_selection).
LEGACY_CLIMB_HISTORY_COLUMNS = (
    "timestamp",
    "setting",
    "status",
    "config",
    "signals",
    "select_by",
    "test_context",
    "best_epoch",
    "best_ndcg@10",
    "test_acc@1",
    "test_acc@5",
    "test_acc@10",
    "test_acc@20",
    "test_mrr",
    "test_ndcg@5",
    "test_ndcg@10",
    "validation_ndcg@10",
    "seconds_total",
    "gpu",
    "error",
)


def collect_run_reports(out_dir):
    """Load every results/<city>/<setting>/run.json under out_dir."""
    out_dir = Path(out_dir)
    reports = []
    for path in sorted(out_dir.glob("*/*/run.json")):
        city = path.parent.parent.name
        setting_name = path.parent.name
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            report = {
                "city": city,
                "setting": setting_name,
                "status": "error",
                "error": str(exc),
            }
        else:
            report.setdefault("city", city)
            report.setdefault("setting", setting_name)
        reports.append(report)
    return reports


def _climb_error_summary(error) -> str:
    """Compact error for climb_history: prefer final exception line over 'Traceback...'."""
    text = str(error or "").strip()
    if not text:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    # Last line is usually "ValueError: ..." / "KeyError: ...".
    tail = lines[-1]
    if len(tail) > 240:
        tail = tail[:237] + "..."
    return tail


def climb_history_row(report):
    """One readable row for results/<city>/climb_history.csv."""
    flat = flat_row(report)
    remove_unseen = report.get("remove_unseen_user_poi")
    if remove_unseen is None:
        remove_unseen = ""
    return {
        "timestamp": report.get("finished_at_tokyo") or report.get("started_at_tokyo") or tokyo_now(),
        "setting": flat.get("setting") or "base",
        "status": flat.get("status"),
        "config": report.get("config") or "",
        "signals": flat.get("signals") or "",
        "protocol": flat.get("protocol") or "",
        "select_by": flat.get("select_by") or "",
        "select_metric": flat.get("select_metric") or "",
        "test_context": flat.get("test_context") or "",
        "remove_unseen_user_poi": remove_unseen,
        "best_epoch": flat.get("best_epoch"),
        "best_ndcg@10": flat.get("best_ndcg@10"),
        "best_selection": flat.get("best_selection"),
        "test_acc@1": flat.get("test_acc@1"),
        "test_acc@5": flat.get("test_acc@5"),
        "test_acc@10": flat.get("test_acc@10"),
        "test_acc@20": flat.get("test_acc@20"),
        "test_mrr": flat.get("test_mrr"),
        "test_ndcg@5": flat.get("test_ndcg@5"),
        "test_ndcg@10": flat.get("test_ndcg@10"),
        "validation_ndcg@10": flat.get("validation_ndcg@10"),
        "seconds_total": flat.get("seconds_total"),
        "gpu": flat.get("gpu"),
        "error": _climb_error_summary(report.get("error")),
    }


def _climb_row_from_values(header, values):
    """Map a CSV row (possibly legacy-width) onto CLIMB_HISTORY_COLUMNS."""
    columns = list(CLIMB_HISTORY_COLUMNS)
    if list(header) == columns and len(values) >= len(columns):
        return {col: values[i] for i, col in enumerate(columns)}
    if list(header) == columns and len(values) == len(LEGACY_CLIMB_HISTORY_COLUMNS):
        # New header already present, but a legacy-width body row was appended under it.
        header = list(LEGACY_CLIMB_HISTORY_COLUMNS)
    if not header or list(header) == list(LEGACY_CLIMB_HISTORY_COLUMNS) or (
        len(values) == len(LEGACY_CLIMB_HISTORY_COLUMNS) and len(header) != len(values)
    ):
        legacy = list(LEGACY_CLIMB_HISTORY_COLUMNS)
        raw = {legacy[i]: values[i] if i < len(values) else "" for i in range(len(legacy))}
        return {col: raw.get(col, "") for col in columns}
    raw = {header[i]: values[i] for i in range(min(len(header), len(values)))}
    return {col: raw.get(col, "") for col in columns}


def normalize_climb_history_csv(path):
    """Rewrite climb_history.csv to the current schema without dropping rows.

    Handles: legacy 20-column files, mixed-width bodies under a new header, and
    duplicate header lines. Returns (path, rewritten).
    """
    path = Path(path)
    columns = list(CLIMB_HISTORY_COLUMNS)
    if not path.is_file() or path.stat().st_size == 0:
        return path, False
    with open(path, encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return path, False
    header = rows[0]
    body = []
    needs_rewrite = list(header) != columns
    for values in rows[1:]:
        if not values or values == columns or values == list(LEGACY_CLIMB_HISTORY_COLUMNS):
            needs_rewrite = True
            continue
        if len(values) != len(columns):
            needs_rewrite = True
        body.append(_climb_row_from_values(header, values))
    if not needs_rewrite:
        return path, False
    stamp = tokyo_now().replace(":", "").replace("+", "")
    backup = path.with_name(f"{path.stem}.bak-schema-{stamp}{path.suffix}")
    if not backup.is_file():
        path.replace(backup)
    else:
        backup = path.with_name(f"{path.stem}.bak-schema-{stamp}-{os.getpid()}{path.suffix}")
        path.replace(backup)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in body:
            writer.writerow(row)
    return path, True


def _float_or_none(value):
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def climb_history_metric_bests(city_root, protocol="sthgcn", exclude_setting=None):
    """Max test Acc@1 / Acc@5 / NDCG@5 among ok + protocol rows in climb_history.csv."""
    path = Path(city_root) / "climb_history.csv"
    bests = {"acc@1": None, "acc@5": None, "ndcg@5": None}
    if not path.is_file() or path.stat().st_size == 0:
        return bests
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if (row.get("status") or "") != "ok":
                continue
            if protocol and (row.get("protocol") or "") != protocol:
                continue
            if exclude_setting and (row.get("setting") or "") == exclude_setting:
                continue
            a1 = _float_or_none(row.get("test_acc@1"))
            a5 = _float_or_none(row.get("test_acc@5"))
            n5 = _float_or_none(row.get("test_ndcg@5"))
            if a1 is not None and (bests["acc@1"] is None or a1 > bests["acc@1"]):
                bests["acc@1"] = a1
            if a5 is not None and (bests["acc@5"] is None or a5 > bests["acc@5"]):
                bests["acc@5"] = a5
            if n5 is not None and (bests["ndcg@5"] is None or n5 > bests["ndcg@5"]):
                bests["ndcg@5"] = n5
    return bests


def report_test_climb_metrics(report):
    """Pull test Acc@1 / Acc@5 / NDCG@5 from a finished run report."""
    flat = flat_row(report)
    return {
        "acc@1": _float_or_none(flat.get("test_acc@1")),
        "acc@5": _float_or_none(flat.get("test_acc@5")),
        "ndcg@5": _float_or_none(flat.get("test_ndcg@5")),
    }


def is_climb_metric_breakthrough(report, bests):
    """True if this ok run strictly raises any of Acc@1 / Acc@5 / NDCG@5 vs bests."""
    if (report.get("status") or "") != "ok":
        return False
    metrics = report_test_climb_metrics(report)
    for key in ("acc@1", "acc@5", "ndcg@5"):
        value = metrics.get(key)
        if value is None:
            continue
        prev = bests.get(key)
        if prev is None or value > prev:
            return True
    return False


def maybe_drop_non_breakthrough_ckpt(prepared, cfg, report, city_root, prior_bests=None):
    """When keep_ckpt_on_breakthrough, delete best.pt unless this run refreshes a historical best.

    Compares against protocol=sthgcn ok rows already in climb_history (pass prior_bests from
    before appending this run). Keeps run.json / metrics / history rows. No-op when flag off.
    """
    if not bool(cfg.get("keep_ckpt_on_breakthrough", False)):
        return {"kept": True, "reason": "flag_off"}
    ckpt = Path(prepared) / "checkpoints" / "best.pt"
    if not ckpt.is_file():
        return {"kept": False, "reason": "missing"}
    if (report.get("status") or "") != "ok":
        ckpt.unlink(missing_ok=True)
        return {"kept": False, "reason": "status_not_ok"}
    protocol = str(report.get("protocol") or cfg.get("protocol") or "sthgcn")
    bests = prior_bests
    if bests is None:
        bests = climb_history_metric_bests(city_root, protocol=protocol)
    if is_climb_metric_breakthrough(report, bests):
        return {
            "kept": True,
            "reason": "breakthrough",
            "metrics": report_test_climb_metrics(report),
            "bests": bests,
        }
    ckpt.unlink(missing_ok=True)
    return {
        "kept": False,
        "reason": "no_breakthrough",
        "metrics": report_test_climb_metrics(report),
        "bests": bests,
    }


def is_xattn_pure_climb_setting(setting: str) -> bool:
    """t442u/t450u queue gate: pure-xattn control (+magbal) + overlays on that base.

    Matches ``bjt-xattn-pure-magbal-v1``, ``bjt-xattn-pure-nomagbal-v1``, legacy
    ``bjt-xattn-pure-base-v1``, ``*xattnpure*``, and ``*xov-*`` names tied to that base.
    Broader seqsyn/synfuse-xattn history still uses ``is_xattn_series_setting``.
    """
    name = (setting or "").lower()
    if name in (
        "bjt-xattn-pure-magbal-surdmoe-rankfuse-v2",
        "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1",
        "bjt-xattn-pure-magbal-surdmoe-v1",
        "bjt-xattn-pure-magbal-v1",
        "bjt-xattn-pure-nomagbal-v1",
        "bjt-xattn-pure-base-v1",
        "bjc-xattn-pure-magbal-surdmoe-rankfuse-v2",
        "bjc-xattn-pure-magbal-surdmoe-rankfuse-v1",
        "bjc-xattn-pure-magbal-surdmoe-v1",
        "bjc-xattn-pure-magbal-v1",
        "bjc-xattn-pure-nomagbal-v1",
        "bjc-xattn-pure-base-v1",
    ):
        return True
    if name.endswith(
        (
            "-xattn-pure-magbal-surdmoe-rankfuse-v2",
            "-xattn-pure-magbal-surdmoe-rankfuse-v1",
            "-xattn-pure-magbal-surdmoe-v1",
            "-xattn-pure-magbal-v1",
            "-xattn-pure-nomagbal-v1",
            "-xattn-pure-base-v1",
        )
    ):
        return True
    if "xattnpure" in name:
        return True
    if "xov-" in name and ("xattn" in name or "xattnpure" in name):
        return True
    return False


def is_xattn_series_setting(setting, config=None) -> bool:
    """True for seqsyn-* and later pure-xattn-base climb settings (t434u+ / t450u).

    Name rules (case-insensitive):
      - contains ``seqsyn`` (t434u sequence synergy wave)
      - contains ``xattn`` / ``xattnpure`` (explicit xattn tags / control / magbal)
      - contains ``xov-`` together with ``xattnpure`` (overlays on pure base)
    Config rules (when a dict or JSON/repr string is available):
      - ``synergy_seq_mode == xattn``
      - or ``synergy_seq_pure`` truthy (pure-xattn skeleton)
    """
    name = (setting or "").lower()
    if "seqsyn" in name:
        return True
    if "xattn" in name or "xattnpure" in name:
        return True
    if "xov-" in name and "xattnpure" in name:
        return True
    cfg = config
    if isinstance(cfg, str) and cfg.strip():
        text = cfg.strip()
        try:
            if text.startswith("{"):
                import ast
                import json as _json

                try:
                    cfg = _json.loads(text)
                except Exception:
                    cfg = ast.literal_eval(text)
            else:
                # flat "k=v" or yaml-ish dump — cheap substring fallback
                low = text.lower()
                if "synergy_seq_mode" in low and "xattn" in low:
                    return True
                if "synergy_seq_pure" in low and ("true" in low or ": 1" in low or ": true" in low):
                    return True
                cfg = None
        except Exception:
            cfg = None
    if isinstance(cfg, dict):
        if str(cfg.get("synergy_seq_mode", "") or "").lower() == "xattn":
            return True
        pure = str(cfg.get("synergy_seq_pure", "") or "").lower()
        if pure in {"1", "true", "yes", "y"}:
            return True
    return False


def _append_climb_csv_row(path: Path, lock_path: Path, row: dict) -> Path:
    """Append one climb-history-shaped row under an exclusive lock."""
    path = Path(path)
    lock_path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(CLIMB_HISTORY_COLUMNS)
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            if path.is_file() and path.stat().st_size > 0:
                with open(path, encoding="utf-8", newline="") as handle:
                    existing = next(csv.reader(handle), [])
                if existing == list(LEGACY_CLIMB_HISTORY_COLUMNS):
                    stamp = tokyo_now().replace(":", "").replace("+", "")
                    path.replace(path.with_name(f"{path.stem}.pre_sthgcn.{stamp}{path.suffix}"))
                elif list(existing) != columns:
                    normalize_climb_history_csv(path)
            write_header = not path.is_file() or path.stat().st_size == 0
            with open(path, "a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                if write_header:
                    writer.writeheader()
                writer.writerow(row)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return path


def append_xattn_climb_history(city_root, row_or_report) -> Path:
    """Append one xattn-series row into results/<city>/climb_history_xattn.csv."""
    city_root = Path(city_root)
    if isinstance(row_or_report, dict) and "timestamp" in row_or_report and "test_acc@1" in row_or_report:
        row = {col: row_or_report.get(col, "") for col in CLIMB_HISTORY_COLUMNS}
    else:
        row = climb_history_row(row_or_report)
    return _append_climb_csv_row(
        city_root / "climb_history_xattn.csv",
        city_root / "climb_history_xattn.csv.lock",
        row,
    )


def sync_xattn_climb_history_from_main(city_root) -> dict:
    """Copy matching xattn rows from climb_history.csv → climb_history_xattn.csv.

    Main table is left intact (full audit trail). The xattn file is rewritten as a
    deduped projection (key = setting|timestamp|status|test_acc@1) so re-runs are
    idempotent. Returns counts for reporting.
    """
    city_root = Path(city_root)
    main = city_root / "climb_history.csv"
    out = city_root / "climb_history_xattn.csv"
    columns = list(CLIMB_HISTORY_COLUMNS)
    selected: list[dict] = []
    seen: set[str] = set()
    scanned = 0
    if main.is_file() and main.stat().st_size > 0:
        normalize_climb_history_csv(main)
        with open(main, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                scanned += 1
                setting = row.get("setting") or ""
                cfg = row.get("config")
                if not is_xattn_series_setting(setting, cfg):
                    continue
                key = "|".join(
                    [
                        setting,
                        row.get("timestamp") or "",
                        row.get("status") or "",
                        row.get("test_acc@1") or "",
                    ]
                )
                if key in seen:
                    continue
                seen.add(key)
                selected.append({col: row.get(col, "") for col in columns})
    lock_path = city_root / "climb_history_xattn.csv.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            with open(out, "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
                writer.writeheader()
                for row in selected:
                    writer.writerow(row)
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
    return {
        "main": str(main),
        "xattn": str(out),
        "scanned_main": scanned,
        "copied": len(selected),
        "kept_in_main": True,
    }


def append_climb_history(city_root, report):
    """Append one finished run into results/<city>/climb_history.csv.

    Also mirrors xattn-series rows into climb_history_xattn.csv (main table kept).
    """
    city_root = Path(city_root)
    city_root.mkdir(parents=True, exist_ok=True)
    row = climb_history_row(report)
    path = _append_climb_csv_row(
        city_root / "climb_history.csv",
        city_root / "climb_history.csv.lock",
        row,
    )
    # Dual-write xattn series for fast reporting (main remains the audit source).
    try:
        city_name = city_root.name.lower()
        if city_name == "beijing" and is_xattn_series_setting(
            row.get("setting") or report.get("setting"),
            report.get("config") if isinstance(report, dict) else None,
        ):
            append_xattn_climb_history(city_root, row)
    except Exception:
        # Never block the main history write on sidecar failure.
        pass
    return path


def flat_row(report):
    row = {
        "city": report.get("city"),
        "setting": report.get("setting") or "base",
        "dataset_id": report.get("dataset_id"),
        "gpu": report.get("gpu"),
        "status": report.get("status"),
        "device": report.get("device"),
        "prepare": report.get("prepare"),
        "started_at_tokyo": report.get("started_at_tokyo"),
        "finished_at_tokyo": report.get("finished_at_tokyo"),
        "best_ndcg@10": (report.get("train") or {}).get("best_ndcg@10"),
        "best_selection": (report.get("train") or {}).get("best_selection"),
        "best_epoch": (report.get("train") or {}).get("best_epoch"),
        "protocol": report.get("protocol"),
        "select_by": report.get("select_by"),
        "select_metric": report.get("select_metric") or (report.get("train") or {}).get("select_metric"),
        "test_context": report.get("test_context"),
        "remove_unseen_user_poi": report.get("remove_unseen_user_poi"),
        "signals": report.get("signals"),
        "config": report.get("config"),
        "best_val_ndcg@10": (report.get("train") or {}).get("best_val_ndcg@10"),
        "best_test_ndcg@10": (report.get("train") or {}).get("best_test_ndcg@10"),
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


def write_summary(out_dir, setting=None):
    """Rewrite results/summary.* from every city/setting run.json under out_dir.

    `setting` is kept for callers; aggregation always includes every finished setting
    so a later popularity run does not erase base (or other) rows from the summary.
    """
    out_dir = Path(out_dir)
    reports = collect_run_reports(out_dir)
    _write_json(
        out_dir / "summary.json",
        {"written_at_tokyo": tokyo_now(), "n": len(reports), "runs": reports},
    )
    rows = [flat_row(report) for report in reports]
    columns = []
    seen = set()
    preferred = [
        "city",
        "setting",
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
        "best_selection",
        "best_epoch",
        "protocol",
        "select_by",
        "select_metric",
        "test_context",
        "remove_unseen_user_poi",
        "signals",
        "config",
        "best_test_ndcg@10",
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
        writer = csv.DictWriter(handle, fieldnames=columns or ["city", "setting", "status"], extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    settings = sorted({row.get("setting") or "base" for row in rows}) or [setting or "base"]
    title = ", ".join(settings) if len(settings) <= 6 else f"{len(settings)} settings"
    lines = [
        f"# SURD runs ({title}) ({tokyo_now()} Asia/Tokyo)",
        "",
        "One row per city/setting. Acc@K equals Recall@K because each sample has one target.",
        "Device memory is the whole GPU. A physical GPU runs at most 3 SURD jobs.",
        "",
        "| city | setting | status | gpu | seconds | RSS MiB | GPU MiB | Acc@1 | Acc@5 | Acc@10 | Acc@20 | MRR | NDCG@10 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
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
                    cell("setting", 0),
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


def launch(
    base_config,
    cities,
    gpus,
    out_dir,
    synthetic=False,
    epochs=None,
    max_steps=None,
    reprepare=False,
    resume=False,
    topk=None,
    setting="",
    keep_ckpt_on_breakthrough=None,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    topk = list(topk or [1, 5, 10, 20])
    buckets = assign_cities(cities, gpus)
    label = setting or "base"
    log(f"GPU cap: {MAX_SURD_JOBS_PER_GPU} SURD jobs per physical GPU.")
    log("GPU assignment (round-robin):")
    for gpu, bucket in buckets.items():
        names = ", ".join(city.name for city in bucket) or "(none)"
        log(f"  gpu {gpu}: {names}")
    for city in cities:
        append_city_launch_log(
            city.name,
            setting,
            None,
            f"launch begin setting={label} gpus={','.join(str(g) for g in gpus)}",
        )
    threads = []
    for gpu, bucket in buckets.items():
        if not bucket:
            continue
        thread = threading.Thread(
            target=_run_bucket,
            args=(
                gpu,
                bucket,
                out_dir,
                base_config,
                setting,
                topk,
                synthetic,
                epochs,
                max_steps,
                reprepare,
                resume,
                keep_ckpt_on_breakthrough,
            ),
            daemon=False,
        )
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    reports = write_summary(out_dir, setting or "base")
    launched = setting or "base"
    failed = [
        f"{report.get('city')}/{report.get('setting') or launched}"
        for report in reports
        if report.get("status") != "ok" and (report.get("setting") or "base") == launched
        and report.get("city") in {city.name for city in cities}
    ]
    log(f"wrote {out_dir / 'summary.csv'} ({len(reports)} city/setting rows)")
    for city in cities:
        append_city_launch_log(
            city.name,
            setting,
            None,
            f"launch end setting={label} status={'fail' if any(str(name).startswith(city.name + '/') for name in failed) else 'ok'}",
        )
    if failed:
        log(f"failed: {', '.join(str(name) for name in failed)}")
        return 1
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Run Massive-STEPS cities, at most 3 SURD jobs per GPU")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--config", default="configs/city.yaml")
    parser.add_argument("--setting", default="", help="configs/<city>/<setting>.yaml; empty uses configs/<city>/base.yaml")
    parser.add_argument("--out", default="results")
    parser.add_argument("--gpus", default="0")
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
        "--keep-ckpt-on-breakthrough",
        action="store_true",
        help="after each ok run, keep checkpoints/best.pt only if test Acc@1/Acc@5/NDCG@5 beats climb_history bests",
    )
    return parser.parse_args(argv)


def default_job(argv):
    """Keep explicitly named city profiles, synthetic data and internal workers intact."""
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--worker", action="store_true")
    probe.add_argument("--synthetic", action="store_true")
    probe.add_argument("--setting")
    probe.add_argument("--config", type=Path)
    options, rest = probe.parse_known_args(argv)
    if options.worker or options.synthetic or options.setting not in (None, "", "joint", "ppt_full"):
        return None
    if options.config:
        cfg = yaml.safe_load(options.config.read_text())
        if isinstance(cfg, dict) and (
            "city" in cfg or options.config.parent.name in {c.name for c in CITIES}
        ):
            return None
        rest += ["--config", str(options.config)]
    elif options.setting == "ppt_full":
        rest += ["--config", str(ROOT / "configs/global/ppt.yaml")]
    elif options.setting == "joint":
        rest += ["--config", str(ROOT / "configs/global/attention.yaml")]
    return rest


def main(argv=None):
    args_joint = default_job(argv)
    if args_joint is not None:
        from scripts.train_route_attention import main as experiment_main, DYNAMIC_CONFIG

        return experiment_main(args_joint, default_config=DYNAMIC_CONFIG)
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
    out = args.out
    code = launch(
        args.config,
        select_cities(args.cities),
        parse_gpus(args.gpus),
        out,
        synthetic=args.synthetic,
        epochs=args.epochs,
        max_steps=args.max_steps,
        reprepare=args.reprepare,
        resume=args.resume,
        topk=parse_topk(args.topk),
        setting=args.setting,
        keep_ckpt_on_breakthrough=True if args.keep_ckpt_on_breakthrough else None,
    )
    sys.exit(code)


if __name__ == "__main__":
    main()
