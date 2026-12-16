#!/usr/bin/env python3
"""Shared helpers for the meta-scheduler (schedule-of-schedules).

City schedulers may call ``city_may_launch`` / ``allowed_gpus_for`` before
filling a seat. When meta is disabled (default), those hooks always allow
launches — zero behaviour change for existing Tokyo/Beijing loops.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "meta_scheduler.yaml"

# Keep in sync with scripts.run_all.MAX_SURD_JOBS_PER_GPU (avoid importing
# run_all here so unit tests need no yaml/torch).
DEFAULT_MAX_PER_GPU = 3


@dataclass
class DatasetSpec:
    name: str
    weight: int = 1
    priority: int = 100
    quota: int | None = None
    gpus: list[int] = field(default_factory=lambda: [0, 1, 2, 3])
    scheduler: str | None = None
    stop_file: str = ""
    stop_autogen_file: str = ""
    state_file: str = ""
    honor_stop_autogen: bool = True


@dataclass
class MetaConfig:
    enabled: bool = False
    driver: str = "budgets"  # budgets | launch
    mode: str = "weighted"  # sequential | weighted | partitioned
    max_per_gpu: int = DEFAULT_MAX_PER_GPU
    poll_sec: float = 15.0
    override_city_schedulers: bool = False
    budget_path: str = "results/scheduler/meta_scheduler_budget.json"
    datasets: list[DatasetSpec] = field(default_factory=list)
    source_path: Path | None = None
    mtime: float | None = None


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal YAML subset (mappings/lists/scalars) — no PyYAML required."""
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return _parse_yaml_lite(text)


def _parse_yaml_lite(text: str) -> dict[str, Any]:
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    pending_key: str | None = None

    def parse_scalar(raw: str) -> Any:
        s = raw.strip()
        if s == "" or s == "null" or s == "~":
            return None
        if s in ("true", "True"):
            return True
        if s in ("false", "False"):
            return False
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            return [parse_scalar(p) for p in inner.split(",")]
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return s[1:-1]
        try:
            if "." in s:
                return float(s)
            return int(s)
        except ValueError:
            return s

    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        content = line.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item_raw = content[2:].strip()
            if isinstance(parent, list):
                if ":" in item_raw and not item_raw.startswith("["):
                    key, _, val = item_raw.partition(":")
                    obj: dict[str, Any] = {key.strip(): parse_scalar(val)} if val.strip() else {key.strip(): {}}
                    parent.append(obj)
                    if not val.strip():
                        stack.append((indent, obj[key.strip()]))
                    else:
                        stack.append((indent, obj))
                else:
                    parent.append(parse_scalar(item_raw))
            elif isinstance(parent, dict) and pending_key is not None:
                lst: list[Any] = []
                parent[pending_key] = lst
                stack.append((indent, lst))
                pending_key = None
                # reprocess as list item
                if ":" in item_raw and not item_raw.startswith("["):
                    key, _, val = item_raw.partition(":")
                    obj = {key.strip(): parse_scalar(val)} if val.strip() else {key.strip(): {}}
                    lst.append(obj)
                    stack.append((indent, obj if val.strip() else obj[key.strip()]))
                else:
                    lst.append(parse_scalar(item_raw))
            continue

        if ":" in content:
            key, _, val = content.partition(":")
            key = key.strip()
            val = val.strip()
            if not isinstance(parent, dict):
                continue
            if val == "":
                parent[key] = {}
                pending_key = key
                stack.append((indent, parent[key]))
            else:
                parent[key] = parse_scalar(val)
                pending_key = None
    return root


def load_config(path: Path | None = None) -> MetaConfig:
    path = Path(path) if path is not None else DEFAULT_CONFIG
    if not path.is_file():
        return MetaConfig(source_path=path)
    text = path.read_text(encoding="utf-8")
    raw = _parse_simple_yaml(text)
    datasets = []
    for item in raw.get("datasets") or []:
        if not isinstance(item, dict):
            continue
        gpus = item.get("gpus") or [0, 1, 2, 3]
        gpus = [int(g) for g in gpus]
        quota = item.get("quota")
        datasets.append(
            DatasetSpec(
                name=str(item.get("name") or "").strip(),
                weight=max(1, int(item.get("weight") or 1)),
                priority=int(item.get("priority") or 100),
                quota=int(quota) if quota is not None else None,
                gpus=gpus,
                scheduler=(str(item["scheduler"]) if item.get("scheduler") else None),
                stop_file=str(item.get("stop_file") or f"results/scheduler/{item.get('name')}/QUEUE_STOP"),
                stop_autogen_file=str(
                    item.get("stop_autogen_file") or f"results/scheduler/{item.get('name')}/STOP_AUTOGEN"
                ),
                state_file=str(
                    item.get("state_file") or f"results/scheduler/{item.get('name')}/queue_scheduler_state.json"
                ),
                honor_stop_autogen=bool(item.get("honor_stop_autogen", True)),
            )
        )
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = None
    return MetaConfig(
        enabled=bool(raw.get("enabled", False)),
        driver=str(raw.get("driver") or "budgets"),
        mode=str(raw.get("mode") or "weighted"),
        max_per_gpu=int(raw.get("max_per_gpu") or DEFAULT_MAX_PER_GPU),
        poll_sec=float(raw.get("poll_sec") or 15),
        override_city_schedulers=bool(raw.get("override_city_schedulers", False)),
        budget_path=str(raw.get("budget_path") or "results/scheduler/meta_scheduler_budget.json"),
        datasets=[d for d in datasets if d.name],
        source_path=path,
        mtime=mtime,
    )


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _is_surd_worker(cmd: str) -> bool:
    if "scripts/run_all.py" in cmd and "--worker" in cmd:
        return True
    return "scripts/train.py" in cmd or "scripts/prepare.py" in cmd or "scripts/evaluate.py" in cmd


def global_gpu_job_counts(gpus: list[int] | None = None) -> dict[int, int]:
    """Count live SURD workers per physical GPU (all cities)."""
    gpus = list(gpus) if gpus is not None else [0, 1, 2, 3]
    counts = {g: 0 for g in gpus}
    proc = Path("/proc")
    if not proc.is_dir():
        return counts
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(int(entry.name))
        if not _is_surd_worker(cmd):
            continue
        m = re.search(r"--gpu\s+(\d+)", cmd)
        if not m:
            # CUDA_VISIBLE_DEVICES fallback
            try:
                env = Path(f"/proc/{entry.name}/environ").read_bytes()
            except OSError:
                continue
            devices = []
            for item in env.split(b"\0"):
                if item.startswith(b"CUDA_VISIBLE_DEVICES="):
                    text = item.split(b"=", 1)[1].decode("utf-8", "ignore")
                    devices = [p.strip() for p in text.split(",") if p.strip() != ""]
                    break
            if len(devices) == 1 and devices[0].isdigit():
                g = int(devices[0])
                if g in counts:
                    counts[g] += 1
            continue
        g = int(m.group(1))
        if g in counts:
            counts[g] += 1
    return counts


def city_from_cmd(cmd: str) -> str | None:
    m = re.search(r"--city(?:s)?\s+(\S+)", cmd)
    if m:
        return m.group(1).split(",")[0].strip()
    m = re.search(r"results/([A-Za-z0-9_-]+)/", cmd)
    if m:
        return m.group(1)
    return None


def running_by_city(gpus: list[int] | None = None) -> dict[str, dict[str, int]]:
    """city -> {setting: gpu} for live workers."""
    gpus = list(gpus) if gpus is not None else [0, 1, 2, 3]
    out: dict[str, dict[str, int]] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return out
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(int(entry.name))
        if not _is_surd_worker(cmd):
            continue
        city = city_from_cmd(cmd)
        if not city:
            continue
        setting = None
        m = re.search(r"--setting\s+(\S+)", cmd)
        if m:
            setting = m.group(1)
        else:
            m = re.search(rf"results/{re.escape(city)}/([^/\s]+)/", cmd)
            if m:
                setting = m.group(1)
        if not setting:
            setting = f"pid{entry.name}"
        g = None
        mg = re.search(r"--gpu\s+(\d+)", cmd)
        if mg:
            g = int(mg.group(1))
        if g is None or g not in gpus:
            continue
        out.setdefault(city, {})[setting] = g
    return out


def city_scheduler_pids() -> dict[str, list[int]]:
    """Detect live per-city queue scheduler processes (not --run-one)."""
    found: dict[str, list[int]] = {}
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        cmd = _cmdline(pid)
        if "--run-one" in cmd:
            continue
        for city, needle in (
            ("tokyo", "tokyo_queue_scheduler.py"),
            ("beijing", "beijing_queue_scheduler.py"),
        ):
            if needle in cmd:
                found.setdefault(city, []).append(pid)
    return found


def stop_present(root: Path, rel: str) -> bool:
    return (root / rel).is_file() if rel else False


def load_state_queue(root: Path, rel: str) -> list[str]:
    path = root / rel
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [s for s in (data.get("queue") or []) if isinstance(s, str)]


def import_scheduler(module_name: str | None):
    if not module_name:
        return None
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def dataset_active(cfg: MetaConfig, ds: DatasetSpec, root: Path | None = None) -> bool:
    root = root or ROOT
    if stop_present(root, ds.stop_file):
        return False
    return True


def dataset_has_pending(
    cfg: MetaConfig,
    ds: DatasetSpec,
    root: Path | None = None,
    running: dict[str, int] | None = None,
) -> bool:
    """True if the dataset queue looks non-empty after removing running heads."""
    root = root or ROOT
    if not dataset_active(cfg, ds, root):
        return False
    q = load_state_queue(root, ds.state_file)
    run = set((running or {}).keys())
    pending = [s for s in q if s not in run]
    if pending:
        return True
    # Module may refill (autogen); treat as pending unless STOP_AUTOGEN.
    if ds.honor_stop_autogen and stop_present(root, ds.stop_autogen_file):
        return False
    mod = import_scheduler(ds.scheduler)
    if mod is None:
        return False
    # If scheduler is importable and no STOP_AUTOGEN, assume it can create work.
    return True


def allocate_budgets(
    cfg: MetaConfig,
    *,
    root: Path | None = None,
    gpu_counts: dict[int, int] | None = None,
    running_cities: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Compute per-dataset allowed GPUs and remaining seat quotas for this tick."""
    root = root or ROOT
    all_gpus = sorted({g for ds in cfg.datasets for g in ds.gpus}) or [0, 1, 2, 3]
    gpu_counts = gpu_counts if gpu_counts is not None else global_gpu_job_counts(all_gpus)
    running_cities = running_cities if running_cities is not None else running_by_city(all_gpus)

    free: dict[int, int] = {
        g: max(0, cfg.max_per_gpu - int(gpu_counts.get(g, 0))) for g in all_gpus
    }
    city_running_n = {ds.name: len(running_cities.get(ds.name) or {}) for ds in cfg.datasets}

    active = []
    for ds in cfg.datasets:
        if not dataset_active(cfg, ds, root):
            continue
        run_map = running_cities.get(ds.name) or {}
        has = dataset_has_pending(cfg, ds, root, running=run_map)
        # Idle backfill: even without pending, keep running count for quota math;
        # only datasets with pending (or already running under sequential) get new seats.
        active.append((ds, has))

    budgets: dict[str, Any] = {
        "enabled": cfg.enabled,
        "driver": cfg.driver,
        "mode": cfg.mode,
        "max_per_gpu": cfg.max_per_gpu,
        "free": dict(free),
        "gpu_counts": dict(gpu_counts),
        "datasets": {},
        "ts": time.time(),
    }

    def init_budget(ds: DatasetSpec) -> dict[str, Any]:
        used = city_running_n.get(ds.name, 0)
        rem_quota = None if ds.quota is None else max(0, ds.quota - used)
        return {
            "gpus": list(ds.gpus),
            "weight": ds.weight,
            "priority": ds.priority,
            "quota": ds.quota,
            "quota_remaining": rem_quota,
            "running": used,
            "allowed_gpus": [],
            "launch_slots": 0,
            "pending": False,
            "stopped": stop_present(root, ds.stop_file),
            "stop_autogen": stop_present(root, ds.stop_autogen_file),
        }

    for ds, _has in active:
        budgets["datasets"][ds.name] = init_budget(ds)
    for ds in cfg.datasets:
        if ds.name not in budgets["datasets"]:
            budgets["datasets"][ds.name] = init_budget(ds)
            budgets["datasets"][ds.name]["stopped"] = stop_present(root, ds.stop_file)

    pending_ds = [ds for ds, has in active if has]
    # Backfill: if nobody pending, nothing to allocate.
    if not pending_ds:
        return budgets

    if cfg.mode == "sequential":
        pending_ds.sort(key=lambda d: d.priority)
        chosen = pending_ds[0]
        slots = 0
        allowed = []
        for g in chosen.gpus:
            can = free.get(g, 0)
            if can <= 0:
                continue
            b = budgets["datasets"][chosen.name]
            if b["quota_remaining"] is not None and b["quota_remaining"] <= 0:
                break
            take = can
            if b["quota_remaining"] is not None:
                take = min(take, b["quota_remaining"])
            if take <= 0:
                continue
            allowed.append(g)
            slots += take
            free[g] -= take
            if b["quota_remaining"] is not None:
                b["quota_remaining"] -= take
        budgets["datasets"][chosen.name]["allowed_gpus"] = allowed
        budgets["datasets"][chosen.name]["launch_slots"] = slots
        budgets["datasets"][chosen.name]["pending"] = True
        return budgets

    if cfg.mode == "partitioned":
        for ds in pending_ds:
            b = budgets["datasets"][ds.name]
            b["pending"] = True
            allowed = []
            slots = 0
            for g in ds.gpus:
                can = free.get(g, 0)
                if can <= 0:
                    continue
                take = can
                if b["quota_remaining"] is not None:
                    take = min(take, b["quota_remaining"])
                if take <= 0:
                    continue
                allowed.append(g)
                slots += take
                free[g] -= take
                if b["quota_remaining"] is not None:
                    b["quota_remaining"] -= take
            b["allowed_gpus"] = allowed
            b["launch_slots"] = slots
        # Idle-seat backfill onto other pending datasets' GPU lists if still free.
        for g, can in list(free.items()):
            if can <= 0:
                continue
            for ds in sorted(pending_ds, key=lambda d: d.priority):
                if g not in ds.gpus:
                    continue
                b = budgets["datasets"][ds.name]
                take = can
                if b["quota_remaining"] is not None:
                    take = min(take, b["quota_remaining"])
                if take <= 0:
                    continue
                if g not in b["allowed_gpus"]:
                    b["allowed_gpus"].append(g)
                b["launch_slots"] += take
                free[g] -= take
                if b["quota_remaining"] is not None:
                    b["quota_remaining"] -= take
                break
        return budgets

    # weighted round-robin seat assignment across free GPU seats
    for ds in pending_ds:
        budgets["datasets"][ds.name]["pending"] = True

    # Expand RR tokens by weight
    order: list[DatasetSpec] = []
    for ds in sorted(pending_ds, key=lambda d: (d.priority, d.name)):
        order.extend([ds] * max(1, ds.weight))
    if not order:
        return budgets

    idx = 0
    # Assign one seat at a time from free pools
    progress = True
    while progress:
        progress = False
        for g in list(all_gpus):
            if free.get(g, 0) <= 0:
                continue
            # find next dataset that can use this GPU
            tried = 0
            while tried < len(order):
                ds = order[idx % len(order)]
                idx += 1
                tried += 1
                if g not in ds.gpus:
                    continue
                b = budgets["datasets"][ds.name]
                if b["quota_remaining"] is not None and b["quota_remaining"] <= 0:
                    continue
                if g not in b["allowed_gpus"]:
                    b["allowed_gpus"].append(g)
                b["launch_slots"] += 1
                free[g] -= 1
                if b["quota_remaining"] is not None:
                    b["quota_remaining"] -= 1
                progress = True
                break
    return budgets


def write_budget(cfg: MetaConfig, budget: dict[str, Any], root: Path | None = None) -> Path:
    root = root or ROOT
    path = root / cfg.budget_path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def read_budget(cfg: MetaConfig | None = None, root: Path | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    root = root or ROOT
    path = root / cfg.budget_path
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def city_may_launch(city: str, gpu: int, root: Path | None = None) -> bool:
    """Hook for per-city schedulers. Always True when meta is disabled."""
    cfg = load_config()
    if not cfg.enabled:
        return True
    root = root or ROOT
    budget = read_budget(cfg, root)
    if not budget.get("enabled"):
        return True
    ds = budget.get("datasets", {}).get(city) or {}
    if ds.get("stopped"):
        return False
    allowed = ds.get("allowed_gpus")
    if allowed is None:
        return True
    if int(gpu) not in {int(x) for x in allowed}:
        return False
    # Soft quota: if launch_slots hit 0, still allow if this GPU is allowed and
    # free capacity exists (city scheduler also checks global max). When slots
    # are explicitly 0 and allowed empty, block.
    if not allowed:
        return False
    return True


def allowed_gpus_for(city: str, root: Path | None = None) -> list[int] | None:
    """None => unrestricted (meta off). Else list of GPUs the city may fill."""
    cfg = load_config()
    if not cfg.enabled:
        return None
    budget = read_budget(cfg, root or ROOT)
    if not budget.get("enabled"):
        return None
    ds = budget.get("datasets", {}).get(city) or {}
    return [int(g) for g in (ds.get("allowed_gpus") or [])]
