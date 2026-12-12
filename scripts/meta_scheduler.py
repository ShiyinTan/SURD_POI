#!/usr/bin/env python3
"""Meta-scheduler: coordinate per-dataset climb queues (Tokyo / Beijing / …).

Default OFF via configs/meta_scheduler.yaml (`enabled: false`) — existing city
schedulers and the Tokyo watchdog are unchanged until you enable it.

Usage:
  python scripts/meta_scheduler.py status
  python scripts/meta_scheduler.py dry-run
  python scripts/meta_scheduler.py run            # daemon; live-reloads config
  python scripts/meta_scheduler.py once           # single tick

See store docs or comments in configs/meta_scheduler.yaml.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.meta_scheduler_lib import (  # noqa: E402
    MetaConfig,
    allocate_budgets,
    city_scheduler_pids,
    dataset_active,
    global_gpu_job_counts,
    import_scheduler,
    load_config,
    load_state_queue,
    running_by_city,
    stop_present,
    write_budget,
)

LOGS = ROOT / "logs"
PID_FILE = ROOT / "results" / "scheduler" / "meta_scheduler.pid"
HEARTBEAT = ROOT / "results" / "scheduler" / "meta_scheduler.heartbeat"


def log(msg: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"[meta] {msg}"
    print(line, flush=True)
    with open(LOGS / "meta-scheduler.out", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _peek_next(ds, root: Path, running: dict[str, int]) -> str | None:
    q = load_state_queue(root, ds.state_file)
    for s in q:
        if s not in running:
            return s
    mod = import_scheduler(ds.scheduler)
    if mod is None:
        return None
    # Ask the city module to refill, then re-read state / in-memory queue.
    try:
        state = {}
        if hasattr(mod, "load_state"):
            state = mod.load_state()
        if hasattr(mod, "ensure_queue"):
            mod.ensure_queue(state)
            if hasattr(mod, "save_state"):
                mod.save_state(state)
        for s in state.get("queue") or []:
            if isinstance(s, str) and s not in running:
                if hasattr(mod, "protocol_ok") and mod.protocol_ok(s):
                    continue
                if hasattr(mod, "setting_yaml") and not mod.setting_yaml(s).is_file():
                    continue
                return s
    except Exception as exc:  # noqa: BLE001
        log(f"ensure_queue {ds.name} skipped: {exc!r}")
    return None


def _launch(ds, setting: str, gpu: int, *, dry_run: bool) -> int | None:
    mod = import_scheduler(ds.scheduler)
    if dry_run:
        log(f"DRY-RUN LAUNCH {ds.name}/{setting} gpu={gpu}")
        return -1
    if mod is not None and hasattr(mod, "launch"):
        return int(mod.launch(setting, gpu))
    # Fallback: invoke city scheduler --run-one if the script exists.
    script = None
    if ds.scheduler and ds.scheduler.endswith("_queue_scheduler"):
        script = ROOT / "scripts" / f"{ds.name}_queue_scheduler.py"
    if script is None or not script.is_file():
        script = ROOT / "scripts" / f"{ds.name}_queue_scheduler.py"
    if not script.is_file():
        log(f"no launcher for {ds.name}; skip {setting}")
        return None
    log(f"LAUNCH {ds.name}/{setting} gpu={gpu} via {script.name}")
    proc = subprocess.Popen(
        [sys.executable, str(script), "--run-one", setting, str(gpu)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    return proc.pid


def format_status(cfg: MetaConfig, budget: dict | None = None) -> str:
    all_gpus = sorted({g for ds in cfg.datasets for g in ds.gpus}) or [0, 1, 2, 3]
    counts = global_gpu_job_counts(all_gpus)
    by_city = running_by_city(all_gpus)
    lines = []
    lines.append(
        f"meta enabled={cfg.enabled} driver={cfg.driver} mode={cfg.mode} "
        f"max_per_gpu={cfg.max_per_gpu}"
    )
    lines.append(f"GPU counts: {counts}  (cap {cfg.max_per_gpu}/GPU)")
    sched_pids = city_scheduler_pids()
    if sched_pids:
        lines.append(f"city schedulers alive: {sched_pids}")
    else:
        lines.append("city schedulers alive: (none)")
    for ds in cfg.datasets:
        run = by_city.get(ds.name) or {}
        q = load_state_queue(ROOT, ds.state_file)
        stopped = stop_present(ROOT, ds.stop_file)
        sa = stop_present(ROOT, ds.stop_autogen_file)
        b = (budget or {}).get("datasets", {}).get(ds.name) or {}
        lines.append(
            f"  [{ds.name}] stopped={stopped} stop_autogen={sa} "
            f"running={len(run)} queued={len(q)} "
            f"allowed_gpus={b.get('allowed_gpus')} slots={b.get('launch_slots')} "
            f"weight={ds.weight} priority={ds.priority} gpus={ds.gpus}"
        )
        if run:
            for setting, g in sorted(run.items(), key=lambda x: (x[1], x[0])):
                lines.append(f"      run gpu{g} {setting}")
        for i, s in enumerate(q[:8], 1):
            lines.append(f"      q{i:02d} {s}")
        if len(q) > 8:
            lines.append(f"      ... +{len(q) - 8} more")
    # per-GPU view
    lines.append("per-GPU:")
    for g in all_gpus:
        jobs = []
        for city, mapping in by_city.items():
            for setting, gg in mapping.items():
                if gg == g:
                    jobs.append(f"{city}/{setting}")
        lines.append(f"  gpu{g} ({counts.get(g, 0)}/{cfg.max_per_gpu}): {', '.join(jobs) or '(idle)'}")
    return "\n".join(lines)


def tick(cfg: MetaConfig, *, dry_run: bool = False) -> dict:
    budget = allocate_budgets(cfg, root=ROOT)
    write_budget(cfg, budget, ROOT)

    if not cfg.enabled:
        return budget

    if cfg.driver != "launch":
        return budget

    sched_pids = city_scheduler_pids()
    if sched_pids and not cfg.override_city_schedulers:
        log(
            f"driver=launch but city schedulers still running {sched_pids}; "
            "not launching (set override_city_schedulers: true or stop them)"
        )
        return budget

    by_city = running_by_city()
    gpu_counts = dict(budget.get("gpu_counts") or global_gpu_job_counts())

    # Launch up to launch_slots per dataset on allowed GPUs
    for ds in cfg.datasets:
        if not dataset_active(cfg, ds, ROOT):
            continue
        b = budget["datasets"].get(ds.name) or {}
        slots = int(b.get("launch_slots") or 0)
        allowed = [int(g) for g in (b.get("allowed_gpus") or [])]
        if slots <= 0 or not allowed:
            continue
        running = by_city.get(ds.name) or {}
        launched = 0
        for g in allowed:
            while launched < slots and gpu_counts.get(g, 0) < cfg.max_per_gpu:
                nxt = _peek_next(ds, ROOT, running)
                if nxt is None:
                    break
                pid = _launch(ds, nxt, g, dry_run=dry_run)
                if pid is None:
                    break
                running[nxt] = g
                by_city.setdefault(ds.name, {})[nxt] = g
                gpu_counts[g] = gpu_counts.get(g, 0) + 1
                launched += 1
                if not dry_run:
                    time.sleep(0.5)
        b["launched_this_tick"] = launched
    return budget


def cmd_status(_: argparse.Namespace) -> int:
    cfg = load_config()
    budget = allocate_budgets(cfg, root=ROOT)
    if cfg.enabled:
        write_budget(cfg, budget, ROOT)
    print(format_status(cfg, budget))
    return 0


def cmd_dry_run(args: argparse.Namespace) -> int:
    cfg = load_config()
    # Simulate as if enabled so allocation is visible.
    cfg.enabled = True
    if args.mode:
        cfg.mode = args.mode
    if args.driver:
        cfg.driver = args.driver
    log(f"dry-run start mode={cfg.mode} driver={cfg.driver}")
    budget = tick(cfg, dry_run=True)
    print(format_status(cfg, budget))
    print(json.dumps(budget.get("datasets", {}), indent=2))
    return 0


def cmd_once(_: argparse.Namespace) -> int:
    cfg = load_config()
    if not cfg.enabled:
        log("enabled=false — idle tick (budgets not enforced)")
        print(format_status(cfg, allocate_budgets(cfg, root=ROOT)))
        return 0
    budget = tick(cfg, dry_run=False)
    print(format_status(cfg, budget))
    return 0


def cmd_run(_: argparse.Namespace) -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    log(f"daemon start pid={os.getpid()} config={load_config().source_path}")
    last_mtime = None
    while True:
        cfg = load_config()
        HEARTBEAT.write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n", encoding="utf-8")
        if cfg.mtime != last_mtime:
            log(
                f"config reload enabled={cfg.enabled} mode={cfg.mode} "
                f"driver={cfg.driver} datasets={[d.name for d in cfg.datasets]}"
            )
            last_mtime = cfg.mtime
        if not cfg.enabled:
            # Still publish an empty/disabled budget so hooks stay permissive.
            budget = allocate_budgets(cfg, root=ROOT)
            budget["enabled"] = False
            write_budget(cfg, budget, ROOT)
            time.sleep(max(1.0, cfg.poll_sec))
            continue
        tick(cfg, dry_run=False)
        time.sleep(max(1.0, cfg.poll_sec))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_status = sub.add_parser("status", help="print running/queued per dataset and GPU")
    p_status.set_defaults(func=cmd_status)

    p_dry = sub.add_parser("dry-run", help="simulate one allocation/launch tick")
    p_dry.add_argument("--mode", choices=["sequential", "weighted", "partitioned"])
    p_dry.add_argument("--driver", choices=["budgets", "launch"])
    p_dry.set_defaults(func=cmd_dry_run)

    p_once = sub.add_parser("once", help="single live tick")
    p_once.set_defaults(func=cmd_once)

    p_run = sub.add_parser("run", help="daemon loop (live-reloads yaml)")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
