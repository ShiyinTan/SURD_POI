#!/usr/bin/env python3
"""Resident Beijing seat worker: loop claim→train→archive (seed=0 method climb).

One process holds one GPU seat at a time. Avoids per-job process spawn from the
scheduler. Stop with results/beijing/QUEUE_STOP or SEAT_STOP.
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
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from scripts import beijing_schedule_log as schedule_log  # noqa: E402
from scripts.beijing_prepared_cache import ensure_prepared_link  # noqa: E402

RESULTS = ROOT / "results" / "beijing"
CFG = ROOT / "configs" / "beijing"
STATE = RESULTS / "queue_scheduler_state.json"
STOP = RESULTS / "QUEUE_STOP"
SEAT_STOP = RESULTS / "SEAT_STOP"
SCHEDULE_LOG = RESULTS / "schedule_log.csv"
SEAT_ROOT = Path("/tmp/surd_poi_gpu_slots")
IDLE_SEC = 0.15
PY = sys.executable


def _hold_seat(gpu: int) -> Path:
    """Occupy one GPU seat for the lifetime of this worker (closes refill gaps)."""
    d = SEAT_ROOT / f"gpu{int(gpu)}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / str(os.getpid())
    path.write_text(f"seat_worker {os.getpid()}\n", encoding="utf-8")
    return path


def _release_held_seat(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _load_state() -> dict:
    if not STATE.is_file():
        return {"queue": [], "launched": [], "done": []}
    try:
        return json.loads(STATE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"queue": [], "launched": [], "done": []}


def _save_state(state: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE)


def claim_next(gpu: int) -> str | None:
    """Atomically pop the next non-seed, not-done setting from the shared queue."""
    import fcntl

    from scripts.beijing_queue_scheduler import (
        _climb_history_ok_settings,
        is_seed_scan_setting,
        protocol_ok,
        running_settings,
        setting_yaml,
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    lock_path = RESULTS / "queue_scheduler_state.json.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            state = _load_state()
            q = [s for s in (state.get("queue") or []) if isinstance(s, str)]
            chosen = None
            new_q: list[str] = []
            from scripts.beijing_climb_autogen import XATTN_PURE_CONTRASTS

            live = set(running_settings())
            ok_hist = _climb_history_ok_settings()
            for s in q:
                # Keep xattn base+ablations runnable after abort/error history, but
                # never relaunch a contrast that already has an ok sthgcn row.
                keep_control = s in XATTN_PURE_CONTRASTS and s not in ok_hist
                if is_seed_scan_setting(s) or not setting_yaml(s).is_file():
                    continue
                # Never double-claim a setting already training on another seat.
                if s in live:
                    continue
                if protocol_ok(s) and not keep_control:
                    continue
                if chosen is None:
                    chosen = s
                    live.add(s)
                    continue
                if s not in new_q:
                    new_q.append(s)
            state["queue"] = new_q
            if chosen is not None:
                state.setdefault("launched", []).append(
                    {
                        "setting": chosen,
                        "gpu": gpu,
                        "pid": os.getpid(),
                        "at": schedule_log.tokyo_now(),
                    }
                )
            _save_state(state)
            return chosen
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def run_setting(setting: str, gpu: int) -> int:
    from scripts.run_all import prepared_ready

    ensure_prepared_link(setting)
    cmd = [
        PY,
        str(ROOT / "scripts" / "run_all.py"),
        "--cities",
        "beijing",
        "--setting",
        setting,
        "--gpus",
        str(gpu),
        "--keep-ckpt-on-breakthrough",
    ]
    prep = RESULTS / setting / "prepared"
    if not prepared_ready(prep):
        cmd.append("--reprepare")
    print(f"[seat gpu={gpu} pid={os.getpid()}] RUN {setting}", flush=True)
    schedule_log.mark_queued([setting], path=SCHEDULE_LOG, config_dir=CFG, schedule_pid=os.getpid())
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "SURD_SEAT_HELD": "1",
        "CUDA_VISIBLE_DEVICES": str(gpu),
    }
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    schedule_log.mark_started(
        setting,
        gpu=gpu,
        path=SCHEDULE_LOG,
        config_dir=CFG,
        setting_pid=proc.pid,
        schedule_pid=os.getpid(),
    )
    code = proc.wait()
    status = schedule_log.STATUS_DONE if code == 0 else schedule_log.STATUS_FAILED
    rj = RESULTS / setting / "run.json"
    if rj.is_file():
        try:
            report = json.loads(rj.read_text(encoding="utf-8"))
            if report.get("status") == "ok":
                status = schedule_log.STATUS_DONE
            elif report.get("status") == "error":
                status = schedule_log.STATUS_FAILED
        except (OSError, json.JSONDecodeError):
            pass
    schedule_log.mark_ended(setting, status=status, path=SCHEDULE_LOG, gpu=gpu, setting_pid=proc.pid)
    try:
        from scripts.beijing_prepared_cache import publish_prepared

        publish_prepared(setting)
    except Exception:
        pass
    try:
        from scripts.beijing_queue_scheduler import archive_and_delete_setting

        archive_and_delete_setting(setting)
    except Exception as exc:  # noqa: BLE001
        print(f"[seat] archive skipped {setting}: {exc!r}", flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--slot", type=int, default=0)
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    pid_path = RESULTS / f"seat_worker_gpu{args.gpu}_slot{args.slot}.pid"
    pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    held = _hold_seat(args.gpu)
    print(
        f"[seat] start gpu={args.gpu} slot={args.slot} pid={os.getpid()} held={held}",
        flush=True,
    )
    pending: str | None = None
    try:
        while True:
            # Re-assert seat file each loop (survives external reap/clear).
            if held is None or not held.is_file():
                held = _hold_seat(args.gpu)
            if STOP.is_file() or SEAT_STOP.is_file():
                print("[seat] stop file present; exit", flush=True)
                return 0
            setting = pending or claim_next(args.gpu)
            pending = None
            if not setting:
                time.sleep(IDLE_SEC)
                continue
            # Prefetch prepared for the *next* claim while current job runs? 
            # Claim-after-run keeps lock simple; prepared cache removes ~28s.
            try:
                ensure_prepared_link(setting)
                run_setting(setting, args.gpu)
            except Exception as exc:  # noqa: BLE001
                print(f"[seat] error {setting}: {exc!r}", flush=True)
                try:
                    schedule_log.mark_ended(
                        setting,
                        status=schedule_log.STATUS_FAILED,
                        path=SCHEDULE_LOG,
                        gpu=args.gpu,
                    )
                except Exception:
                    pass
                # skip failed — seat stay held by this worker
                continue
            # Immediately claim next so gap is claim+start only (no idle poll).
            pending = claim_next(args.gpu)
    finally:
        _release_held_seat(held)


if __name__ == "__main__":
    raise SystemExit(main())
