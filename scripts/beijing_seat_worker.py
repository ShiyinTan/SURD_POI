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
IDLE_SEC = 0.2
PY = sys.executable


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

    from scripts.beijing_queue_scheduler import is_seed_scan_setting, protocol_ok, setting_yaml

    RESULTS.mkdir(parents=True, exist_ok=True)
    lock_path = RESULTS / "queue_scheduler_state.json.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            state = _load_state()
            q = [s for s in (state.get("queue") or []) if isinstance(s, str)]
            chosen = None
            new_q: list[str] = []
            for s in q:
                if is_seed_scan_setting(s) or protocol_ok(s) or not setting_yaml(s).is_file():
                    continue
                if chosen is None:
                    chosen = s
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
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env={**os.environ, "PYTHONUNBUFFERED": "1"})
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
    print(f"[seat] start gpu={args.gpu} slot={args.slot} pid={os.getpid()}", flush=True)
    idle_rounds = 0
    while True:
        if STOP.is_file() or SEAT_STOP.is_file():
            print("[seat] stop file present; exit", flush=True)
            return 0
        setting = claim_next(args.gpu)
        if not setting:
            idle_rounds += 1
            time.sleep(IDLE_SEC)
            continue
        idle_rounds = 0
        try:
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
            # skip failed — do not hold the seat
            continue


if __name__ == "__main__":
    raise SystemExit(main())
