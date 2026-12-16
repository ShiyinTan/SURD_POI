#!/usr/bin/env python3
"""Restart tokyo_queue_scheduler.py if it dies unexpectedly.

Intended to run from the SURD_POI_sthgcn worktree (same ROOT as the scheduler).
Does nothing when results/scheduler/tokyo/QUEUE_STOP exists. Writes its own pid to
results/scheduler/tokyo/queue_scheduler_watchdog.pid and appends to queue_scheduler.out.

Usage:
  python scripts/tokyo_scheduler_watchdog.py           # one check
  python scripts/tokyo_scheduler_watchdog.py --loop    # poll every --interval sec
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "tokyo"
SCHED = ROOT / "results" / "scheduler" / "tokyo"
STOP = SCHED / "QUEUE_STOP"
PID_FILE = SCHED / "queue_scheduler.pid"
HEARTBEAT = SCHED / "queue_scheduler.heartbeat"
WATCH_PID = SCHED / "queue_scheduler_watchdog.pid"
OUT = SCHED / "queue_scheduler.out"
SCHEDULER = ROOT / "scripts" / "tokyo_queue_scheduler.py"
PYTHON = sys.executable
TOKYO = ZoneInfo("Asia/Tokyo")
# Consider the scheduler hung if heartbeat is older than this (seconds).
HEARTBEAT_STALE_SEC = 180


def now() -> str:
    return datetime.now(TOKYO).isoformat(timespec="seconds")


def log(msg: str) -> None:
    line = f"[{now()} watchdog] {msg}"
    print(line, flush=True)
    SCHED.mkdir(parents=True, exist_ok=True)
    with OUT.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def scheduler_alive() -> tuple[bool, str]:
    if not PID_FILE.is_file():
        return False, "no_pidfile"
    text = PID_FILE.read_text(encoding="utf-8").strip()
    if not text.isdigit():
        return False, "bad_pidfile"
    pid = int(text)
    if not Path(f"/proc/{pid}").exists():
        return False, f"dead_pid:{pid}"
    cmd = cmdline(pid)
    if "tokyo_queue_scheduler.py" not in cmd or "--run-one" in cmd:
        return False, f"pid_not_scheduler:{pid}"
    if HEARTBEAT.is_file():
        try:
            age = time.time() - HEARTBEAT.stat().st_mtime
        except OSError:
            age = 0.0
        if age > HEARTBEAT_STALE_SEC:
            return False, f"stale_heartbeat:{age:.0f}s"
    return True, f"ok:{pid}"


def start_scheduler() -> int:
    SCHED.mkdir(parents=True, exist_ok=True)
    out = OUT.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        [PYTHON, str(SCHEDULER)],
        cwd=str(ROOT),
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    PID_FILE.write_text(str(proc.pid) + "\n", encoding="utf-8")
    log(f"restarted scheduler pid={proc.pid} root={ROOT}")
    return proc.pid


def check_once() -> int:
    if STOP.is_file():
        log("QUEUE_STOP present; not restarting")
        return 0
    alive, reason = scheduler_alive()
    if alive:
        log(f"scheduler healthy ({reason})")
        return 0
    log(f"scheduler down ({reason}); restarting")
    start_scheduler()
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop", action="store_true", help="Keep polling")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between checks in --loop")
    args = parser.parse_args(argv)
    SCHED.mkdir(parents=True, exist_ok=True)
    WATCH_PID.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    if not args.loop:
        check_once()
        return 0
    log(f"watchdog loop start interval={args.interval}s root={ROOT}")
    while True:
        if STOP.is_file():
            log("QUEUE_STOP present; watchdog exiting")
            return 0
        try:
            check_once()
        except Exception as exc:  # noqa: BLE001
            log(f"watchdog error: {exc!r}")
        time.sleep(max(5, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
