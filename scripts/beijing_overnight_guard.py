#!/usr/bin/env python3
"""Light Beijing overnight guard: keep one queue scheduler + seats alive.

Does NOT fill/autogen the queue (scheduler owns that single writer).
Does NOT enforce a fat queue floor. Stop: touch results/scheduler/beijing/OVERNIGHT_GUARD_STOP
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JST = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "beijing"
SCHED = ROOT / "results" / "scheduler" / "beijing"
LOG_DIR = SCHED / "logs"
LOG = LOG_DIR / "overnight_guard.log"
HB = SCHED / "overnight_guard.heartbeat"
PID = SCHED / "overnight_guard.pid"
SCHED_PID = SCHED / "queue_scheduler.pid"
SCHED_HB = SCHED / "queue_scheduler.heartbeat"
STOP = SCHED / "OVERNIGHT_GUARD_STOP"
DEADLINE = datetime(2026, 12, 13, 8, 0, 0, tzinfo=JST)
SCHED_STALE_SEC = 90
LOOP_SEC = 8
PY = sys.executable


def now() -> datetime:
    return datetime.now(JST)


def log(msg: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{now().isoformat(timespec='seconds')}] {msg}\n"
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line)
    print(line, end="", flush=True)


def sh(cmd: str) -> str:
    return subprocess.getoutput(cmd)


def write_hb() -> None:
    HB.write_text(now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    PID.write_text(str(os.getpid()) + "\n", encoding="utf-8")


def pgrep_pat(pat: str) -> list[tuple[int, str]]:
    out = sh(f"pgrep -af {pat!r} || true")
    rows = []
    for ln in out.splitlines():
        ln = ln.strip()
        if not ln or "pgrep -af" in ln:
            continue
        parts = ln.split(None, 1)
        if parts and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1] if len(parts) > 1 else ""))
    return rows


def scheduler_masters() -> list[tuple[int, str]]:
    return [
        (p, c)
        for p, c in pgrep_pat("beijing_queue_scheduler.py")
        if "--run-one" not in c and "beijing_queue_scheduler.py" in c
    ]


def scheduler_alive() -> bool:
    masters = scheduler_masters()
    if not masters:
        return False
    if SCHED_PID.is_file():
        pid = SCHED_PID.read_text().strip()
        if pid.isdigit() and any(int(pid) == p for p, _ in masters):
            if SCHED_HB.is_file():
                age = time.time() - SCHED_HB.stat().st_mtime
                if age > SCHED_STALE_SEC:
                    log(f"scheduler heartbeat stale age={age:.0f}s; treating as dead")
                    return False
            return True
    if SCHED_HB.is_file():
        age = time.time() - SCHED_HB.stat().st_mtime
        if age > SCHED_STALE_SEC:
            return False
    return True


def dedupe_masters() -> None:
    masters = scheduler_masters()
    if len(masters) <= 1:
        return
    keep = max(masters, key=lambda x: x[0])[0]
    for p, _ in masters:
        if p == keep:
            continue
        try:
            os.kill(p, signal.SIGKILL)
            log(f"dedupe killed extra master pid={p}")
        except OSError:
            pass
    SCHED_PID.write_text(str(keep) + "\n", encoding="utf-8")


def dedupe_guards() -> None:
    me = os.getpid()
    for p, _ in pgrep_pat("beijing_overnight_guard.py"):
        if p == me:
            continue
        try:
            os.kill(p, signal.SIGKILL)
            log(f"dedupe killed extra guard pid={p}")
        except OSError:
            pass


def kill_legacy_run_ones() -> None:
    for p, c in pgrep_pat("beijing_queue_scheduler.py"):
        if "--run-one" not in c:
            continue
        try:
            os.kill(p, signal.SIGKILL)
            log(f"killed legacy --run-one pid={p}")
        except OSError:
            pass


def start_scheduler() -> None:
    qstop = SCHED / "QUEUE_STOP"
    if qstop.is_file():
        qstop.unlink()
        log("removed QUEUE_STOP")
    for p, _ in scheduler_masters():
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass
    time.sleep(1)
    for p, _ in scheduler_masters():
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    out = LOG_DIR / "queue_scheduler.nohup.out"
    cmd = (
        f"cd {ROOT} && nohup {PY} -u "
        f"scripts/beijing_queue_scheduler.py >> {out} 2>&1 & echo $!"
    )
    pid = subprocess.check_output(["bash", "-lc", cmd], text=True).strip().splitlines()[-1]
    SCHED_PID.write_text(pid + "\n", encoding="utf-8")
    log(f"started scheduler pid={pid}")
    time.sleep(2)


def ensure_seats_only() -> None:
    """Ask scheduler to top up seat workers; do not touch queue/autogen."""
    try:
        from scripts import beijing_queue_scheduler as bjq

        started = bjq.ensure_seat_workers()
        if started:
            log(f"ensured seat workers started={started}")
        counts = bjq.gpu_job_counts()
        qn = len((bjq.load_state().get("queue") or []))
        log(
            f"seats={counts} queue_n={qn} masters={len(scheduler_masters())} "
            f"seats_w={len(pgrep_pat('beijing_seat_worker.py'))}"
        )
    except Exception as exc:  # noqa: BLE001
        log(f"ensure_seats_only err {exc!r}")


def write_morning_summary() -> None:
    try:
        from scripts.beijing_climb_autogen import STHGCN, pct_vs_sthgcn, pick_lead

        lead = pick_lead("train")
        a1 = float(lead.get("a1") or 0)
        a5 = float(lead.get("a5") or 0)
        n5 = float(lead.get("n5") or 0)
        pct = pct_vs_sthgcn(a1, a5, n5) if a1 == a1 else (None, None, None)
        text = (
            f"# Beijing overnight summary ({now().isoformat(timespec='seconds')})\n\n"
            f"- Lead: `{lead.get('setting')}` Acc@1={a1:.4f} "
            f"({pct[0]:+.2f}% vs STHGCN {STHGCN[0]})\n"
            f"- Acc@5={a5:.4f} ({pct[1]:+.2f}%), NDCG@5={n5:.4f} ({pct[2]:+.2f}%)\n"
            f"- Deadline: {DEADLINE.isoformat()}\n"
        )
        SCHED.mkdir(parents=True, exist_ok=True)
        (SCHED / "_overnight_morning_summary.md").write_text(text, encoding="utf-8")
        log(f"wrote morning summary lead={lead.get('setting')} a1={a1:.4f}")
    except Exception as exc:  # noqa: BLE001
        log(f"summary err {exc!r}")


def main() -> int:
    SCHED.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    write_hb()
    log(f"guard start pid={os.getpid()} deadline={DEADLINE.isoformat()} (no autogen/fat fill)")
    while True:
        write_hb()
        if STOP.is_file():
            log("OVERNIGHT_GUARD_STOP present; exit")
            return 0
        if now() >= DEADLINE:
            log("deadline reached; writing summary and exit")
            write_morning_summary()
            return 0
        try:
            dedupe_guards()
            dedupe_masters()
            kill_legacy_run_ones()
            if not scheduler_alive():
                start_scheduler()
            ensure_seats_only()
        except Exception as exc:  # noqa: BLE001
            log(f"loop err {exc!r}")
        time.sleep(LOOP_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
