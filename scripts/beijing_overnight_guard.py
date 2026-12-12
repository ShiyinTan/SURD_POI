#!/usr/bin/env python3
"""Beijing overnight anti-idle guard until 2026-12-12 08:00 JST.

- Keep exactly one queue_scheduler alive (restart on crash / stale heartbeat)
- Design-focused queue: only top-up when free seats need candidates (small buffer)
- Seat workers (USE_SEAT_WORKERS) own GPU fill; do NOT call fill_once/--run-one
- Independent of agent turns; safe under nohup / cron
"""
from __future__ import annotations

import json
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
LOG = RESULTS / "overnight_guard.log"
HB = RESULTS / "overnight_guard.heartbeat"
PID = RESULTS / "overnight_guard.pid"
SCHED_PID = RESULTS / "queue_scheduler.pid"
SCHED_HB = RESULTS / "queue_scheduler.heartbeat"
STOP = RESULTS / "OVERNIGHT_GUARD_STOP"
DEADLINE = datetime(2026, 12, 12, 8, 0, 0, tzinfo=JST)
# t447u: no fat floor. Target ≈ free seats + small buffer; never bulk-fill.
QUEUE_BUFFER = 4
QUEUE_HARD_CAP = 24
SCHED_STALE_SEC = 90
LOOP_SEC = 8
LEAD_FALLBACK = "bjt-1p0em5-lr-0p0028"
PY = "/home/shiyintan/miniconda3/envs/tsmoe/bin/python3"


def now() -> datetime:
    return datetime.now(JST)


def log(msg: str) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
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
    # Prefer pid file if it matches a live master
    if SCHED_PID.is_file():
        pid = SCHED_PID.read_text().strip()
        if pid.isdigit() and any(int(pid) == p for p, _ in masters):
            if SCHED_HB.is_file():
                age = time.time() - SCHED_HB.stat().st_mtime
                if age > SCHED_STALE_SEC:
                    log(f"scheduler heartbeat stale age={age:.0f}s; treating as dead")
                    return False
            return True
    # Fall back: any live master with fresh heartbeat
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
    guards = pgrep_pat("beijing_overnight_guard.py")
    me = os.getpid()
    extras = [p for p, _ in guards if p != me]
    for p in extras:
        try:
            os.kill(p, signal.SIGKILL)
            log(f"dedupe killed extra guard pid={p}")
        except OSError:
            pass


def kill_legacy_run_ones() -> None:
    """Seat workers own fill; kill leftover --run-one jobs that steal seats."""
    for p, c in pgrep_pat("beijing_queue_scheduler.py"):
        if "--run-one" not in c:
            continue
        # Only kill seed scan leftovers aggressively; method --run-one also fights seats
        try:
            os.kill(p, signal.SIGKILL)
            log(f"killed legacy --run-one pid={p}")
        except OSError:
            pass


def start_scheduler() -> None:
    qstop = RESULTS / "QUEUE_STOP"
    if qstop.is_file():
        qstop.unlink()
        log("removed QUEUE_STOP")
    # Kill all masters before start to guarantee singleton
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
    out = RESULTS / "queue_scheduler.nohup.out"
    cmd = (
        f"cd {ROOT} && nohup {PY} -u "
        f"scripts/beijing_queue_scheduler.py >> {out} 2>&1 & echo $!"
    )
    pid = subprocess.check_output(["bash", "-lc", cmd], text=True).strip().splitlines()[-1]
    SCHED_PID.write_text(pid + "\n", encoding="utf-8")
    log(f"started scheduler pid={pid}")
    time.sleep(3)


def ensure_autogen_and_queue() -> None:
    """Design-focused top-up: only when free seats need candidates. No fat floor."""
    from importlib.util import module_from_spec, spec_from_file_location

    try:
        from scripts.beijing_climb_autogen import (
            DEFAULT_LEAD,
            generate_never_dry,
            pick_lead,
            write_design_gaps,
        )

        lead = pick_lead("train")
        lead_name = lead.get("setting") or LEAD_FALLBACK
        a1 = lead.get("a1")
        log(f"lead {lead_name} a1={a1}")
        DEFAULT_LEAD["train"] = lead_name
        gen = generate_never_dry
    except Exception as exc:
        log(f"pick_lead/never_dry err {exc!r}; fallback generate_batch")
        from scripts.beijing_climb_autogen import DEFAULT_LEAD, generate_batch

        lead_name = LEAD_FALLBACK
        DEFAULT_LEAD["train"] = lead_name
        gen = generate_batch
        write_design_gaps = None  # type: ignore[assignment]

    spec = spec_from_file_location("bjq", "scripts/beijing_queue_scheduler.py")
    bjq = module_from_spec(spec)
    spec.loader.exec_module(bjq)
    state = bjq.load_state()

    # Strip any seed-scan settings that leaked into the queue
    q0 = list(state.get("queue") or [])
    q_clean = [s for s in q0 if isinstance(s, str) and not bjq.is_seed_scan_setting(s)]
    if len(q_clean) != len(q0):
        log(f"stripped seed queue entries {len(q0) - len(q_clean)}")
        state["queue"] = q_clean
        bjq.save_state(state)

    counts = bjq.gpu_job_counts()
    free_seats = sum(
        max(0, bjq.MAX_SURD_JOBS_PER_GPU - counts.get(g, 0)) for g in getattr(bjq, "GPUS", (0, 1, 2, 3))
    )
    target = min(QUEUE_HARD_CAP, free_seats + QUEUE_BUFFER)
    qn = len(state.get("queue") or [])

    # Cap an already-fat queue (legacy 240-era); prefer designed stable overlays.
    if qn > QUEUE_HARD_CAP:
        try:
            from scripts.beijing_climb_autogen import list_designed_pending

            designed = list_designed_pending(group="train", max_n=QUEUE_HARD_CAP)
        except Exception:
            designed = []
        try:
            from scripts.beijing_climb_autogen import (
                XATTN_PURE_CONTRASTS as _contrasts,
                XATTN_PURE_CONTROL as _ctrl,
            )
        except Exception:
            _ctrl = "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1"
            _contrasts = frozenset(
                {
                    _ctrl,
                    "bjt-xattn-pure-magbal-surdmoe-v1",
                    "bjt-xattn-pure-magbal-v1",
                    "bjt-xattn-pure-nomagbal-v1",
                }
            )
        q = list(state.get("queue") or [])
        seen_h: set[str] = set()
        head: list[str] = []
        for s in (_ctrl, *_contrasts):
            if s in seen_h:
                continue
            if s in q or (ROOT / "configs" / "beijing" / f"{s}.yaml").is_file():
                seen_h.add(s)
                head.append(s)
        merged: list[str] = []
        for s in head + designed + q:
            if s not in merged:
                merged.append(s)
            if len(merged) >= QUEUE_HARD_CAP:
                break
        state["queue"] = merged
        bjq.save_state(state)
        log(f"trimmed fat queue {qn} -> {len(state['queue'])} (hard_cap={QUEUE_HARD_CAP})")
        qn = len(state["queue"])

    if qn < target:
        need = min(QUEUE_HARD_CAP - qn, max(0, target - qn))
        created = gen(group="train", max_new=need) if need > 0 else []
        created = [s for s in created if not bjq.is_seed_scan_setting(s)]
        log(
            f"autogen created={len(created)} queue_before={qn} "
            f"free_seats={free_seats} target={target} need={need}"
        )
        if need > 0 and len(created) < need and write_design_gaps:
            try:
                write_design_gaps(
                    missing=need - len(created),
                    note="autogen could not invent more designed overlays; need new structure ideas",
                )
            except Exception as exc:
                log(f"write_design_gaps err {exc!r}")
        q = list(state.get("queue") or [])
        front = [s for s in created if s not in q]
        xattn_only = (RESULTS / "XATTN_CLIMB_ONLY").is_file()
        if xattn_only:
            try:
                from scripts.beijing_climb_autogen import (
                    XATTN_PURE_CONTRASTS as _contrasts,
                    XATTN_PURE_CONTROL as _ctrl,
                )
            except Exception:
                _ctrl = "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1"
                _contrasts = frozenset(
                    {
                        _ctrl,
                        "bjt-xattn-pure-magbal-surdmoe-v1",
                        "bjt-xattn-pure-magbal-v1",
                        "bjt-xattn-pure-nomagbal-v1",
                    }
                )
            rest = [s for s in (q + front) if s not in _contrasts]
            head = [
                s
                for s in (_ctrl, *_contrasts)
                if (ROOT / "configs" / "beijing" / f"{s}.yaml").is_file()
            ]
            seen_h: set[str] = set()
            head_u: list[str] = []
            for s in head:
                if s in seen_h:
                    continue
                seen_h.add(s)
                head_u.append(s)
            head = head_u
            seen: set[str] = set()
            deduped: list[str] = []
            for s in head + rest:
                if s in seen:
                    continue
                seen.add(s)
                deduped.append(s)
            state["queue"] = deduped[:QUEUE_HARD_CAP]
        else:
            state["queue"] = (front + q)[:QUEUE_HARD_CAP]
        bjq.save_state(state)
    elif free_seats > 0 and qn == 0 and write_design_gaps:
        try:
            write_design_gaps(
                missing=free_seats,
                note="queue empty while seats free — waiting for new designed settings",
            )
        except Exception as exc:
            log(f"write_design_gaps err {exc!r}")

    state = bjq.load_state()
    # Design-focused: do not disk-flood; only reconcile existing queue + seat workers.
    bjq.ensure_queue(state, design_focused=True)
    bjq.save_state(state)
    if getattr(bjq, "USE_SEAT_WORKERS", False):
        try:
            started = bjq.ensure_seat_workers()
            if started:
                log(f"ensured seat workers started={started}")
        except Exception as exc:
            log(f"ensure_seat_workers err {exc!r}")

    counts = bjq.gpu_job_counts()
    running = bjq.running_settings()
    seed_live = sum(1 for s in running if bjq.is_seed_scan_setting(s))
    short = [g for g, c in counts.items() if c < bjq.MAX_SURD_JOBS_PER_GPU]
    free_seats = sum(max(0, bjq.MAX_SURD_JOBS_PER_GPU - counts.get(g, 0)) for g in getattr(bjq, "GPUS", (0, 1, 2, 3)))
    log(
        f"seats={counts} running_n={len(running)} seed_live={seed_live} "
        f"queue_n={len(state.get('queue') or [])} free={free_seats} "
        f"target~{min(QUEUE_HARD_CAP, free_seats + QUEUE_BUFFER)} short={short} "
        f"masters={len(scheduler_masters())} seats_w={len(pgrep_pat('beijing_seat_worker.py'))}"
    )


def write_morning_summary() -> None:
    from scripts.beijing_climb_autogen import STHGCN, pct_vs_sthgcn, pick_lead

    lead = pick_lead("train")
    a1 = float(lead.get("a1") or 0)
    a5 = float(lead.get("a5") or 0)
    n5 = float(lead.get("n5") or 0)
    pct = pct_vs_sthgcn(a1, a5, n5) if a1 == a1 else (None, None, None)
    tried: list[str] = []
    climb = RESULTS / "climb_history.csv"
    if climb.is_file():
        import csv

        with climb.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("setting"):
                    tried.append(row["setting"])
    seen: set[str] = set()
    uniq: list[str] = []
    for s in tried:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    summary = {
        "at_jst": now().isoformat(timespec="seconds"),
        "deadline": DEADLINE.isoformat(),
        "lead": lead.get("setting"),
        "a1": a1,
        "a5": a5,
        "n5": n5,
        "pct_vs_sthgcn_a1_a5_n5": pct,
        "sthgcn": list(STHGCN),
        "n_tried_history": len(uniq),
        "tried_head": uniq[:80],
        "tried_tail": uniq[-80:],
    }
    (RESULTS / "_overnight_morning_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / "_overnight_morning_summary.md").write_text(
        f"# Beijing overnight summary ({summary['at_jst']})\n\n"
        f"- Lead: `{summary['lead']}` Acc@1={a1:.4f} "
        f"({pct[0]:+.2f}% vs STHGCN {STHGCN[0]})\n"
        f"- Acc@5={a5:.4f} ({pct[1]:+.2f}%), NDCG@5={n5:.4f} ({pct[2]:+.2f}%)\n"
        f"- Tried (history unique): {len(uniq)}\n"
        f"- Deadline: {DEADLINE.isoformat()}\n",
        encoding="utf-8",
    )
    log(f"wrote morning summary lead={summary['lead']} a1={a1:.4f}")


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_hb()
    log(
        f"guard start pid={os.getpid()} deadline={DEADLINE.isoformat()} "
        f"buffer={QUEUE_BUFFER} hard_cap={QUEUE_HARD_CAP} (no fat floor)"
    )
    while True:
        write_hb()
        if STOP.is_file():
            log("OVERNIGHT_GUARD_STOP present; exit")
            return 0
        if now() >= DEADLINE:
            log("deadline reached; writing summary and exit")
            try:
                write_morning_summary()
            except Exception as exc:
                log(f"summary err {exc!r}")
            return 0
        try:
            dedupe_guards()
            dedupe_masters()
            kill_legacy_run_ones()
            if not scheduler_alive():
                start_scheduler()
            ensure_autogen_and_queue()
        except Exception as exc:
            log(f"loop err {exc!r}")
        time.sleep(LOOP_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
