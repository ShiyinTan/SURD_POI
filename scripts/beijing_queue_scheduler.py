#!/usr/bin/env python3
"""Minimal Beijing queue scheduler: 4 GPUs × 3 seats, atomic claim, archive.

Responsibilities:
  - Maintain a small design-focused queue (free seats + buffer; no fat floor)
  - Keep 12 seat workers alive; they claim → run_all → archive
  - Write schedule_log + climb_history, then delete finished setting dirs
  - Single flock on queue_scheduler_state.json for all queue mutations

Stop with: touch results/scheduler/beijing/QUEUE_STOP
"""

from __future__ import annotations

import csv
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import (  # noqa: E402
    MAX_SURD_JOBS_PER_GPU,
    append_city_launch_log,
    append_climb_history,
    is_xattn_pure_climb_setting,
)
from scripts import beijing_schedule_log as schedule_log  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "beijing"
SCHED = ROOT / "results" / "scheduler" / "beijing"
SEATS = SCHED / "seats"
LOGS = ROOT / "logs"
STOP = SCHED / "QUEUE_STOP"
STATE = SCHED / "queue_scheduler_state.json"
STATE_LOCK = SCHED / "queue_scheduler_state.json.lock"
PID_FILE = SCHED / "queue_scheduler.pid"
HEARTBEAT = SCHED / "queue_scheduler.heartbeat"
CLIMB_HISTORY = RESULTS / "climb_history.csv"
SCHEDULE_LOG = SCHED / "schedule_log.csv"
CFG_DIR = ROOT / "configs" / "beijing"
CITY = "beijing"
GPUS = (0, 1, 2, 3)
SEAT_SLOTS = (0, 1, 2)
POLL_SEC = 1.0
QUEUE_BUFFER = 4
QUEUE_HARD_CAP = 24
PROGRESS_SEC = 900
PROGRESS_MD = SCHED / "climb_progress.md"

_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None
_CLIMB_DONE_CACHE: set[str] | None = None
_CLIMB_DONE_MTIME: float | None = None
_LAST_PROGRESS_TS: float = 0.0

# Fallbacks if autogen import fails.
_XATTN_CTRL = "bjt-xattn-pure-magbal-surdmoe-rankfuse-v2"
_XATTN_CONTRASTS = frozenset(
    {
        _XATTN_CTRL,
        "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1",
        "bjt-xattn-pure-magbal-surdmoe-v1",
        "bjt-xattn-pure-magbal-v1",
        "bjt-xattn-pure-nomagbal-v1",
    }
)


def tokyo_now() -> str:
    from datetime import datetime

    return datetime.now(TOKYO).isoformat(timespec="seconds")


def log(msg: str) -> None:
    line = f"[{tokyo_now()} setting=queue gpu=-] {msg}"
    print(line, flush=True)
    append_city_launch_log(CITY, "queue", -1, msg)


def setting_yaml(setting: str) -> Path:
    return ROOT / "configs" / CITY / f"{setting}.yaml"


def run_json(setting: str) -> Path:
    return RESULTS / setting / "run.json"


def _xattn_contrasts() -> tuple[str, frozenset[str]]:
    try:
        from scripts.beijing_climb_autogen import (
            XATTN_PURE_CONTRASTS,
            XATTN_PURE_CONTROL,
        )

        return XATTN_PURE_CONTROL, frozenset(XATTN_PURE_CONTRASTS)
    except Exception:
        return _XATTN_CTRL, _XATTN_CONTRASTS


def keep_control(setting: str, ok_hist: set[str] | None = None) -> bool:
    """Allow retry of xattn base/ablations after error, but not after ok metrics."""
    ctrl, contrasts = _xattn_contrasts()
    if setting not in contrasts and setting != ctrl:
        return False
    ok = ok_hist if ok_hist is not None else _climb_history_ok_settings()
    return setting not in ok and setting_yaml(setting).is_file()


def force_requeue_settings() -> set[str]:
    """Optional results/scheduler/beijing/FORCE_REQUEUE: one setting per line (retry past error history)."""
    path = SCHED / "FORCE_REQUEUE"
    if not path.is_file():
        return set()
    out: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(s)
    except OSError:
        return set()
    return out


def _climb_history_ok_settings(force: bool = False) -> set[str]:
    global _CLIMB_OK_CACHE, _CLIMB_OK_MTIME
    path = CLIMB_HISTORY
    if not path.is_file():
        _CLIMB_OK_CACHE = set()
        _CLIMB_OK_MTIME = None
        return _CLIMB_OK_CACHE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return _CLIMB_OK_CACHE or set()
    if (
        not force
        and _CLIMB_OK_CACHE is not None
        and _CLIMB_OK_MTIME is not None
        and mtime == _CLIMB_OK_MTIME
    ):
        return _CLIMB_OK_CACHE
    ok: set[str] = set()
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "ok":
                    continue
                protocol = row.get("protocol") or ""
                if protocol and protocol != "sthgcn":
                    continue
                setting = row.get("setting")
                if setting:
                    ok.add(setting)
    except (OSError, csv.Error, ValueError):
        return _CLIMB_OK_CACHE or set()
    _CLIMB_OK_CACHE = ok
    _CLIMB_OK_MTIME = mtime
    return ok


def _climb_history_done_settings(force: bool = False) -> set[str]:
    global _CLIMB_DONE_CACHE, _CLIMB_DONE_MTIME
    path = CLIMB_HISTORY
    if not path.is_file():
        _CLIMB_DONE_CACHE = set()
        _CLIMB_DONE_MTIME = None
        return _CLIMB_DONE_CACHE
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return _CLIMB_DONE_CACHE or set()
    if (
        not force
        and _CLIMB_DONE_CACHE is not None
        and _CLIMB_DONE_MTIME is not None
        and mtime == _CLIMB_DONE_MTIME
    ):
        return _CLIMB_DONE_CACHE
    done: set[str] = set()
    try:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                status = (row.get("status") or "").strip()
                setting = (row.get("setting") or "").strip()
                if setting and status in {"ok", "error"}:
                    done.add(setting)
    except (OSError, csv.Error, ValueError):
        return _CLIMB_DONE_CACHE or set()
    _CLIMB_DONE_CACHE = done
    _CLIMB_DONE_MTIME = mtime
    return done


def _invalidate_climb_caches() -> None:
    global _CLIMB_OK_CACHE, _CLIMB_OK_MTIME, _CLIMB_DONE_CACHE, _CLIMB_DONE_MTIME
    _CLIMB_OK_CACHE = None
    _CLIMB_OK_MTIME = None
    _CLIMB_DONE_CACHE = None
    _CLIMB_DONE_MTIME = None


def setting_terminal(setting: str) -> bool:
    """True when this setting should not be relaunched (ok/error history or finished run.json)."""
    if setting in _climb_history_done_settings():
        return True
    path = run_json(setting)
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return report.get("status") in {"ok", "error"}


def is_seed_scan_setting(setting: str) -> bool:
    if not setting:
        return False
    if setting.startswith(("bjt-ms-", "bjc-ms-")) or "topseed" in setting:
        return True
    if "-wave" in setting and "-seed-" in setting:
        return True
    m = re.search(r"-seed-?(\d+)$", setting) or re.search(r"-seed(\d+)$", setting)
    if m and int(m.group(1)) != 0:
        return True
    return False


def pack_batch(settings: list[str], running: dict) -> list[str]:
    """One setting per GPU seat — seed packing retired."""
    del running  # API compat
    if not settings:
        return []
    return [settings[0]]


def protocol_ok(setting: str) -> bool:
    """True when the setting should not be relaunched (history or finished run)."""
    if setting in _climb_history_done_settings():
        return True
    path = run_json(setting)
    if path.is_file():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            report = {}
        if report.get("status") == "ok" and report.get("protocol") == "sthgcn":
            return True
        if setting_terminal(setting):
            return True
    return setting in _climb_history_ok_settings()


def should_skip_setting(setting: str, live: set[str] | None = None, ok_hist: set[str] | None = None) -> bool:
    """Unified claim/queue filter: skip finished/seed/live; keep_control may override error."""
    if not isinstance(setting, str) or not setting:
        return True
    if is_seed_scan_setting(setting) or not setting_yaml(setting).is_file():
        return True
    live = live if live is not None else set(running_settings())
    if setting in live:
        return True
    ok_hist = ok_hist if ok_hist is not None else _climb_history_ok_settings()
    if setting in ok_hist:
        return True
    # Explicit force list: allow retry after error history (until ok metrics land).
    if setting in force_requeue_settings():
        return False
    if keep_control(setting, ok_hist=ok_hist):
        return False
    return protocol_ok(setting)


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def running_settings() -> dict[str, int]:
    out: dict[str, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(int(entry.name))
        if "scripts/run_all.py" not in cmd:
            continue
        if CITY not in cmd and f"results/{CITY}" not in cmd:
            continue
        setting = None
        gpu = None
        m = re.search(r"--setting\s+(\S+)", cmd)
        if m:
            setting = m.group(1)
        m = re.search(r"--gpus?\s+(\d+)", cmd)
        if m:
            gpu = int(m.group(1))
        m = re.search(r"--gpu\s+(\d+)", cmd)
        if m:
            gpu = int(m.group(1))
        if setting:
            out[setting] = gpu if gpu is not None else out.get(setting, -1)
    return out


def gpu_job_counts() -> dict[int, int]:
    """Count occupied seats via /tmp/surd_poi_gpu_slots (seat workers hold these)."""
    counts = {g: 0 for g in GPUS}
    seat_root = Path("/tmp/surd_poi_gpu_slots")
    for g in GPUS:
        d = seat_root / f"gpu{g}"
        if not d.is_dir():
            continue
        n = 0
        for p in d.iterdir():
            if not p.name.isdigit():
                continue
            if Path(f"/proc/{p.name}").exists():
                n += 1
            else:
                try:
                    p.unlink()
                except OSError:
                    pass
        counts[g] = min(n, MAX_SURD_JOBS_PER_GPU)
    return counts


def _free_seat_count() -> int:
    counts = gpu_job_counts()
    return sum(max(0, MAX_SURD_JOBS_PER_GPU - counts.get(g, 0)) for g in GPUS)


def _load_state_unlocked() -> dict:
    if STATE.is_file():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return {"queue": [], "launched": [], "done": []}


def _save_state_unlocked(state: dict) -> None:
    SCHED.mkdir(parents=True, exist_ok=True)
    tmp_dir = SCHED / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / "queue_scheduler_state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE)


@contextmanager
def state_lock():
    """Exclusive flock for all queue_scheduler_state.json reads/writes."""
    SCHED.mkdir(parents=True, exist_ok=True)
    with open(STATE_LOCK, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_state() -> dict:
    with state_lock():
        return _load_state_unlocked()


def save_state(state: dict) -> None:
    with state_lock():
        _save_state_unlocked(state)


def claim_next(gpu: int) -> str | None:
    """Atomically pop the next runnable setting (used by seat workers)."""
    with state_lock():
        state = _load_state_unlocked()
        q = [s for s in (state.get("queue") or []) if isinstance(s, str)]
        live = set(running_settings())
        ok_hist = _climb_history_ok_settings()
        chosen = None
        new_q: list[str] = []
        for s in q:
            if should_skip_setting(s, live=live, ok_hist=ok_hist):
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
                    "at": tokyo_now(),
                }
            )
        _save_state_unlocked(state)
        return chosen


def ensure_queue(state: dict, design_focused: bool = True) -> None:
    """Rebuild a small design-focused queue. Autogen is the single writer here."""
    del design_focused  # always design-focused; FAT_QUEUE_OK ignored
    xattn_only = (SCHED / "XATTN_CLIMB_ONLY").is_file()
    pending = [s for s in (state.get("queue") or []) if isinstance(s, str)]
    live = set(running_settings())
    ok_hist = _climb_history_ok_settings()

    remaining = [
        s
        for s in pending
        if not should_skip_setting(s, live=live, ok_hist=ok_hist)
    ]
    free = _free_seat_count()
    target = min(QUEUE_HARD_CAP, free + QUEUE_BUFFER)
    stop_autogen = (SCHED / "STOP_AUTOGEN").is_file() or os.environ.get("BEIJING_STOP_AUTOGEN") == "1"

    if not stop_autogen and len(remaining) < target:
        try:
            import importlib
            import scripts.beijing_climb_autogen as _autogen

            _autogen = importlib.reload(_autogen)
            need = min(QUEUE_HARD_CAP - len(remaining), max(0, target - len(remaining)))
            created = _autogen.generate_never_dry("train", max_new=need) if need > 0 else []
            for s in created:
                if s not in remaining and not should_skip_setting(s, live=live, ok_hist=ok_hist):
                    remaining.append(s)
            if created:
                log(f"autogen +{len(created)} need={need} free={free} target={target}")
            elif need > 0:
                try:
                    _autogen.write_design_gaps(
                        missing=need,
                        note="scheduler: no new designed settings; seats may idle",
                    )
                except Exception as exc:  # noqa: BLE001
                    log(f"write_design_gaps skipped: {exc!r}")
        except Exception as exc:  # noqa: BLE001
            log(f"autogen skipped: {exc!r}")

    # Prefer force-requeue + xattn contrasts at head.
    force_head = [
        s
        for s in force_requeue_settings()
        if not should_skip_setting(s, live=live, ok_hist=ok_hist)
    ]
    if xattn_only:
        ctrl, contrasts = _xattn_contrasts()
        head = [
            s
            for s in (ctrl, *contrasts)
            if not should_skip_setting(s, live=live, ok_hist=ok_hist)
        ]
        seen: set[str] = set()
        head_u: list[str] = []
        for s in force_head + head:
            if s in seen:
                continue
            seen.add(s)
            head_u.append(s)
        rest = [s for s in remaining if s not in seen and is_xattn_pure_climb_setting(s)]
        remaining = head_u + rest
    elif force_head:
        seen = set(force_head)
        remaining = force_head + [s for s in remaining if s not in seen]

    if len(remaining) > QUEUE_HARD_CAP:
        remaining = remaining[:QUEUE_HARD_CAP]
    state["queue"] = remaining
    try:
        n = schedule_log.mark_queued(
            state.get("queue") or [],
            path=SCHEDULE_LOG,
            config_dir=CFG_DIR,
            schedule_pid=os.getpid(),
        )
        if n:
            log(f"schedule_log queued +{n}")
    except Exception as exc:  # noqa: BLE001
        log(f"schedule_log queue write skipped: {exc!r}")


def ensure_climb_history_row(setting: str) -> bool:
    """Guarantee climb_history has this finished setting before deleting its dir."""
    if setting in _climb_history_done_settings():
        return True
    path = run_json(setting)
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if report.get("status") not in {"ok", "error"}:
        return False
    report.setdefault("setting", setting)
    report.setdefault("city", CITY)
    try:
        append_climb_history(RESULTS, report)
    except OSError as exc:
        log(f"climb_history append failed for {setting}: {exc!r}")
        return False
    _invalidate_climb_caches()
    return setting in _climb_history_done_settings(force=True)


def archive_and_delete_setting(setting: str) -> list[str]:
    """Record finished metrics into climb_history, then delete the setting dir."""
    import shutil

    if setting in running_settings():
        return []
    run_dir = RESULTS / setting
    if not run_dir.is_dir():
        return []
    rj = run_dir / "run.json"
    if not rj.is_file():
        return []
    try:
        report = json.loads(rj.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    # Only archive terminal statuses — never delete in-flight partial dirs.
    if report.get("status") not in {"ok", "error"}:
        return []
    if not ensure_climb_history_row(setting):
        log(f"skip delete {setting}: not archived to climb_history")
        return []
    if setting in running_settings():
        return []
    removed: list[str] = [f"{setting}/"]
    try:
        shutil.rmtree(run_dir)
    except OSError as exc:
        log(f"failed to rmtree {setting}: {exc!r}")
        return []
    for side in (RESULTS / f"{setting}.launcher.out", RESULTS / f"{setting}.launcher.pid"):
        if side.is_file():
            try:
                side.unlink()
                removed.append(side.name)
            except OSError as exc:
                log(f"failed to delete {side.name}: {exc!r}")
    return removed


def strip_run_artifacts(setting: str) -> list[str]:
    return archive_and_delete_setting(setting)


def cleanup_finished_run_artifacts(limit: int = 200) -> int:
    n = 0
    live = set(running_settings())
    if not RESULTS.is_dir():
        return 0
    dirs = [
        p
        for p in RESULTS.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "run.json").is_file()
    ]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs[:limit]:
        if d.name in live:
            continue
        if archive_and_delete_setting(d.name):
            n += 1
    return n


def write_climb_progress_md(queue: list[str] | None = None) -> Path:
    SCHED.mkdir(parents=True, exist_ok=True)
    ok = sorted(_climb_history_ok_settings())
    if queue is None:
        # Best-effort unlocked peek (callers holding state_lock should pass queue).
        queue = list((_load_state_unlocked().get("queue") or []))
    lines = [
        f"# Beijing climb progress ({tokyo_now()})",
        "",
        f"- ok settings: {len(ok)}",
        f"- queue: {len(queue)}",
        f"- schedule_log + design_intents.csv remain the durable hypotheses/timeline",
        "",
        "## Recent ok (tail)",
        "",
    ]
    for s in ok[-20:]:
        lines.append(f"- `{s}`")
    PROGRESS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return PROGRESS_MD


def maybe_write_climb_progress(force: bool = False, queue: list[str] | None = None) -> Path | None:
    global _LAST_PROGRESS_TS
    now = time.time()
    if not force and _LAST_PROGRESS_TS and (now - _LAST_PROGRESS_TS) < PROGRESS_SEC:
        return None
    path = write_climb_progress_md(queue=queue)
    _LAST_PROGRESS_TS = now
    return path


def _seat_worker_pid_path(gpu: int, slot: int) -> Path:
    return SEATS / f"seat_worker_gpu{gpu}_slot{slot}.pid"


def _seat_worker_alive(gpu: int, slot: int) -> bool:
    path = _seat_worker_pid_path(gpu, slot)
    if not path.is_file():
        return False
    pid = path.read_text(encoding="utf-8").strip()
    if not pid.isdigit():
        return False
    if not Path(f"/proc/{pid}").exists():
        return False
    cmd = _cmdline(int(pid))
    return "beijing_seat_worker.py" in cmd and f"--gpu {gpu}" in cmd


def ensure_seat_workers() -> list[tuple[int, int, int]]:
    SEATS.mkdir(parents=True, exist_ok=True)
    started: list[tuple[int, int, int]] = []
    for g in GPUS:
        for slot in SEAT_SLOTS:
            if _seat_worker_alive(g, slot):
                continue
            out = SEATS / f"seat_worker_gpu{g}_slot{slot}.out"
            cmd = [
                sys.executable,
                "-u",
                str(ROOT / "scripts" / "beijing_seat_worker.py"),
                "--gpu",
                str(g),
                "--slot",
                str(slot),
            ]
            with out.open("a", encoding="utf-8") as handle:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(ROOT),
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                )
            _seat_worker_pid_path(g, slot).write_text(str(proc.pid) + "\n", encoding="utf-8")
            started.append((g, slot, proc.pid))
            log(f"seat_worker start gpu={g} slot={slot} pid={proc.pid}")
    return started


def fill_once(state: dict) -> None:
    with state_lock():
        fresh = _load_state_unlocked()
        # Prefer locked copy so we don't clobber seat claims.
        state.clear()
        state.update(fresh)
        ensure_queue(state)
        archived_n = cleanup_finished_run_artifacts(limit=50)
        if archived_n:
            log(f"archived+deleted {archived_n} finished setting dirs")
        maybe_write_climb_progress(queue=list(state.get("queue") or []))
        _save_state_unlocked(state)
    started = ensure_seat_workers()
    if started:
        log(f"seat_workers started n={len(started)}")
    counts = gpu_job_counts()
    log(f"seats {counts} q_n={len(state.get('queue') or [])}")


def run_one(setting: str, gpu: int) -> int:
    """Debug helper: run a single setting then archive (not used by seats)."""
    from scripts.beijing_prepared_cache import ensure_prepared_link, publish_prepared

    ensure_prepared_link(setting)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_all.py"),
        "--cities",
        "beijing",
        "--setting",
        setting,
        "--gpus",
        str(gpu),
        "--keep-ckpt-on-breakthrough",
    ]
    schedule_log.mark_queued([setting], path=SCHEDULE_LOG, config_dir=CFG_DIR, schedule_pid=os.getpid())
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env={**os.environ, "PYTHONUNBUFFERED": "1"})
    schedule_log.mark_started(
        setting, gpu=gpu, path=SCHEDULE_LOG, config_dir=CFG_DIR, setting_pid=proc.pid, schedule_pid=os.getpid()
    )
    code = proc.wait()
    status = schedule_log.STATUS_DONE if code == 0 else schedule_log.STATUS_FAILED
    schedule_log.mark_ended(setting, status=status, path=SCHEDULE_LOG, gpu=gpu, setting_pid=proc.pid)
    try:
        publish_prepared(setting)
    except Exception:
        pass
    archive_and_delete_setting(setting)
    return code


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--run-one":
        if len(args) != 3:
            print("usage: beijing_queue_scheduler.py --run-one SETTING GPU", file=sys.stderr)
            return 2
        os.chdir(ROOT)
        return run_one(args[1], int(args[2]))

    os.chdir(ROOT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCHED.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
    log(f"scheduler start root={ROOT} max_per_gpu={MAX_SURD_JOBS_PER_GPU} pid={os.getpid()}")

    with state_lock():
        state = _load_state_unlocked()
        # Drop finished heads (keep_control may retain xattn contrasts).
        ok_hist = _climb_history_ok_settings()
        live = set(running_settings())
        kept = [
            s
            for s in (state.get("queue") or [])
            if isinstance(s, str) and not should_skip_setting(s, live=live, ok_hist=ok_hist)
        ]
        dropped = len(state.get("queue") or []) - len(kept)
        state["queue"] = kept
        if dropped:
            log(f"dropped {dropped} already-done queue heads")
        try:
            live_map = running_settings()
            aborted = schedule_log.reconcile_orphans(live_map, path=SCHEDULE_LOG)
            if aborted:
                log(f"schedule_log aborted orphans n={len(aborted)}")
            hist_n = schedule_log.backfill_from_climb_history(
                CLIMB_HISTORY, path=SCHEDULE_LOG, config_dir=CFG_DIR
            )
            if hist_n:
                log(f"schedule_log backfill from climb_history +{hist_n}")
            sync = schedule_log.sync_queue_and_running(
                state.get("queue") or [],
                live_map,
                path=SCHEDULE_LOG,
                config_dir=CFG_DIR,
            )
            log(f"schedule_log sync queued={sync['queued']} running={sync['running']}")
        except Exception as exc:  # noqa: BLE001
            log(f"schedule_log startup skipped: {exc!r}")
        ensure_queue(state)
        n0 = cleanup_finished_run_artifacts(limit=10_000)
        if n0:
            log(f"startup archived+deleted {n0} existing setting dirs")
        maybe_write_climb_progress(force=True, queue=list(state.get("queue") or []))
        _save_state_unlocked(state)

    while True:
        if STOP.is_file():
            log("QUEUE_STOP present; exiting")
            return 0
        try:
            HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
            fill_once(state)
        except Exception as exc:  # noqa: BLE001
            log(f"scheduler error: {exc!r}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
