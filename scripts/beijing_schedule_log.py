#!/usr/bin/env python3
"""Durable Beijing schedule timeline CSV (lab-local; not pushed to git).

Path: results/scheduler/beijing/schedule_log.csv
Columns (fixed order, first four required by name):
  setting, schedule, start, end, gpu, status, seed, schedule_pid, setting_pid

- schedule: Asia/Tokyo ISO when the setting entered the queue
- start: Asia/Tokyo ISO when it began occupying a GPU run
- end: Asia/Tokyo ISO when the run finished (ok or fail)
- schedule_pid: PID of the scheduler/autogen process that enqueued the setting
- setting_pid: PID of the process actually running that setting (train / run_all)
Empty cells mean not yet started / not yet finished / unknown (legacy rows).

Concurrency: flock on schedule_log.csv.lock + write tmp under a sibling tmp/ directory, then rename.
Survives setting-dir cleanup (lives next to climb_history.csv).
"""

from __future__ import annotations

import csv
import fcntl
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

TOKYO = ZoneInfo("Asia/Tokyo")

SCHEDULE_COLUMNS = (
    "setting",
    "schedule",
    "start",
    "end",
    "gpu",
    "status",
    "seed",
    "schedule_pid",
    "setting_pid",
)

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"
STATUS_ABORTED = "aborted"


def tokyo_now() -> str:
    return datetime.now(TOKYO).isoformat(timespec="seconds")


def pid_alive(pid: int | str | None) -> bool:
    """True when /proc/<pid> exists (best-effort; PID reuse possible)."""
    if pid is None or pid == "":
        return False
    try:
        n = int(str(pid).strip())
    except (TypeError, ValueError):
        return False
    if n <= 0:
        return False
    return Path(f"/proc/{n}").exists()


def default_path(results_dir: Path | str | None = None) -> Path:
    if results_dir is None:
        root = Path(__file__).resolve().parents[1]
        results_dir = root / "results" / "scheduler" / "beijing"
    return Path(results_dir) / "schedule_log.csv"


def infer_seed(setting: str, config_dir: Path | None = None) -> str:
    """Best-effort seed from setting name or configs/beijing/<setting>.yaml."""
    m = re.search(r"(?:^|-)seed-?(\d+)$", setting)
    if m:
        return m.group(1)
    m = re.search(r"-s(\d+)$", setting)
    if m and (setting.startswith("bjt-ms-") or "-s" in setting[-6:]):
        return m.group(1)
    if config_dir is not None:
        path = Path(config_dir) / f"{setting}.yaml"
        if path.is_file():
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    raw = line.strip()
                    if raw.startswith("seed:"):
                        return raw.split(":", 1)[1].strip()
            except OSError:
                pass
    return ""


def _empty_row(setting: str) -> dict[str, str]:
    return {col: "" for col in SCHEDULE_COLUMNS} | {"setting": setting}


def _normalize_row(raw: dict) -> dict[str, str]:
    out = _empty_row(str(raw.get("setting") or "").strip())
    for col in SCHEDULE_COLUMNS:
        if col == "setting":
            continue
        val = raw.get(col)
        out[col] = "" if val is None else str(val)
    return out


def _read_rows_unlocked(path: Path) -> dict[str, dict[str, str]]:
    """setting -> row, preserving first-seen order via dict insertion."""
    rows: dict[str, dict[str, str]] = {}
    if not path.is_file() or path.stat().st_size == 0:
        return rows
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            setting = (raw.get("setting") or "").strip()
            if not setting:
                continue
            rows[setting] = _normalize_row(raw)
    return rows


def _atomic_write_rows(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = path.parent / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=str(tmp_dir),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SCHEDULE_COLUMNS), extrasaction="ignore")
            writer.writeheader()
            for setting, row in rows.items():
                payload = _normalize_row(row)
                payload["setting"] = setting
                writer.writerow(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _with_locked_rows(path: Path, mutator):
    """Run mutator(rows_dict) under exclusive lock; persist if mutator returns True/None with changes.

    mutator may return:
      - None / True: write rows
      - False: skip write
      - other: treated as True and returned to caller after write
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            rows = _read_rows_unlocked(path)
            result = mutator(rows)
            if result is False:
                return result
            _atomic_write_rows(path, rows)
            return result
        finally:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)


def mark_queued(
    settings: Iterable[str],
    *,
    path: Path | None = None,
    when: str | None = None,
    config_dir: Path | None = None,
    schedule_pid: int | str | None = None,
) -> int:
    """Insert/refresh queued rows. Returns number of settings newly scheduled or re-queued."""
    path = path or default_path()
    when = when or tokyo_now()
    if schedule_pid is None:
        schedule_pid = os.getpid()
    spid = str(schedule_pid)
    names = [s for s in settings if isinstance(s, str) and s.strip()]
    if not names:
        return 0
    changed = 0

    def mutate(rows: dict[str, dict[str, str]]):
        nonlocal changed
        for setting in names:
            row = rows.get(setting)
            if row is None:
                row = _empty_row(setting)
                row["schedule"] = when
                row["status"] = STATUS_QUEUED
                row["seed"] = infer_seed(setting, config_dir)
                row["schedule_pid"] = spid
                rows[setting] = row
                changed += 1
                continue
            status = (row.get("status") or "").strip()
            if status == STATUS_DONE:
                continue
            if status == STATUS_RUNNING and row.get("start"):
                # Already running — do not rewind.
                continue
            if status in {STATUS_FAILED, STATUS_ABORTED} or not row.get("schedule"):
                row["schedule"] = when
                row["start"] = ""
                row["end"] = ""
                row["gpu"] = ""
                row["setting_pid"] = ""
                row["status"] = STATUS_QUEUED
                row["schedule_pid"] = spid
                if not row.get("seed"):
                    row["seed"] = infer_seed(setting, config_dir)
                changed += 1
            elif status in {"", STATUS_QUEUED}:
                if not row.get("schedule"):
                    row["schedule"] = when
                    changed += 1
                row["status"] = STATUS_QUEUED
                if not row.get("schedule_pid"):
                    row["schedule_pid"] = spid
                if not row.get("seed"):
                    row["seed"] = infer_seed(setting, config_dir)
        return True

    _with_locked_rows(path, mutate)
    return changed


def mark_started(
    setting: str,
    *,
    gpu: int | str | None = None,
    path: Path | None = None,
    when: str | None = None,
    config_dir: Path | None = None,
    setting_pid: int | str | None = None,
    schedule_pid: int | str | None = None,
) -> None:
    path = path or default_path()
    when = when or tokyo_now()

    def mutate(rows: dict[str, dict[str, str]]):
        row = rows.get(setting)
        if row is None:
            row = _empty_row(setting)
            row["schedule"] = when
            row["seed"] = infer_seed(setting, config_dir)
            if schedule_pid is not None and str(schedule_pid) != "":
                row["schedule_pid"] = str(schedule_pid)
            else:
                row["schedule_pid"] = str(os.getpid())
            rows[setting] = row
        if not row.get("schedule"):
            row["schedule"] = when
        if not row.get("schedule_pid") and schedule_pid is not None and str(schedule_pid) != "":
            row["schedule_pid"] = str(schedule_pid)
        if not row.get("start"):
            row["start"] = when
        if gpu is not None and str(gpu) != "":
            row["gpu"] = str(gpu)
        if setting_pid is not None and str(setting_pid) != "":
            row["setting_pid"] = str(setting_pid)
        if not row.get("seed"):
            row["seed"] = infer_seed(setting, config_dir)
        # Do not overwrite a finished end.
        if not row.get("end"):
            row["status"] = STATUS_RUNNING
        return True

    _with_locked_rows(path, mutate)


def mark_ended(
    setting: str,
    *,
    status: str = STATUS_DONE,
    path: Path | None = None,
    when: str | None = None,
    gpu: int | str | None = None,
    setting_pid: int | str | None = None,
) -> None:
    path = path or default_path()
    when = when or tokyo_now()
    if status not in {STATUS_DONE, STATUS_FAILED, STATUS_ABORTED}:
        status = STATUS_FAILED

    def mutate(rows: dict[str, dict[str, str]]):
        row = rows.get(setting)
        if row is None:
            row = _empty_row(setting)
            row["schedule"] = when
            rows[setting] = row
        if not row.get("start"):
            # Ended without recorded start — leave start empty.
            pass
        if not row.get("end"):
            row["end"] = when
        row["status"] = status
        if gpu is not None and str(gpu) != "" and not row.get("gpu"):
            row["gpu"] = str(gpu)
        if setting_pid is not None and str(setting_pid) != "" and not row.get("setting_pid"):
            row["setting_pid"] = str(setting_pid)
        return True

    _with_locked_rows(path, mutate)


def abort_matching(
    predicate,
    *,
    path: Path | None = None,
    when: str | None = None,
) -> list[str]:
    """Mark rows matching predicate as aborted (fill end). Returns setting names."""
    path = path or default_path()
    when = when or tokyo_now()
    aborted: list[str] = []

    def mutate(rows: dict[str, dict[str, str]]):
        for setting, row in list(rows.items()):
            try:
                if not predicate(setting, row):
                    continue
            except Exception:
                continue
            if (row.get("status") or "") in {STATUS_DONE, STATUS_ABORTED}:
                # still force aborted for seed scans even if previously done? user asked abort seed entries
                pass
            row["status"] = STATUS_ABORTED
            if not row.get("end"):
                row["end"] = when
            aborted.append(setting)
        return True

    _with_locked_rows(path, mutate)
    return aborted


def reconcile_orphans(
    live_settings: Iterable[str],
    *,
    path: Path | None = None,
    when: str | None = None,
) -> list[str]:
    """Mark schedule_log rows still 'running' but dead/missing as aborted.

    Orphan if setting not in live_settings, or setting_pid is set but no longer alive.
    """
    path = path or default_path()
    when = when or tokyo_now()
    live = {s for s in live_settings if s}
    aborted: list[str] = []

    def mutate(rows: dict[str, dict[str, str]]):
        for setting, row in rows.items():
            if (row.get("status") or "") != STATUS_RUNNING:
                continue
            sp = (row.get("setting_pid") or "").strip()
            orphan = setting not in live or (bool(sp) and not pid_alive(sp))
            if not orphan:
                continue
            row["status"] = STATUS_ABORTED
            if not row.get("end"):
                row["end"] = when
            aborted.append(setting)
        return True

    _with_locked_rows(path, mutate)
    return aborted


def backfill_from_climb_history(
    climb_history: Path,
    *,
    path: Path | None = None,
    config_dir: Path | None = None,
) -> int:
    """Add missing settings from climb_history (end=timestamp; schedule/start blank if unknown)."""
    path = path or default_path()
    if not climb_history.is_file():
        return 0
    added = 0

    def mutate(rows: dict[str, dict[str, str]]):
        nonlocal added
        with climb_history.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                setting = (raw.get("setting") or "").strip()
                if not setting or setting in rows:
                    continue
                status_raw = (raw.get("status") or "").strip()
                if status_raw == "ok":
                    st = STATUS_DONE
                elif status_raw == "error":
                    st = STATUS_FAILED
                else:
                    continue
                row = _empty_row(setting)
                ts = (raw.get("timestamp") or "").strip()
                row["end"] = ts
                row["status"] = st
                row["seed"] = infer_seed(setting, config_dir)
                # Prefer history gpu if present.
                if raw.get("gpu") not in (None, ""):
                    row["gpu"] = str(raw.get("gpu"))
                rows[setting] = row
                added += 1
        return True

    _with_locked_rows(path, mutate)
    return added


def sync_queue_and_running(
    queue: Iterable[str],
    running: dict[str, int] | Iterable[str],
    *,
    path: Path | None = None,
    config_dir: Path | None = None,
) -> dict[str, int]:
    """Backfill current queue + running into the log."""
    path = path or default_path()
    q_list = [s for s in queue if isinstance(s, str) and s]
    if isinstance(running, dict):
        run_map = {str(k): int(v) for k, v in running.items()}
    else:
        run_map = {str(s): -1 for s in running}
    n_q = mark_queued(q_list, path=path, config_dir=config_dir)
    n_r = 0
    for setting, gpu in run_map.items():
        mark_queued([setting], path=path, config_dir=config_dir)
        mark_started(setting, gpu=None if gpu < 0 else gpu, path=path, config_dir=config_dir)
        n_r += 1
    return {"queued": n_q, "running": n_r}
