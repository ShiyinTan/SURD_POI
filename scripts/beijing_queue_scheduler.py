#!/usr/bin/env python3
"""Keep every GPU at MAX_SURD_JOBS_PER_GPU Beijing SURD jobs from a persistent queue.

Tokyo-informed overnight climb: lead = tokyo-transfer (Tokyo p14-l02d10-batch160 stack),
then short lever sweeps unlock after the lead is protocol=sthgcn ok.

Shares the global /tmp/surd_poi_gpu_slots cap with the Tokyo scheduler (≤3/GPU, 12 total).
Does not kill other-city jobs. Stop with: touch results/beijing/QUEUE_STOP
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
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
    is_xattn_series_setting,
)
from scripts import beijing_schedule_log as schedule_log  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "beijing"
LOGS = ROOT / "logs"
STOP = RESULTS / "QUEUE_STOP"
STATE = RESULTS / "queue_scheduler_state.json"
PID_FILE = RESULTS / "queue_scheduler.pid"
HEARTBEAT = RESULTS / "queue_scheduler.heartbeat"
CLIMB_HISTORY = RESULTS / "climb_history.csv"
CLIMB_HISTORY_XATTN = RESULTS / "climb_history_xattn.csv"
SCHEDULE_LOG = RESULTS / "schedule_log.csv"
CFG_DIR = ROOT / "configs" / "beijing"
PYTHON = sys.executable
CITY = "beijing"
GPUS = (0, 1, 2, 3)  # Beijing owns all GPUs
POLL_SEC = 0.2
# t447u: design-focused queue — small buffer over free seats, not a fat floor.
QUEUE_BUFFER = 4
QUEUE_HARD_CAP = 24
QUEUE_FLOOR = QUEUE_HARD_CAP  # back-compat alias; no longer means "keep ≥240"
PROGRESS_SEC = 900  # rewrite climb_progress.md every 15 min
PROGRESS_MD = RESULTS / "climb_progress.md"
SEAT_SLOTS = (0, 1, 2)  # 3 resident workers per GPU → 12 seats
USE_SEAT_WORKERS = True  # resident claim loop; avoids per-job spawn latency
_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None
_CLIMB_DONE_CACHE: set[str] | None = None
_CLIMB_DONE_MTIME: float | None = None
_LAST_PROGRESS_TS: float = 0.0

TRAIN_LEAD = "bjt-1p0em5-lr-0p0028"
CAUSAL_LEAD = "tt-l015-b96-ig-catcat-l01-causal-all-unified"
LEAD = "tokyo-transfer"

# Ordered after lead clears. Prioritized by Tokyo observed gains (batch / λ / distance / lr),
# then secondary session, then seeds. Skip Tokyo flats/hurts (catcat, embed, mh-norm, testctx,
# wd, dropout) — those yamls are intentionally not in this queue.
PRIORITY_CLIMB = [
    # Acc@1 full-GPU
    "tt-l015-b96-ig-catcat-l01-a1x-l0p03",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p06",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p09",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p11",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p13",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p18",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p2",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0015",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0018",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0022",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0028",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0032",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p0045",
    "tt-l015-b96-ig-catcat-l01-a1x-lr0p005",
    "tt-l015-b96-ig-catcat-l01-a1x-b48",
    "tt-l015-b96-ig-catcat-l01-a1x-b56",
    "tt-l015-b96-ig-catcat-l01-a1x-b72",
    "tt-l015-b96-ig-catcat-l01-a1x-b88",
    "tt-l015-b96-ig-catcat-l01-a1x-b104",
    "tt-l015-b96-ig-catcat-l01-a1x-b112",
    "tt-l015-b96-ig-catcat-l01-a1x-b144",
    "tt-l015-b96-ig-catcat-l01-a1x-drop0p02",
    "tt-l015-b96-ig-catcat-l01-a1x-drop0p03",
    "tt-l015-b96-ig-catcat-l01-a1x-drop0p08",
    "tt-l015-b96-ig-catcat-l01-a1x-drop0p12",
    "tt-l015-b96-ig-catcat-l01-a1x-drop0p2",
    "tt-l015-b96-ig-catcat-l01-a1x-wd5p0em6",
    "tt-l015-b96-ig-catcat-l01-a1x-wd3p0em5",
    "tt-l015-b96-ig-catcat-l01-a1x-wd5p0em5",
    "tt-l015-b96-ig-catcat-l01-a1x-wd2p0em4",
    "tt-l015-b96-ig-catcat-l01-a1x-ffn64",
    "tt-l015-b96-ig-catcat-l01-a1x-ffn96",
    "tt-l015-b96-ig-catcat-l01-a1x-ffn128",
    "tt-l015-b96-ig-catcat-l01-a1x-ffn192",
    "tt-l015-b96-ig-catcat-l01-a1x-layers1",
    "tt-l015-b96-ig-catcat-l01-a1x-layers3",
    "tt-l015-b96-ig-catcat-l01-a1x-udim16",
    "tt-l015-b96-ig-catcat-l01-a1x-udim24",
    "tt-l015-b96-ig-catcat-l01-a1x-udim48",
    "tt-l015-b96-ig-catcat-l01-a1x-hist20",
    "tt-l015-b96-ig-catcat-l01-a1x-hist30",
    "tt-l015-b96-ig-catcat-l01-a1x-hist40",
    "tt-l015-b96-ig-catcat-l01-a1x-hist60",
    "tt-l015-b96-ig-catcat-l01-a1x-pat15",
    "tt-l015-b96-ig-catcat-l01-a1x-pat20",
    "tt-l015-b96-ig-catcat-l01-a1x-pat40",
    "tt-l015-b96-ig-catcat-l01-a1x-pat50",
    "tt-l015-b96-ig-catcat-l01-a1x-ep60",
    "tt-l015-b96-ig-catcat-l01-a1x-ep80",
    "tt-l015-b96-ig-catcat-l01-a1x-ep120",
    "tt-l015-b96-ig-catcat-l01-a1x-ep150",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-session",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-session-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-trans",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-trans-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-cattrans",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-cattrans-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-ucattrans",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-ucattrans-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-usertrans",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-usertrans-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-hour",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-hour-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-timepop",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-timepop-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-catwalk",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-catwalk-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-how",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-how-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-knn",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-knn-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-collab",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-collab-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-recency",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-recency-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-mh",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-mh-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-embpoi",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-embpoi-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-embcat",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-embcat-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-ugraph",
    "tt-l015-b96-ig-catcat-l01-a1x-sig-ugraph-l012",
    "tt-l015-b96-ig-catcat-l01-a1x-sessgap3",
    "tt-l015-b96-ig-catcat-l01-a1x-sessgap4",
    "tt-l015-b96-ig-catcat-l01-a1x-sessgap8",
    "tt-l015-b96-ig-catcat-l01-a1x-sessgap12",
    "tt-l015-b96-ig-catcat-l01-a1x-d3p0",
    "tt-l015-b96-ig-catcat-l01-a1x-d6p0",
    "tt-l015-b96-ig-catcat-l01-a1x-d7p0",
    "tt-l015-b96-ig-catcat-l01-a1x-d12p0",
    "tt-l015-b96-ig-catcat-l01-a1x-d20p0",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p08-d0p05",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p12-d0p05",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p12-d0p1",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p15-d0p05",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p1-d0p08",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p08-lr0p0025",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p12-lr0p0025",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p08-lr0p002",
    "tt-l015-b96-ig-catcat-l01-a1x-l0p15-lr0p0025",
    "tt-l015-b96-ig-catcat-l01-a1x-seed1",
    "tt-l015-b96-ig-catcat-l01-a1x-seed2",
    "tt-l015-b96-ig-catcat-l01-a1x-seed3",
    "tt-l015-b96-ig-catcat-l01-a1x-seed4",
    "tt-l015-b96-ig-catcat-l01-a1x-seed5",
    "tt-l015-b96-ig-catcat-l01-a1x-seed6",
    "tt-l015-b96-ig-catcat-l01-a1x-seed7",
    "tt-l015-b96-ig-catcat-l01-a1x-seed8",
    "tt-l015-b96-ig-catcat-l01-a1x-seed9",
    "tt-l015-b96-ig-catcat-l01-a1x-seed10",
    "tt-l015-b96-ig-catcat-l01-a1x-seed11",
    "tt-l015-b96-ig-catcat-l01-a1x-seed12",
    "tt-l015-b96-ig-catcat-l01-a1x-trainval",
    "tt-l015-b96-ig-catcat-l01-a1x-small-session",
    "tt-l015-b96-ig-catcat-l01-a1x-small-trans",
    "bjt-l01-lr-0p0015",
    "bjt-l01-lr-0p0018",
    "bjt-l01-lr-0p0022",
    "bjt-l01-lr-0p0028",
    "bjt-l01-lr-0p0032",
    "bjt-l01-lr-0p0045",
    "bjt-l01-lr-0p005",
    "bjt-l01-lambdasurd-0p03",
    "bjt-l01-lambdasurd-0p06",
    "bjt-l01-lambdasurd-0p09",
    "bjt-l01-lambdasurd-0p11",
    "bjt-l01-lambdasurd-0p13",
    "bjt-l01-lambdasurd-0p18",
    "bjt-l01-lambdasurd-0p2",
    "bjt-l01-lambdasurd-0p22",
    "bjt-l01-batchsize-48",
    "bjt-l01-batchsize-56",
    "bjt-l01-batchsize-72",
    "bjt-l01-batchsize-88",
    "bjt-l01-batchsize-104",
    "bjt-l01-batchsize-112",
    "bjt-l01-batchsize-144",
    "bjt-l01-batchsize-160",
    "bjt-l01-distancekm-3p0",
    "bjt-l01-distancekm-4p0",
    "bjt-l01-distancekm-6p0",
    "bjt-l01-distancekm-7p0",
    "bjt-l01-distancekm-9p0",
    "bjt-l01-distancekm-12p0",
    "bjt-l01-distancekm-20p0",
    "bjt-l01-dropout-0p02",
    "bjt-l01-dropout-0p03",
    "bjt-l01-dropout-0p08",
    "bjt-l01-dropout-0p12",
    TRAIN_LEAD,
]

SWEEPS = [
    # Wave1 (Tokyo-informed)
    "tt-batch128",
    "tt-batch192",
    "tt-lambda-0.15",
    "tt-lambda-0.25",
    "tt-distance-5",
    "tt-distance-15",
    "tt-lr-0.0025",
    "tt-lr-0.0035",
    "tt-session",
    "tt-seed1",
    "tt-seed2",
    # Wave2 combos
    "tt-l015-batch128",
    "tt-l015-distance5",
    "tt-l015-batch128-d5",
    # Wave3 seeds on λ0.15
    "tt-l015-seed1",
    "tt-l015-seed2",
    # Wave4 — Beijing-specific, prioritized by expected gain
    # 4a lower lambda
    "tt-lambda-0.05",
    "tt-lambda-0.08",
    "tt-lambda-0.1",
    "tt-lambda-0.12",
    # 4b λ × batch128 / d5
    "tt-l005-b128",
    "tt-l005-d5",
    "tt-l005-b128-d5",
    "tt-l008-b128",
    "tt-l008-d5",
    "tt-l008-b128-d5",
    "tt-l01-b128",
    "tt-l01-d5",
    "tt-l01-b128-d5",
    "tt-l012-b128",
    "tt-l012-d5",
    "tt-l012-b128-d5",
    # 4c regularization (small-data hypothesis)
    "tt-l015-drop-0.1",
    "tt-l015-drop-0.2",
    "tt-l015-wd-1e-5",
    "tt-l015-drop01-wd",
    # 4d lr / patience
    "tt-l015-lr-0.002",
    "tt-l015-lr-0.005",
    "tt-l015-pat50",
    "tt-l015-ep150-pat50",
    # 4e model size
    "tt-l015-layers2",
    "tt-l015-layers3",
    "tt-l015-layers6",
    "tt-l015-ffn128",
    "tt-l015-ffn512",
    "tt-l015-user16",
    "tt-l015-user64",
    # 4f signal ablations
    "tt-l015-nomh",
    "tt-l015-nout",
    "tt-l015-norec",
    "tt-l015-nomh-nout",
    # Wave5 — overfit follow-up: small + low-signal combos / core-only / seeds
    "tt-l015-l2-nomh-nout",
    "tt-l015-l2-b128",
    "tt-l015-nomhnout-b128",
    "tt-l015-l2-drop01",
    "tt-l015-core",
    "tt-l015-core-l2",
    "tt-l015-l2-nomhnout-b128",
    "tt-l015-nomhnout-seed1",
    "tt-l015-nomhnout-seed2",
    "tt-l015-l2-seed1",
    "tt-l015-l2-seed2",
    # Wave6 — core-l2 overfit follow-ups (features OFF in setting yamls; sthgcn protocol)
    "tt-l015-core-l2-seed1",
    "tt-l015-core-l2-seed2",
    "tt-l015-core-l2-l008",
    "tt-l015-core-l2-l01",
    "tt-l015-core-l2-l012",
    "tt-l015-core-l2-wd",
    "tt-l015-core-l2-drop01",
    "tt-l015-core-l2-drop01-wd",
    "tt-l015-core-l1",
    "tt-l015-core-l2-ffn128",
    "tt-l015-core-l2-b96",
    "tt-l015-core-l1-ffn128-b96",
]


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
    import csv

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
    """Settings already recorded in climb_history (ok or error) — durable after dir delete."""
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
    import csv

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


def setting_terminal(setting: str) -> bool:
    """True when this setting should not be relaunched (ok or permanent error)."""
    if setting in _climb_history_done_settings():
        return True
    path = run_json(setting)
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    status = report.get("status")
    if status == "ok":
        return True
    if status != "error":
        return False
    err = str(report.get("error") or "")
    # Permanent config / missing-artifact failures: do not churn seats.
    permanent_markers = (
        "ValueError: sum(history_widths)",
        "output_dim",
        "FileNotFoundError",
        "AssertionError",
        "must be",
    )
    if any(m in err for m in permanent_markers):
        return True
    # Cap retries: if error recorded, treat as terminal to stop infinite relaunch churn.
    # (Transient OOM is rare here; prefer fill stability overnight.)
    return True


def is_seed_scan_setting(setting: str) -> bool:
    """True for multi-seed / seed-wave / nonzero-seed scan names (retired climb mode)."""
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
    """One setting per GPU seat — seed packing retired (explore methods, seed=0)."""
    if not settings:
        return []
    return [settings[0]]


def protocol_ok(setting: str) -> bool:
    # Durable after results/<setting>/ is deleted: climb_history ok/error rows.
    if setting in _climb_history_done_settings():
        return True
    path = run_json(setting)
    if path.is_file():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
        if report.get("status") == "ok" and report.get("protocol") == "sthgcn":
            return True
        # Stop infinite relaunch of finished failures (seat churn root cause).
        if setting_terminal(setting):
            return True
    return setting in _climb_history_ok_settings()


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _is_surd_cmd(cmd: str) -> bool:
    if "beijing_seat_worker.py" in cmd:
        return True
    return ("scripts/run_all.py" in cmd or "scripts/train.py" in cmd or "scripts/prepare.py" in cmd) and (
        "SURD_POI" in cmd or CITY in cmd or "tokyo" in cmd
    )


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
    """Count live SURD workers per GPU via shared seat files (cross-city)."""
    counts = {g: 0 for g in GPUS}
    seat_root = Path("/tmp/surd_poi_gpu_slots")
    for g in GPUS:
        d = seat_root / f"gpu{g}"
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if not f.is_file():
                continue
            try:
                pid = int(f.name)
            except ValueError:
                continue
            cmd = _cmdline(pid)
            if not cmd or not _is_surd_cmd(cmd):
                try:
                    f.unlink()
                except OSError:
                    pass
                continue
            counts[g] += 1
    worker_counts = {g: 0 for g in GPUS}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(int(entry.name))
        if "scripts/run_all.py" not in cmd or "--worker" not in cmd:
            continue
        m = re.search(r"--gpu\s+(\d+)", cmd)
        if not m:
            continue
        g = int(m.group(1))
        if g in worker_counts:
            worker_counts[g] += 1
    for g in GPUS:
        counts[g] = max(counts[g], worker_counts[g])
    return counts


def load_state() -> dict:
    if STATE.is_file():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"queue": [], "launched": [], "done": []}


def save_state(state: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _structural_family(name: str) -> str:
    s = (name or "").lower()
    if "seqsyn" in s or "seq-synergy" in s or "seqsnergy" in s:
        return "序列Synergy"
    if "seqread" in s or "readout-" in s or "timegap-pos" in s or "enc-readout" in s:
        return "序列读出"
    if "magbal" in s or "sigscale" in s or "dot-align" in s:
        return "量级平衡"
    if "synfuse" in s or "synergy-" in s:
        return "Synergy融合"
    if "softknn" in s or "softdist" in s or "softembed" in s or "softugraph" in s or "softhardneg" in s or "softmoe" in s or "soft-topk" in s:
        return "软TopK"
    if "logit-" in s or "logitexpr" in s or "candmlp" in s or "crossattn" in s:
        return "更强Logits"
    if "sigfuse" in s or "signal-fuse" in s:
        return "信号融合"
    if "-cl-" in s or "infonce" in s or "contrast" in s:
        return "对比学习"
    if "-aug-" in s:
        return "数据增强"
    if "hardneg" in s or "lsmooth" in s or "logit-temp" in s:
        return "标签平滑/采样"
    if "mtask" in s or "aux-cat" in s or "aux-loc" in s:
        return "多任务辅助头"
    if "-ema" in s or "-swa" in s or s.endswith("ema") or "ema-" in s:
        return "蒸馏/EMA/SWA"
    if any(x in s for x in ("graph-", "edgedrop", "ugraph", "multihop", "ppr")):
        return "图结构"
    if any(x in s for x in ("fuse-", "fusion-", "sig-", "film", "inject")):
        return "信息注入/融合"
    if any(x in s for x in ("arch-", "layers", "heads", "ffn", "edim", "hist")):
        return "编码器结构"
    if s.startswith("bjt-h-") or s.startswith("bjc-h-"):
        return "调参"
    return "其他"


def _balance_structural_families(settings: list[str]) -> list[str]:
    """Priority CL/aug/EMA first (t405u), then round-robin the remaining families."""
    from collections import defaultdict

    priority = [
        "序列Synergy",
        "序列读出",
        "量级平衡",
        "Synergy融合",
        "软TopK",
        "更强Logits",
        "信号融合",
        "对比学习",
        "数据增强",
        "蒸馏/EMA/SWA",
    ]
    order = priority + [
        "标签平滑/采样",
        "多任务辅助头",
        "图结构",
        "信息注入/融合",
        "编码器结构",
        "其他",
        "调参",
    ]
    buckets: dict[str, list[str]] = defaultdict(list)
    for s in settings:
        buckets[_structural_family(s)].append(s)
    if buckets.get("调参"):
        max_hyper = max(1, int(0.08 * max(len(settings), 1)))
        buckets["调参"] = buckets["调参"][:max_hyper]
    # Prefer priority families: keep >=55% of queue slots when enough unfinished exist.
    pri_avail = sum(len(buckets[k]) for k in priority)
    rest_keys = [k for k in order if k not in priority and k != "调参" and buckets.get(k)]
    rest_avail = sum(len(buckets[k]) for k in rest_keys)
    total_target = min(len(settings), pri_avail + rest_avail)
    if pri_avail > 0:
        pri_target = min(pri_avail, max(pri_avail, int(round(total_target * 0.55))))
        # If priority stock is smaller than 55%, still keep all of it at the front.
        pri_target = min(pri_avail, max(pri_target, min(pri_avail, total_target)))
    else:
        pri_target = 0
    # Hard-cap non-priority families to the leftover budget so they cannot re-dominate.
    if rest_keys:
        rest_budget = max(0, total_target - min(pri_target, pri_avail))
        per = max(1, rest_budget // max(len(rest_keys), 1))
        rem = rest_budget - per * len(rest_keys)
        for i, k in enumerate(rest_keys):
            cap = per + (1 if i < rem else 0)
            if len(buckets[k]) > cap:
                buckets[k] = buckets[k][:cap]
    out: list[str] = []
    seen: set[str] = set()
    # t434u / t430u / t424u: seq synergy first, then readout / magnitude / synergy / soft-topk / logits.
    for head_fam in ("序列Synergy", "序列读出", "量级平衡", "Synergy融合", "软TopK", "更强Logits"):
        if buckets.get(head_fam):
            for s in buckets[head_fam]:
                if s not in seen:
                    out.append(s)
                    seen.add(s)
            buckets[head_fam] = []
    # Drain remaining priority families (round-robin among the rest).
    while sum(1 for k in priority if buckets.get(k)) and sum(
        1 for s in out if _structural_family(s) in priority
    ) < pri_target:
        progressed = False
        for fam in priority:
            items = buckets.get(fam) or []
            if not items:
                continue
            if sum(1 for s in out if _structural_family(s) in priority) >= pri_target:
                break
            s = items.pop(0)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
            progressed = True
        if not progressed:
            break
    # Then round-robin everything remaining (priority leftovers + rest).
    while True:
        progressed = False
        for fam in order:
            items = buckets.get(fam) or []
            if not items:
                continue
            s = items.pop(0)
            if s in seen:
                continue
            seen.add(s)
            out.append(s)
            progressed = True
        if not progressed:
            break
    return out


def _free_seat_count() -> int:
    counts = gpu_job_counts()
    return sum(max(0, MAX_SURD_JOBS_PER_GPU - counts.get(g, 0)) for g in GPUS)


def ensure_queue(state: dict, design_focused: bool = True) -> None:
    """Rebuild queue. Default design_focused=True (t447u): no disk flood / fat floor."""
    pending = [s for s in (state.get("queue") or []) if isinstance(s, str)]
    front: list[str] = []
    climb: list[str] = []
    # t442u/t444u: when flag present, only enqueue seqsyn/xattn-series settings.
    xattn_only = (RESULTS / "XATTN_CLIMB_ONLY").is_file()
    # Design-focused is the default; legacy fat disk pickup only if explicitly disabled.
    design_focused = design_focused and not (RESULTS / "FAT_QUEUE_OK").is_file()

    # Priority Acc@5/NDCG stack on TRAIN_LEAD baseline (skip retired seed-scan names).
    if not xattn_only and not design_focused:
        for s in PRIORITY_CLIMB:
            if is_seed_scan_setting(s):
                continue
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if s not in front:
                front.append(s)

    # Disk pickup of unfinished yamls — skipped in design-focused mode (was the 240 flood).
    v2_only = (RESULTS / "STRUCTURAL_V2_ONLY").is_file()
    if not design_focused:
        for path in sorted((ROOT / "configs" / CITY).glob("bj[tc]-*.yaml")):
            s = path.stem
            if is_seed_scan_setting(s):
                continue
            if xattn_only and not is_xattn_pure_climb_setting(s):
                continue
            if v2_only and (s.startswith("bjt-m-") or s.startswith("bjc-m-")):
                if not (
                    re.search(r"-v[123](?:-w\d+)?$", s)
                    or "-v1-w" in s
                    or "-v2-w" in s
                    or "-v3-w" in s
                    or "sigfuse" in s
                    or "logit-" in s
                    or "softknn" in s
                    or "softdist" in s
                    or "softembed" in s
                    or "softugraph" in s
                    or "softhardneg" in s
                    or "softmoe" in s
                    or "magbal" in s
                    or "synfuse" in s
                    or "seqsyn" in s
                    or "xattn" in s
                    or "xov-" in s
                ):
                    continue
            if protocol_ok(s) or s in front or s in climb or s in pending:
                continue
            climb.append(s)

    # Autogen only when free seats need a small designed buffer (t447u).
    stop_autogen = (RESULTS / "STOP_AUTOGEN").is_file() or os.environ.get("BEIJING_STOP_AUTOGEN") == "1"
    remaining = [s for s in front + climb + pending if not protocol_ok(s) and setting_yaml(s).is_file()]
    free = _free_seat_count()
    target = min(QUEUE_HARD_CAP, free + QUEUE_BUFFER)
    if not stop_autogen and len(remaining) < target:
        try:
            import importlib

            import scripts.beijing_climb_autogen as _autogen

            _autogen = importlib.reload(_autogen)
            need = min(QUEUE_HARD_CAP - len(remaining), max(0, target - len(remaining)))
            created = []
            if need > 0:
                for group in ("train",):
                    created.extend(_autogen.generate_never_dry(group, max_new=need))
            for s in created:
                if s not in climb and s not in pending and setting_yaml(s).is_file() and not protocol_ok(s):
                    climb.append(s)
            if created:
                log(
                    f"beijing autogen created {len(created)} "
                    f"(need={need} free={free} target={target}): {', '.join(created[:8])}..."
                )
            elif need > 0:
                try:
                    _autogen.write_design_gaps(
                        missing=need,
                        note="scheduler: no new designed settings; seats may idle",
                    )
                except Exception as exc:  # noqa: BLE001
                    log(f"write_design_gaps skipped: {exc!r}")
        except Exception as exc:  # noqa: BLE001
            log(f"beijing autogen skipped: {exc!r}")

    if (not xattn_only) and setting_yaml(LEAD).is_file() and not protocol_ok(LEAD):
        if LEAD in pending:
            pending.remove(LEAD)
        if LEAD not in front:
            front.insert(0, LEAD)

    # Do not unlock legacy SWEEPS after reconnect — stay on catcat-l01 stack.
    pending = [s for s in pending if not protocol_ok(s) and setting_yaml(s).is_file()]
    def _is_a5_first_name(s: str) -> bool:
        return any(tag in s for tag in ("-a5bal-", "-n5bal-", "-a5sig-", "-sm-a5", "-sm-n5", "-a5-l", "-a5-b", "-a5-d", "-a5-lr", "-a5-session", "-a5-drop", "-a5-wd", "-n5-"))
    front = [s for s in front if not _is_a5_first_name(s)]
    climb = [s for s in climb if not _is_a5_first_name(s)]
    pending = [s for s in pending if not _is_a5_first_name(s)]
    # Multiseed board / seed packing retired — explore distinct methods at seed=0.
    merged = [
        s
        for s in (front + climb + pending)
        if not protocol_ok(s)
        and not is_seed_scan_setting(s)
        and (not xattn_only or is_xattn_pure_climb_setting(s))
    ]
    if xattn_only:
        # Prefer pure-xattn base+ablations, then one-per-recipe xov overlays.
        # Contrasts stay at head even if a prior aborted/error row made protocol_ok True —
        # the对照 must remain runnable for the pure-xattn climb wave.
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
        live = running_settings()
        ok_hist = _climb_history_ok_settings()
        head = []
        for s in (_ctrl, *_contrasts):
            if s in head:
                continue
            if setting_yaml(s).is_file() and s not in live and s not in ok_hist:
                head.append(s)
        rest = [s for s in merged if s not in head]
        # Dedupe timed duplicates of the same xov recipe.
        seen_keys: set[str] = set()
        deduped: list[str] = []
        for s in rest:
            key = re.sub(r"-w\d+$", "", s)
            key = re.sub(r"-r\d+.*$", "", key)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            deduped.append(s)
        deduped.sort(key=lambda s: (0 if re.search(r"-w\d+$|-r\d+", s) else -1, s))
        merged = head + deduped
    dropped_seeds = [
        s for s in (front + climb + pending) if is_seed_scan_setting(s) and not protocol_ok(s)
    ]
    if dropped_seeds:
        log(f"dropped seed-scan queue items n={len(dropped_seeds)}")
    # Structural v2 wave: round-robin families so fuse/arch/graph cannot starve
    # contrastive / aug / EMA / hard-neg / multitask overlays.
    if v2_only and merged and not design_focused:
        merged = _balance_structural_families(merged)
    if design_focused and len(merged) > QUEUE_HARD_CAP:
        log(f"design-focused cap queue {len(merged)} -> {QUEUE_HARD_CAP}")
        merged = merged[:QUEUE_HARD_CAP]
    state["queue"] = merged
    # Real-time schedule log: every setting that is (now) queued.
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


def launcher_out_path(setting: str) -> Path:
    return RESULTS / f"{setting}.launcher.out"


def launcher_pid_path(setting: str) -> Path:
    return RESULTS / f"{setting}.launcher.pid"


def _read_run_status(setting: str) -> tuple[str | None, dict]:
    path = run_json(setting)
    if not path.is_file():
        return None, {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "invalid_json", {}
    status = report.get("status")
    return (str(status) if status is not None else None), report


def _launcher_out_tail(path: Path, max_chars: int = 1200) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def finalize_launcher_out(setting: str, gpu: int | None, exit_code: int | None = None) -> bool:
    out = launcher_out_path(setting)
    pid_path = launcher_pid_path(setting)
    status, report = _read_run_status(setting)
    failed = status != "ok"
    if exit_code is not None and exit_code != 0:
        failed = True
    if failed:
        err = report.get("error") if isinstance(report.get("error"), str) else None
        tail = _launcher_out_tail(out) if out.is_file() else ""
        bits = [f"launcher finished with failure setting={setting}"]
        if exit_code is not None:
            bits.append(f"exit={exit_code}")
        bits.append(f"run_status={status!r}")
        if err:
            bits.append(f"error={err[:400]}")
        if tail:
            bits.append(f"launcher.out_tail={tail.replace(chr(10), ' | ')}")
        append_city_launch_log(CITY, setting, gpu if gpu is not None else -1, "; ".join(bits))
    removed = False
    if out.is_file():
        try:
            out.unlink()
            removed = True
        except OSError as exc:
            log(f"failed to delete {out.name}: {exc!r}")
    if pid_path.is_file():
        try:
            pid_path.unlink()
            removed = True
        except OSError as exc:
            log(f"failed to delete {pid_path.name}: {exc!r}")
    return removed


def _launcher_pid_alive(setting: str) -> bool:
    pid_path = launcher_pid_path(setting)
    if not pid_path.is_file():
        return False
    raw = pid_path.read_text(encoding="utf-8").strip()
    return bool(raw.isdigit() and _cmdline(int(raw)))


def _invalidate_climb_caches() -> None:
    global _CLIMB_OK_CACHE, _CLIMB_OK_MTIME, _CLIMB_DONE_CACHE, _CLIMB_DONE_MTIME
    _CLIMB_OK_CACHE = None
    _CLIMB_OK_MTIME = None
    _CLIMB_DONE_CACHE = None
    _CLIMB_DONE_MTIME = None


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
    status = report.get("status")
    if status not in {"ok", "error"}:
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
    """Record finished metrics into climb_history.csv, then delete the whole setting dir.

    Durable record is results/beijing/climb_history.csv (+ climb_progress.md).
    """
    import shutil

    # Never delete under a live trainer (avoids run.json write races / double-claim).
    if setting in running_settings():
        return []
    run_dir = RESULTS / setting
    if not run_dir.is_dir():
        return []
    rj = run_dir / "run.json"
    if not rj.is_file():
        # No metrics → do not delete (may still be preparing).
        return []
    if not ensure_climb_history_row(setting):
        log(f"skip delete {setting}: not archived to climb_history")
        return []
    # Re-check live right before rmtree.
    if setting in running_settings():
        return []
    removed: list[str] = [f"{setting}/"]
    try:
        shutil.rmtree(run_dir)
    except OSError as exc:
        log(f"failed to rmtree {setting}: {exc!r}")
        return []
    # Drop sidecar launcher files if still present.
    for side in (launcher_out_path(setting), launcher_pid_path(setting)):
        if side.is_file():
            try:
                side.unlink()
                removed.append(side.name)
            except OSError as exc:
                log(f"failed to delete {side.name}: {exc!r}")
    return removed


# Back-compat alias used by batch_worker / older call sites.
def strip_run_artifacts(setting: str) -> list[str]:
    return archive_and_delete_setting(setting)


def cleanup_finished_run_artifacts(limit: int = 200) -> int:
    """Sweep finished setting dirs: archive to climb_history, then delete whole folder."""
    n = 0
    live = set(running_settings())
    dirs = [
        p
        for p in RESULTS.iterdir()
        if p.is_dir() and not p.name.startswith(("_", ".")) and (p / "run.json").is_file()
    ]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for d in dirs[:limit]:
        if d.name in live:
            continue
        removed = archive_and_delete_setting(d.name)
        if removed:
            n += 1
    return n


def maybe_write_climb_progress(force: bool = False) -> Path | None:
    """Rewrite climb_progress.md on an interval (strategies / findings / gaps)."""
    global _LAST_PROGRESS_TS
    now = time.time()
    if not force and _LAST_PROGRESS_TS and (now - _LAST_PROGRESS_TS) < PROGRESS_SEC:
        return None
    path = write_climb_progress_md()
    _LAST_PROGRESS_TS = now
    return path


def write_climb_progress_md() -> Path:
    """Periodic climb report: strategy, findings, missing info. Source = climb_history.csv."""
    import csv
    from datetime import datetime

    STHGCN = {"acc1": 0.453, "acc5": 0.640, "ndcg5": 0.552}
    rows: list[dict] = []
    if CLIMB_HISTORY.is_file():
        with CLIMB_HISTORY.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                rows.append(row)

    def _f(key: str, row: dict) -> float | None:
        raw = row.get(key)
        if raw is None or raw == "":
            return None
        try:
            return float(raw)
        except ValueError:
            return None

    ok_rows = [
        r
        for r in rows
        if (r.get("status") or "") == "ok"
        and ((r.get("protocol") or "sthgcn") in {"", "sthgcn"})
        and _f("test_acc@1", r) is not None
    ]
    err_rows = [r for r in rows if (r.get("status") or "") == "error"]
    # Latest row per setting.
    by_setting: dict[str, dict] = {}
    for r in ok_rows:
        s = r.get("setting") or ""
        if not s:
            continue
        prev = by_setting.get(s)
        if prev is None or (r.get("timestamp") or "") >= (prev.get("timestamp") or ""):
            by_setting[s] = r
    ranked = sorted(
        by_setting.values(),
        key=lambda r: (_f("test_acc@1", r) or 0.0),
        reverse=True,
    )

    def rel(ours: float | None, tgt: float) -> str:
        if ours is None or tgt == 0:
            return "—"
        return f"{(ours / tgt - 1.0) * 100:+.1f}%"

    def fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:.4f}"

    best = ranked[0] if ranked else None
    beat = [
        r
        for r in ranked
        if (_f("test_acc@1", r) or 0) >= STHGCN["acc1"]
        and (_f("test_acc@5", r) or 0) >= STHGCN["acc5"]
        and (_f("test_ndcg@5", r) or 0) >= STHGCN["ndcg5"]
    ]
    live = running_settings()
    try:
        counts = gpu_job_counts()
    except Exception:  # noqa: BLE001
        counts = {}
    q_n = 0
    try:
        st = load_state()
        q_n = len(st.get("queue") or [])
    except Exception:  # noqa: BLE001
        pass

    # Strategy families currently in play (from scheduler constants / prefixes).
    strategies = [
        f"train lead fallback: `{TRAIN_LEAD}`; Acc@1-best base preferred by autogen",
        f"causal lead: `{CAUSAL_LEAD}`",
        "seed fixed to **0** — seed-scan / bjt-ms / wave-seed aborted & removed",
        "autogen is design-focused: only refill free seats + small buffer (no ≥240 floor)",
        "12 resident seat workers (3/GPU) claim tasks; prepared fingerprint cache; POLL_SEC=0.2",
        "schedule_log.csv + design_intents.csv (structure hypothesis per setting)",
    ]

    findings: list[str] = []
    if best:
        a1 = _f("test_acc@1", best)
        a5 = _f("test_acc@5", best)
        n5 = _f("test_ndcg@5", best)
        findings.append(
            f"Acc@1 best so far: `{best.get('setting')}` = "
            f"{fmt(a1)} / {fmt(a5)} / {fmt(n5)} "
            f"({rel(a1, STHGCN['acc1'])} / {rel(a5, STHGCN['acc5'])} / {rel(n5, STHGCN['ndcg5'])} vs STHGCN)"
        )
    else:
        findings.append("尚无 protocol=sthgcn ok 的 Acc@1 记录")
    findings.append(
        f"ok settings={len(by_setting)}  error rows={len(err_rows)}  "
        f"FULL beat STHGCN (Acc@1/5 + NDCG@5)={len(beat)}"
    )
    if beat:
        findings.append("已有 FULL 超过 STHGCN 的 setting: " + ", ".join(
            f"`{r.get('setting')}`" for r in beat[:5]
        ))
    else:
        findings.append(
            "尚未 FULL 超过 STHGCN(0.453/0.640/0.552)；"
            "当前以 Acc@1 为主优化，但仍需抬 Acc@5/NDCG@5"
        )
    # Top gap metrics
    if ranked:
        top5 = ranked[:5]
        findings.append(
            "Top-5 Acc@1: "
            + "; ".join(
                f"`{r.get('setting')}`={fmt(_f('test_acc@1', r))} ({rel(_f('test_acc@1', r), STHGCN['acc1'])})"
                for r in top5
            )
        )

    gaps = [
        "新方法（contrastive / mixup / SWA / label smoothing 等）多数尚未落地代码",
        "FULL 超过 STHGCN 仍缺；Acc@5 / NDCG@5 明显落后于 Acc@1",
        "Osaka / 其他城市本调度器不碰；跨城迁移证据仍缺",
        "删除 setting 目录后，细节靠 climb_history.csv + climb_history_xattn.csv + schedule_log.csv",
    ]

    # t444u: xattn-series board reads the small sidecar only (not the full main table).
    xattn_rows: list[dict] = []
    if CLIMB_HISTORY_XATTN.is_file():
        with CLIMB_HISTORY_XATTN.open(encoding="utf-8", newline="") as handle:
            xattn_rows = list(csv.DictReader(handle))
    xattn_ok = [
        r
        for r in xattn_rows
        if (r.get("status") or "") == "ok"
        and ((r.get("protocol") or "sthgcn") in {"", "sthgcn"})
        and _f("test_acc@1", r) is not None
    ]
    xattn_by: dict[str, dict] = {}
    for r in xattn_ok:
        s = r.get("setting") or ""
        if not s:
            continue
        prev = xattn_by.get(s)
        if prev is None or (r.get("timestamp") or "") >= (prev.get("timestamp") or ""):
            xattn_by[s] = r
    xattn_ranked = sorted(
        xattn_by.values(),
        key=lambda r: (_f("test_acc@1", r) or 0.0),
        reverse=True,
    )

    now = datetime.now(TOKYO).strftime("%Y-%m-%d %H:%M Asia/Tokyo")
    lines = [
        "# Beijing climb progress",
        "",
        f"_Updated: {now}. Sources: `climb_history.csv` (full) + `climb_history_xattn.csv` (xattn series). Not pushed to git._",
        "",
        "## Targets",
        "",
        "STHGCN Beijing: **Acc@1 ≥ 0.453**, **Acc@5 ≥ 0.640**, **NDCG@5 ≥ 0.552**.",
        "Climb uses **seed=0** only; beat = single-run metrics under STHGCN protocol (no seed ensemble).",
        "",
        "## Live status",
        "",
        f"- seats: `{counts}`",
        f"- running ({len(live)}): {', '.join(f'`{s}`' for s in sorted(live)[:20]) or '—'}",
        f"- queue length: **{q_n}**",
        f"- climb_history ok settings: **{len(by_setting)}**; error rows: **{len(err_rows)}**",
        f"- climb_history_xattn ok settings: **{len(xattn_by)}** (sidecar rows={len(xattn_rows)})",
        "",
        "## Strategy in use",
        "",
    ]
    for s in strategies:
        lines.append(f"- {s}")
    lines.extend(["", "## Findings", ""])
    for fnd in findings:
        lines.append(f"- {fnd}")
    lines.extend(["", "## Missing information / gaps", ""])
    for g in gaps:
        lines.append(f"- {g}")

    lines.extend(
        [
            "",
            "## Top Acc@1 (latest per setting)",
            "",
            "| setting | Acc@1 | Acc@5 | NDCG@5 | %Acc@1 | %Acc@5 | %NDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in ranked[:20]:
        a1, a5, n5 = _f("test_acc@1", r), _f("test_acc@5", r), _f("test_ndcg@5", r)
        lines.append(
            f"| {r.get('setting')} | {fmt(a1)} | {fmt(a5)} | {fmt(n5)} | "
            f"{rel(a1, STHGCN['acc1'])} | {rel(a5, STHGCN['acc5'])} | {rel(n5, STHGCN['ndcg5'])} |"
        )
    if not ranked:
        lines.append("| — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## XAttn series (from `climb_history_xattn.csv` only)",
            "",
            "Rule: setting name contains `seqsyn` / `xattn` / `xattnpure`, or "
            "`xov-`+`xattnpure`, or config `synergy_seq_mode=xattn` / `synergy_seq_pure`.",
            "Main `climb_history.csv` still keeps every row; this sidecar is the fast board.",
            "",
            "| setting | Acc@1 | Acc@5 | NDCG@5 | %Acc@1 | %Acc@5 | %NDCG@5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in xattn_ranked[:20]:
        a1, a5, n5 = _f("test_acc@1", r), _f("test_acc@5", r), _f("test_ndcg@5", r)
        lines.append(
            f"| {r.get('setting')} | {fmt(a1)} | {fmt(a5)} | {fmt(n5)} | "
            f"{rel(a1, STHGCN['acc1'])} | {rel(a5, STHGCN['acc5'])} | {rel(n5, STHGCN['ndcg5'])} |"
        )
    if not xattn_ranked:
        lines.append("| — | — | — | — | — | — | — |")

    PROGRESS_MD.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return PROGRESS_MD


def cleanup_finished_launcher_outs() -> list[str]:
    running = running_settings()
    settings: set[str] = set()
    for path in RESULTS.glob("*.launcher.out"):
        settings.add(path.name[: -len(".launcher.out")])
    for path in RESULTS.glob("*.launcher.pid"):
        settings.add(path.name[: -len(".launcher.pid")])
    deleted: list[str] = []
    for setting in sorted(settings):
        if setting in running or _launcher_pid_alive(setting):
            continue
        status, _report = _read_run_status(setting)
        out = launcher_out_path(setting)
        pid_path = launcher_pid_path(setting)
        if status is None and not out.is_file() and not pid_path.is_file():
            continue
        if status is None and not out.is_file() and pid_path.is_file():
            try:
                pid_path.unlink()
                deleted.append(setting)
            except OSError as exc:
                log(f"failed to delete {pid_path.name}: {exc!r}")
            continue
        gpu = running.get(setting)
        if finalize_launcher_out(setting, gpu if isinstance(gpu, int) else -1):
            deleted.append(setting)
    return deleted


def _schedule_mark_ended(setting: str, gpu: int | None = None, exit_code: int | None = None) -> None:
    """Update schedule_log end/status from run.json when present, else exit_code."""
    status = schedule_log.STATUS_FAILED
    path = run_json(setting)
    if path.is_file():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("status") == "ok":
                status = schedule_log.STATUS_DONE
            elif report.get("status") == "error":
                status = schedule_log.STATUS_FAILED
            elif exit_code == 0:
                status = schedule_log.STATUS_DONE
        except (OSError, json.JSONDecodeError):
            if exit_code == 0:
                status = schedule_log.STATUS_DONE
    elif exit_code == 0:
        status = schedule_log.STATUS_DONE
    try:
        schedule_log.mark_ended(
            setting,
            status=status,
            path=SCHEDULE_LOG,
            gpu=gpu,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"schedule_log end skipped {setting}: {exc!r}")


def run_one(setting: str, gpu: int) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    out = launcher_out_path(setting)
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "run_all.py"),
        "--cities",
        CITY,
        "--setting",
        setting,
        "--gpus",
        str(gpu),
        "--keep-ckpt-on-breakthrough",
    ]
    # Only reprepare when prepared artifacts are missing (prepare ~28s of ~50s jobs).
    try:
        from scripts.run_all import prepared_ready
        if not prepared_ready(RESULTS / setting / "prepared"):
            cmd.append("--reprepare")
    except Exception:
        cmd.append("--reprepare")
    code = 1
    train_pid: int | None = None
    try:
        with open(out, "a", encoding="utf-8") as handle:
            handle.write(f"\n===== {tokyo_now()} gpu={gpu} =====\n")
            handle.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=handle,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            train_pid = proc.pid
            launcher_pid_path(setting).write_text(str(proc.pid) + "\n", encoding="utf-8")
            try:
                schedule_log.mark_started(
                    setting,
                    gpu=gpu,
                    path=SCHEDULE_LOG,
                    config_dir=CFG_DIR,
                    setting_pid=train_pid,
                )
            except Exception as exc:  # noqa: BLE001
                log(f"schedule_log start skipped {setting}: {exc!r}")
            code = proc.wait()
    finally:
        finalize_launcher_out(setting, gpu, exit_code=code)
        _schedule_mark_ended(setting, gpu=gpu, exit_code=code)
        # Metrics → climb_history.csv; delete entire results/beijing/<setting>/.
        removed = archive_and_delete_setting(setting)
        if removed:
            log(f"archived+deleted {setting}")
            maybe_write_climb_progress(force=True)
    return code


def launch(setting: str, gpu: int) -> int:
    return launch_batch([setting], gpu)


def launch_batch(settings: list[str], gpu: int) -> int:
    """Launch one setting or a seed batch; track pid on all members."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not settings:
        raise ValueError("empty batch")
    primary = settings[0]
    if len(settings) == 1:
        log(f"LAUNCH beijing/{primary} gpu={gpu}")
        cmd = [PYTHON, str(Path(__file__).resolve()), "--run-one", primary, str(gpu)]
    else:
        joined = ",".join(settings)
        log(f"LAUNCH_BATCH n={len(settings)} gpu={gpu} settings={joined}")
        cmd = [
            PYTHON,
            str(ROOT / "scripts" / "beijing_batch_worker.py"),
            "--gpu",
            str(gpu),
            "--settings",
            joined,
        ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    nl = chr(10)
    for s in settings:
        launcher_pid_path(s).write_text(str(proc.pid) + nl, encoding="utf-8")
    # Ensure queued rows exist; start timestamps are set in run_one / batch_worker
    # when each setting actually begins on the GPU.
    try:
        # setting_pid / start are filled in run_one or batch_worker when train starts.
        schedule_log.mark_queued(
            settings,
            path=SCHEDULE_LOG,
            config_dir=CFG_DIR,
            schedule_pid=os.getpid(),
        )
    except Exception as exc:  # noqa: BLE001
        log(f"schedule_log launch write skipped: {exc!r}")
    return proc.pid


def _seat_worker_pid_path(gpu: int, slot: int) -> Path:
    return RESULTS / f"seat_worker_gpu{gpu}_slot{slot}.pid"


def _seat_worker_alive(gpu: int, slot: int) -> bool:
    path = _seat_worker_pid_path(gpu, slot)
    if not path.is_file():
        return False
    raw = path.read_text(encoding="utf-8").strip()
    if not raw.isdigit():
        return False
    return bool(_cmdline(int(raw)))


def ensure_seat_workers() -> list[tuple[int, int, int]]:
    """Ensure 12 resident seat workers (3 slots × 4 GPUs). Returns started (gpu,slot,pid)."""
    started: list[tuple[int, int, int]] = []
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "seat_workers.log"
    for g in GPUS:
        for slot in SEAT_SLOTS:
            if _seat_worker_alive(g, slot):
                continue
            cmd = [
                PYTHON,
                str(ROOT / "scripts" / "beijing_seat_worker.py"),
                "--gpu",
                str(g),
                "--slot",
                str(slot),
            ]
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(f"\n===== start gpu={g} slot={slot} at {tokyo_now()} =====\n")
                handle.flush()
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
    ensure_queue(state)
    # Drop seed-scan names continuously. Keep xattn base+ablations even if a
    # prior abort row made protocol_ok True (claim path has the same exception),
    # but never keep contrasts that already have ok sthgcn metrics.
    xattn_only_pre = (RESULTS / "XATTN_CLIMB_ONLY").is_file()
    try:
        from scripts.beijing_climb_autogen import XATTN_PURE_CONTRASTS as _contrasts_pre
    except Exception:
        _contrasts_pre = frozenset(
            {
                "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1",
                "bjt-xattn-pure-magbal-surdmoe-v1",
                "bjt-xattn-pure-magbal-v1",
                "bjt-xattn-pure-nomagbal-v1",
            }
        )
    ok_hist_pre = _climb_history_ok_settings()
    before = list(state.get("queue") or [])
    state["queue"] = [
        s
        for s in before
        if isinstance(s, str)
        and not is_seed_scan_setting(s)
        and (
            not protocol_ok(s)
            or (
                xattn_only_pre
                and s in _contrasts_pre
                and s not in ok_hist_pre
                and setting_yaml(s).is_file()
            )
        )
    ]
    deleted = cleanup_finished_launcher_outs()
    if deleted:
        log(f"deleted finished launcher.out/pid: {', '.join(deleted)}")
    archived_n = cleanup_finished_run_artifacts(limit=200)
    if archived_n:
        log(f"archived+deleted {archived_n} finished setting dirs")
    maybe_write_climb_progress()
    running = running_settings()
    counts = gpu_job_counts()
    # Design-focused refill: only when free seats exceed queued candidates + buffer.
    free = sum(max(0, MAX_SURD_JOBS_PER_GPU - counts.get(g, 0)) for g in GPUS)
    qn = len(state.get("queue") or [])
    if qn < min(QUEUE_HARD_CAP, free + QUEUE_BUFFER):
        ensure_queue(state, design_focused=True)
    log(f"seats {counts} running={sorted(running)} q_n={len(state.get('queue') or [])}")
    xattn_only = (RESULTS / "XATTN_CLIMB_ONLY").is_file()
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

    ok_hist = _climb_history_ok_settings()

    def _keep_queued(s: str) -> bool:
        if not isinstance(s, str) or is_seed_scan_setting(s) or s in running:
            return False
        # Keep pure-xattn base+ablations after abort/error, but not after ok metrics.
        if (
            xattn_only
            and s in _contrasts
            and s not in ok_hist
            and setting_yaml(s).is_file()
        ):
            return True
        return not protocol_ok(s)

    state["queue"] = [s for s in state["queue"] if _keep_queued(s)]
    if xattn_only:
        head = [
            s
            for s in (_ctrl, *_contrasts)
            if setting_yaml(s).is_file() and s not in running and s not in ok_hist
        ]
        # Preserve order, drop dupes from (*_contrasts) after control.
        seen_h: set[str] = set()
        head_u: list[str] = []
        for s in head:
            if s in seen_h:
                continue
            seen_h.add(s)
            head_u.append(s)
        if head_u:
            state["queue"] = head_u + [s for s in state["queue"] if s not in seen_h]

    if USE_SEAT_WORKERS:
        started = ensure_seat_workers()
        if started:
            log(f"seat_workers started n={len(started)}")
        return

    # Legacy per-job launch path (fallback).
    try:
        from scripts.meta_scheduler_lib import city_may_launch  # noqa: WPS433
    except Exception:  # noqa: BLE001

        def city_may_launch(city: str, gpu: int) -> bool:  # type: ignore[misc]
            return True

    for g in GPUS:
        if not city_may_launch(CITY, g):
            continue
        while counts.get(g, 0) < MAX_SURD_JOBS_PER_GPU:
            if not city_may_launch(CITY, g):
                break
            cand = [
                s
                for s in state["queue"]
                if s not in running
                and not protocol_ok(s)
                and not is_seed_scan_setting(s)
                and setting_yaml(s).is_file()
            ]
            if not cand:
                ensure_queue(state)
                cand = [
                    s
                    for s in state["queue"]
                    if s not in running
                    and not protocol_ok(s)
                    and not is_seed_scan_setting(s)
                    and setting_yaml(s).is_file()
                ]
            if not cand:
                break
            batch = pack_batch(cand, running)
            pid = launch_batch(batch, g)
            state.setdefault("launched", []).append(
                {"setting": batch[0], "batch": batch, "gpu": g, "pid": pid, "at": tokyo_now()}
            )
            for s in batch:
                running[s] = g
                if s in state["queue"]:
                    state["queue"].remove(s)
            counts[g] = counts.get(g, 0) + 1


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--run-one":
        if len(args) != 3:
            print("usage: beijing_queue_scheduler.py --run-one SETTING GPU", file=sys.stderr)
            return 2
        setting = args[1]
        gpu = int(args[2])
        os.chdir(ROOT)
        return run_one(setting, gpu)

    os.chdir(ROOT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
    log(f"scheduler start root={ROOT} max_per_gpu={MAX_SURD_JOBS_PER_GPU} pid={os.getpid()}")
    state = load_state()
    dropped = [s for s in (state.get("queue") or []) if isinstance(s, str) and protocol_ok(s)]
    if dropped:
        for s in dropped:
            state.setdefault("done", []).append(
                {"setting": s, "at": tokyo_now(), "reason": "protocol_ok_or_history"}
            )
        state["queue"] = [s for s in (state.get("queue") or []) if isinstance(s, str) and s not in set(dropped)]
        log(f"dropped {len(dropped)} already-ok queue heads")
    # Schedule log recover: orphans → aborted; backfill queue/running/history.
    try:
        live = running_settings()
        aborted = schedule_log.reconcile_orphans(live, path=SCHEDULE_LOG)
        if aborted:
            log(f"schedule_log aborted orphans n={len(aborted)}")
        hist_n = schedule_log.backfill_from_climb_history(
            CLIMB_HISTORY, path=SCHEDULE_LOG, config_dir=CFG_DIR
        )
        if hist_n:
            log(f"schedule_log backfill from climb_history +{hist_n}")
        sync = schedule_log.sync_queue_and_running(
            state.get("queue") or [],
            live,
            path=SCHEDULE_LOG,
            config_dir=CFG_DIR,
        )
        log(f"schedule_log sync queued={sync['queued']} running={sync['running']}")
    except Exception as exc:  # noqa: BLE001
        log(f"schedule_log startup skipped: {exc!r}")
    ensure_queue(state)
    # One-shot: archive+delete any finished setting dirs already on disk.
    n0 = cleanup_finished_run_artifacts(limit=10_000)
    if n0:
        log(f"startup archived+deleted {n0} existing setting dirs")
    maybe_write_climb_progress(force=True)
    save_state(state)
    while True:
        if STOP.is_file():
            log("QUEUE_STOP present; exiting")
            return 0
        try:
            HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
            fill_once(state)
            save_state(state)
        except Exception as exc:  # noqa: BLE001
            log(f"scheduler error: {exc!r}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
