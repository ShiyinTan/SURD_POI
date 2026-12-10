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

from scripts.run_all import MAX_SURD_JOBS_PER_GPU, append_city_launch_log  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "beijing"
LOGS = ROOT / "logs"
STOP = RESULTS / "QUEUE_STOP"
STATE = RESULTS / "queue_scheduler_state.json"
PID_FILE = RESULTS / "queue_scheduler.pid"
HEARTBEAT = RESULTS / "queue_scheduler.heartbeat"
CLIMB_HISTORY = RESULTS / "climb_history.csv"
PYTHON = sys.executable
CITY = "beijing"
GPUS = (0, 1, 2, 3)  # Beijing owns all GPUs
POLL_SEC = 0.5
QUEUE_FLOOR = 60
# Keep run.json (+ config.yaml). Strip bulky leftovers after metrics are saved.
KEEP_RUN_FILES = frozenset({"run.json", "config.yaml"})
STRIP_NAMES = frozenset(
    {
        "log.txt",
        "train.log",
        "eval.log",
        "metrics.json",
        "history.json",
        "predictions.npz",
        "embeddings.pt",
        "examples.pt",
    }
)
_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None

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



def setting_terminal(setting: str) -> bool:
    """True when this setting should not be relaunched (ok or permanent error)."""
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


def pack_batch(settings: list[str], running: dict) -> list[str]:
    """Pack consecutive seed-only / bjt-ms siblings into one batch seat job."""
    if not settings:
        return []
    head = settings[0]
    batch = [head]
    # pack following queue items that are seed siblings of head
    def base_key(s: str) -> str:
        m = re.match(r"^bjt-ms-(.+)-s\d+$", s)
        if m:
            return "ms:" + m.group(1)
        m = re.match(r"^(.+)-seed-?\d+$", s)
        if m:
            return "seed:" + m.group(1)
        m = re.match(r"^(.+)-s\d+$", s)
        if m and "topseed" in s:
            return "top:" + m.group(1)
        return s

    key = base_key(head)
    if key == head:
        return [head]
    for s in settings[1:]:
        if s in running:
            continue
        if base_key(s) != key:
            break
        batch.append(s)
        if len(batch) >= 4:
            break
    return batch


def protocol_ok(setting: str) -> bool:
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


def ensure_queue(state: dict) -> None:
    pending = [s for s in (state.get("queue") or []) if isinstance(s, str)]
    front: list[str] = []
    climb: list[str] = []

    # Priority Acc@5/NDCG stack on TRAIN_LEAD baseline.
    for s in PRIORITY_CLIMB:
        if not setting_yaml(s).is_file() or protocol_ok(s):
            continue
        if s in pending:
            pending.remove(s)
        if s not in front:
            front.append(s)

    # Disk pickup: bjt-* train / bjc-* causal overlays.
    for path in sorted((ROOT / "configs" / CITY).glob("bj[tc]-*.yaml")):
        s = path.stem
        if protocol_ok(s) or s in front or s in climb or s in pending:
            continue
        climb.append(s)

    # Autogen when residual queue thin (continuous climb). Reload module so
    # long-lived scheduler picks up timed-wave / never_dry updates without restart.
    stop_autogen = (RESULTS / "STOP_AUTOGEN").is_file() or os.environ.get("BEIJING_STOP_AUTOGEN") == "1"
    remaining = [s for s in front + climb + pending if not protocol_ok(s) and setting_yaml(s).is_file()]
    if not stop_autogen and len(remaining) < QUEUE_FLOOR:
        try:
            import importlib

            import scripts.beijing_climb_autogen as _autogen

            _autogen = importlib.reload(_autogen)
            need = max(24, QUEUE_FLOOR - len(remaining))
            created = []
            for group in ("train",):
                created.extend(_autogen.generate_never_dry(group, max_new=need))
            for s in created:
                if s not in climb and s not in pending and setting_yaml(s).is_file() and not protocol_ok(s):
                    climb.append(s)
            if created:
                log(f"beijing autogen created {len(created)}: {', '.join(created[:8])}...")
        except Exception as exc:  # noqa: BLE001
            log(f"beijing autogen skipped: {exc!r}")

    if setting_yaml(LEAD).is_file() and not protocol_ok(LEAD):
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
    # multiseed front: unfinished bjt-ms-* verifies before other climb
    try:
        from scripts.beijing_multiseed_board import prioritize_seed_queue, ensure_seed_yamls
        created = ensure_seed_yamls()
        for s in created:
            if s not in front and setting_yaml(s).is_file() and not protocol_ok(s):
                front.insert(0, s)
        merged = front + climb + pending
        state["queue"] = prioritize_seed_queue(merged, created)
        log(f"multiseed front created={len(created)}")
    except Exception as exc:  # noqa: BLE001
        log(f"multiseed front skipped: {exc!r}")
        # drop terminal failures
    merged = [s for s in (front + climb + pending) if not protocol_ok(s)]
    state["queue"] = merged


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


def strip_run_artifacts(setting: str) -> list[str]:
    """After run.json exists, delete bulky leftovers; keep metrics + config."""
    run_dir = RESULTS / setting
    rj = run_dir / "run.json"
    if not run_dir.is_dir() or not rj.is_file():
        return []
    keep_ckpt = False
    try:
        report = json.loads(rj.read_text(encoding="utf-8"))
        keep_ckpt = bool(report.get("checkpoint_kept"))
    except (OSError, json.JSONDecodeError):
        report = {}
    removed: list[str] = []
    # prepared/ is the main space hog and is rebuildable (may be a symlink).
    prep = run_dir / "prepared"
    if prep.exists() or prep.is_symlink():
        import shutil

        try:
            if prep.is_symlink() or prep.is_file():
                prep.unlink()
            else:
                shutil.rmtree(prep, ignore_errors=False)
            removed.append("prepared/")
        except OSError as exc:
            log(f"failed to delete prepared/ for {setting}: {exc!r}")
    for path in list(run_dir.iterdir()):
        name = path.name
        if name in KEEP_RUN_FILES:
            continue
        if name in STRIP_NAMES or name.endswith((".npy", ".npz", ".out", ".pid", ".log")):
            try:
                if path.is_dir():
                    import shutil

                    shutil.rmtree(path)
                else:
                    path.unlink()
                removed.append(name)
            except OSError as exc:
                log(f"failed to delete {setting}/{name}: {exc!r}")
            continue
        if name.endswith(".pt"):
            if keep_ckpt and "checkpoint" in name.lower():
                continue
            try:
                path.unlink()
                removed.append(name)
            except OSError as exc:
                log(f"failed to delete {setting}/{name}: {exc!r}")
    return removed


def cleanup_finished_run_artifacts(limit: int = 80) -> int:
    """Sweep recent finished settings and strip leftovers."""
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
        removed = strip_run_artifacts(d.name)
        if removed:
            n += 1
    return n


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
            launcher_pid_path(setting).write_text(str(proc.pid) + "\n", encoding="utf-8")
            code = proc.wait()
    finally:
        finalize_launcher_out(setting, gpu, exit_code=code)
        # Metrics are in run.json; drop prepared/logs/ckpts so disk stays lean.
        removed = strip_run_artifacts(setting)
        if removed:
            log(f"stripped {setting}: {', '.join(removed)}")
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
    return proc.pid


def fill_once(state: dict) -> None:
    ensure_queue(state)
    deleted = cleanup_finished_launcher_outs()
    if deleted:
        log(f"deleted finished launcher.out/pid: {', '.join(deleted)}")
    stripped_n = cleanup_finished_run_artifacts(limit=40)
    if stripped_n:
        log(f"stripped leftovers for {stripped_n} finished settings")
    running = running_settings()
    counts = gpu_job_counts()
    # If any seat free, force another autogen pass before logging empty queue.
    if any(counts.get(g, 0) < MAX_SURD_JOBS_PER_GPU for g in GPUS):
        ensure_queue(state)
    log(f"seats {counts} running={sorted(running)} q={state.get('queue')}")
    state["queue"] = [s for s in state["queue"] if not protocol_ok(s) and s not in running]
    # Optional meta-scheduler hook (no-op when configs/meta_scheduler.yaml enabled=false).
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
                if s not in running and not protocol_ok(s) and setting_yaml(s).is_file()
            ]
            if not cand:
                ensure_queue(state)
                cand = [
                    s
                    for s in state["queue"]
                    if s not in running and not protocol_ok(s) and setting_yaml(s).is_file()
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
            # no sleep: fill all empty seats immediately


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
    ensure_queue(state)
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
