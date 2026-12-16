#!/usr/bin/env python3
"""Keep every GPU at MAX_SURD_JOBS_PER_GPU Tokyo SURD jobs from a persistent queue.

Runs from the SURD_POI_sthgcn worktree. Does not touch other checkouts.
Skips a setting when results/tokyo/<setting>/run.json is status=ok and protocol=sthgcn,
or when climb_history.csv already has a matching protocol=sthgcn ok row (durable even if
run.json was cleaned). Logs to logs/tokyo-launch.log. Stop with: touch results/scheduler/tokyo/QUEUE_STOP
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_all import MAX_SURD_JOBS_PER_GPU, append_city_launch_log  # noqa: E402

TOKYO = ZoneInfo("Asia/Tokyo")
RESULTS = ROOT / "results" / "tokyo"
SCHED = ROOT / "results" / "scheduler" / "tokyo"
LOGS = ROOT / "logs"
STOP = SCHED / "QUEUE_STOP"
STATE = SCHED / "queue_scheduler_state.json"
PID_FILE = SCHED / "queue_scheduler.pid"
HEARTBEAT = SCHED / "queue_scheduler.heartbeat"
CLIMB_HISTORY = RESULTS / "climb_history.csv"
PYTHON = sys.executable
CITY = "tokyo"
GPUS = (0, 1, 2, 3)
POLL_SEC = 20
_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None

# Initial queue (user order). Later items are appended from climb-plan when empty.
SEED_QUEUE = [
    "all-early-user-gnn",
    "all-early-shrink",
    "all-early-ppr",
    "all-early-user-multihop",
    "all-early-user-transition",
    "all-early-user-recency",
    "all-early-transition-decay",
    "all-early-cat-walk",
    "all-early-tfidf",
    "all-early-how",
    "all-early-session",
    "all-early-knn",
    "all-early-shrink-ppr",
    "all-early-user-transition-recency",
    "all-early-ppr-user-multihop",
    "all-early-shrink-user-gnn",
    "enc64-q128",
    "enc64-user32-q144",
    "interaction-16",
    "interaction-32",
    "widths-x2-user32-q256",
    "layers-4",
    # Phase 9 — training hyperparameters on all-early (STHGCN / test Acc@1).
    "all-early-lambda-0.01",
    "all-early-lambda-0.05",
    "all-early-lambda-0.2",
    "all-early-lambda-0.5",
    "all-early-lr-3e-4",
    "all-early-lr-5e-4",
    "all-early-lr-0.002",
    "all-early-lr-0.003",
    "all-early-batch-32",
    "all-early-batch-128",
    "all-early-batch-256",
    "all-early-repeat-decay-0.25",
    "all-early-repeat-decay-0.75",
    "all-early-distance-km-1",
    "all-early-distance-km-10",
    "all-early-summary-decay-0.25",
    "all-early-summary-decay-0.75",
    "all-early-kappa-n-5",
    "all-early-kappa-n-20",
    "all-early-kappa-I-0.25",
    "all-early-kappa-I-1",
]

# Phase 10 — always prefer these over leftover climb-plan items.
PRIORITY_QUEUE = [
    "best-combo-top2",
    "best-combo-top3",
    "best-combo",
]

# Phase 11 — unlocked only after best-combo is protocol=sthgcn ok.
BEST_COMBO_BASE = "best-combo"
BEST_COMBO_SWEEPS = [
    "best-combo-lr-0.002",
    "best-combo-lr-0.004",
    "best-combo-lambda-0.05",
    "best-combo-lambda-0.2",
    "best-combo-batch-128",
    "best-combo-batch-256",
]

# Phase 12 — unlocked after best-combo-batch-128 is protocol=sthgcn ok.
PHASE12_BASE = "best-combo-batch-128"
PHASE12_SWEEPS = [
    # Signals still off on the base
    "best128-ppr",
    "best128-session",
    "best128-cat-walk",
    "best128-shrink",
    "best128-user-multihop",
    "best128-transition-decay",
    "best128-tfidf",
    # Knobs that helped on all-early
    "best128-kappa-n-5",
    "best128-summary-decay-0.25",
    "best128-repeat-decay-0.75",
    "best128-distance-km-10",
    "best128-kappa-I-1",
    # Dim / capacity
    "best128-enc64",
    "best128-interaction-16",
    "best128-ffn-256",
    "best128-layers-5",
    "best128-user48-q272",
    "best128-attention-8",
    # Fine hparam grid around batch-128 / lr 0.003 / lambda 0.1
    "best128-lr-0.0025",
    "best128-lr-0.0035",
    "best128-lambda-0.05",
    "best128-lambda-0.15",
    "best128-lambda-0.2",
    "best128-batch-96",
    "best128-batch-160",
    "best128-batch-192",
]

# Phase 13 — unlocked after best128-ffn-256 is protocol=sthgcn ok.
PHASE13_BASE = "best128-ffn-256"
PHASE13_SWEEPS = [
    # Merge Phase-12 winners onto ffn-256 (priority)
    "ffn256-attn8",
    "ffn256-kappa-n-5",
    "ffn256-session",
    "ffn256-lambda-0.2",
    "ffn256-distance-km-10",
    "ffn256-interaction-16",
    "ffn256-attn8-kappa",
    "ffn256-attn8-session",
    "ffn256-kappa-session",
    "ffn256-combo3",
    "ffn256-combo3-lambda02",
    "ffn256-combo3-dist10",
    "ffn256-combo4",
    "ffn256-attn8-lambda02",
    # Capacity / remaining singles
    "ffn256-batch-192",
    "ffn256-transition-decay",
    "ffn256-layers-5",
    "ffn256-ffn-384",
    # Fine hparam grid
    "ffn256-lr-0.0025",
    "ffn256-lr-0.0035",
    "ffn256-lr-0.004",
    "ffn256-lambda-0.05",
    "ffn256-lambda-0.15",
    "ffn256-lambda-0.25",
    "ffn256-batch-96",
    "ffn256-batch-160",
]

PHASE14_BASE = "ffn256-lambda-0.2"
# Completed sticky probes (batch160-wd / context ablations) stay out of this list once
# climb_history has protocol=sthgcn ok; protocol_ok() also skips them if re-added by autogen.
PHASE14_SWEEPS = [
    # Principled multi-hop single-var ablations vs batch160 (fair test_context=train).
    # Combo only if singles help — do not auto-add a combo yaml here.
    "p14-l02d10-batch160-mh-norm-poi",
    "p14-l02d10-batch160-mh-norm-cat",
    "p14-l02d10-batch160-mh-norm-loc",
    "p14-l02d10-batch160-mh-norm-ucf",
    "p14-l02d10-batch160-user-graph-embed",
    "p14-l02-d10",
    "p14-l02-session",
    "p14-l02-attn8",
    "p14-l02-ffn384",
    "p14-l02-kappa5",
    "p14-l02-layers5",
    "p14-l02-batch192",
    "p14-l02-batch160",
    "p14-l02-batch96",
    "p14-l02-lr-0.0025",
    "p14-l02-lr-0.0035",
    "p14-l02-lr-0.004",
    "p14-l02-lambda-0.15",
    "p14-l02-lambda-0.18",
    "p14-l02-lambda-0.22",
    "p14-l02-lambda-0.25",
    "p14-l02-dropout-0.1",
    "p14-l02-dropout-0.2",
    "p14-l02-wd-1e-5",
    "p14-l02-wd-1e-4",
    "p14-l02-d10-session",
    "p14-l02-d10-attn8",
    "p14-l02-d10-ffn384",
    "p14-l02-session-attn8",
    "p14-l02-mega",
    "p14-d10-lambda02",
    "p14-d10-session",
    "p14-d10-attn8",
    "p14-d10-ffn384",
    "p14-d10-kappa5",
    "p14-d10-lr-0.004",
    "p14-d10-dropout-0.1",
    "p14-d10-wd-1e-5",
    "p14-f384-lambda02",
    "p14-f384-d10",
    "p14-f384-session",
    "p14-f384-attn8",
    "p14-f384-lambda02-d10",
    "p14-seed-l02-s1",
    "p14-seed-l02-s2",
    "p14-seed-l02-s3",
    "p14-seed-d10-s1",
    "p14-seed-d10-s2",
    "p14-seed-d10-s3",
    "p14-seed-f384-s1",
    "p14-seed-f384-s2",
    "p14-seed-f384-s3",
    "p14-seed-b128-session-s1",
    "p14-seed-b128-session-s2",
    "p14-seed-b128-session-s3",
    "p14-seed-b128-attn8-s1",
    "p14-seed-b128-attn8-s2",
    "p14-seed-b128-attn8-s3",
    "p14-l02d10-session",
    "p14-l02d10-attn8",
    "p14-l02d10-ffn384",
    "p14-l02d10-kappa5",
    "p14-l02d10-lr-0.0025",
    "p14-l02d10-lr-0.0035",
    "p14-l02d10-lr-0.004",
    "p14-l02d10-batch160",
    "p14-l02d10-batch192",
    "p14-l02d10-dropout-0.1",
    "p14-l02d10-wd-1e-5",
    "p14-l02d10-layers5",
    "p14-l02d10-session-attn8",
    "p14-l02d10-session-f384",
    "p14-seed-l02d10-s1",
    "p14-seed-l02-session-s1",
    "p14-seed-l02-f384-s1",
    "p14-seed-l02d10-s2",
    "p14-seed-l02-session-s2",
    "p14-seed-l02-f384-s2",
    "p14-seed-l02d10-s3",
    "p14-seed-l02-session-s3",
    "p14-seed-l02-f384-s3",
    "p14-seed-l02d10-s4",
    "p14-seed-l02-session-s4",
    "p14-seed-l02-f384-s4",
    "p14-l02-summary-0.25",
    "p14-l02-summary-0.75",
    "p14-l02-repeat-0.75",
    "p14-l02-distance-5",
    "p14-l02-distance-15",
    "p14-l02-distance-8",
    "p14-l02-distance-12",
    "p14-l02-enc64",
    "p14-l02-inter16",
    "p14-l02-inter32",
    "p14-l02-user48",
    "p14-l02-heads4",
]


def tokyo_now() -> str:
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
    """Settings with a durable protocol=sthgcn ok row in climb_history.csv."""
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


def protocol_ok(setting: str) -> bool:
    """True when run.json is sthgcn/ok, or climb_history already recorded that win.

    climb_history is the durable source of truth: cleanup may delete result dirs /
    run.json, but sticky PHASE14 heads must not be relaunched after a finished ok.
    """
    path = run_json(setting)
    if path.is_file():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {}
        if report.get("status") == "ok" and report.get("protocol") == "sthgcn":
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
        CITY in cmd or "SURD_POI" in cmd
    )


def running_settings() -> dict[str, int]:
    """setting -> gpu for live run_all workers/launchers (full /proc cmdline)."""
    out: dict[str, int] = {}
    proc = Path("/proc")
    for entry in proc.iterdir():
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
        if setting is None:
            m = re.search(rf"(?:^|[\s=])results/{CITY}/([^/\s]+)/", cmd)
            if m:
                setting = m.group(1)
        if setting is None:
            m = re.search(rf"--out\s+results/{CITY}/(\S+)", cmd)
            if m:
                setting = m.group(1).rstrip("/")
        m = re.search(r"--gpus?\s+(\d+)", cmd)
        if m:
            gpu = int(m.group(1))
        m = re.search(r"--gpu\s+(\d+)", cmd)
        if m:
            gpu = int(m.group(1))
        if setting:
            out[setting] = gpu if gpu is not None else out.get(setting, -1)
    return out


def worker_gpu_counts() -> dict[int, int]:
    """One count per live run_all --worker on each GPU."""
    counts = {g: 0 for g in GPUS}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        cmd = _cmdline(int(entry.name))
        if "scripts/run_all.py" not in cmd or "--worker" not in cmd:
            continue
        if CITY not in cmd and f"results/{CITY}" not in cmd:
            continue
        m = re.search(r"--gpu\s+(\d+)", cmd)
        if not m:
            continue
        g = int(m.group(1))
        if g in counts:
            counts[g] += 1
    return counts


def gpu_job_counts() -> dict[int, int]:
    """Count live SURD workers per GPU; drop stale seat files."""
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
    workers = worker_gpu_counts()
    for g in GPUS:
        counts[g] = max(counts[g], workers[g])
    return counts


def climb_plan_settings() -> list[str]:
    text = (ROOT / "climb-plan.md").read_text(encoding="utf-8")
    found = []
    seen = set()
    for m in re.finditer(r"configs/tokyo/([A-Za-z0-9._-]+)\.yaml", text):
        name = m.group(1)
        if name in seen or name in ("base",):
            continue
        if not setting_yaml(name).is_file():
            continue
        # Skip non-climb probes / unfair protocol settings.
        if name in ("select_test", "testcontext", "probe"):
            continue
        seen.add(name)
        found.append(name)
    return found


def load_state() -> dict:
    if STATE.is_file():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"queue": list(SEED_QUEUE), "done": [], "launched": []}


def save_state(state: dict) -> None:
    SCHED.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _known_settings(state: dict, pending: list[str]) -> set[str]:
    known: set[str] = set(pending)
    for d in state.get("done") or []:
        if isinstance(d, dict) and isinstance(d.get("setting"), str):
            known.add(d["setting"])
        elif isinstance(d, str):
            known.add(d)
    for item in state.get("launched") or []:
        # launched entries are dicts {"setting", "gpu", "pid", "at"}; tolerate bare strings.
        if isinstance(item, dict) and isinstance(item.get("setting"), str):
            known.add(item["setting"])
        elif isinstance(item, str):
            known.add(item)
    return known


def ensure_queue(state: dict) -> None:
    queue = [s for s in state.get("queue") or [] if isinstance(s, str)]
    # Drop completed protocol-ok and missing yaml (except keep for later).
    pending = []
    for s in queue:
        if protocol_ok(s):
            state.setdefault("done", []).append({"setting": s, "at": tokyo_now(), "reason": "protocol_ok"})
            continue
        if not setting_yaml(s).is_file():
            log(f"skip missing yaml {s}")
            continue
        pending.append(s)
    if not pending:
        extra = []
        known = _known_settings(state, pending)
        for s in climb_plan_settings():
            if s in known or protocol_ok(s):
                continue
            extra.append(s)
        if extra:
            log(f"queue empty; appending {len(extra)} climb-plan settings")
            pending.extend(extra)

    # Priority: Phase 10 best-combo stacks ahead of leftover climb-plan items.
    front: list[str] = []
    for s in PRIORITY_QUEUE:
        if not setting_yaml(s).is_file() or protocol_ok(s):
            continue
        if s in pending:
            pending.remove(s)
        front.append(s)

    # Phase 11 sweeps unlock only after best-combo finishes under protocol=sthgcn.
    sweeps: list[str] = []
    if protocol_ok(BEST_COMBO_BASE):
        for s in BEST_COMBO_SWEEPS:
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if s not in front and s not in sweeps:
                sweeps.append(s)
        if sweeps and not state.get("_best_combo_sweeps_logged"):
            log(f"best-combo ok; unlocking {len(sweeps)} Phase 11 sweeps")
            state["_best_combo_sweeps_logged"] = True

    # Phase 12: single-factor overlays on best-combo-batch-128.
    phase12: list[str] = []
    if protocol_ok(PHASE12_BASE):
        for s in PHASE12_SWEEPS:
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if s not in front and s not in sweeps and s not in phase12:
                phase12.append(s)
        if phase12 and not state.get("_phase12_sweeps_logged"):
            log(f"{PHASE12_BASE} ok; unlocking {len(phase12)} Phase 12 best128 sweeps")
            state["_phase12_sweeps_logged"] = True

    # Phase 13: overlays/combos on best128-ffn-256 (STHGCN-cleared base).
    phase13: list[str] = []
    if protocol_ok(PHASE13_BASE):
        for s in PHASE13_SWEEPS:
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if s not in front and s not in sweeps and s not in phase12 and s not in phase13:
                phase13.append(s)
        if phase13 and not state.get("_phase13_sweeps_logged"):
            log(f"{PHASE13_BASE} ok; unlocking {len(phase13)} Phase 13 ffn256 sweeps")
            state["_phase13_sweeps_logged"] = True

    # Phase 14: continue-climb overlays/seeds on current best FULL basins.
    # Also pick up autogen yamls (p14*.yaml / p14x*.yaml) written on disk.
    phase14: list[str] = []
    phase14_names = list(PHASE14_SWEEPS)
    for path in sorted((ROOT / "configs" / CITY).glob("p14*.yaml")):
        if path.stem not in phase14_names:
            phase14_names.append(path.stem)
    if protocol_ok(PHASE14_BASE):
        for s in phase14_names:
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if (
                s not in front
                and s not in sweeps
                and s not in phase12
                and s not in phase13
                and s not in phase14
            ):
                phase14.append(s)
        if phase14 and not state.get("_phase14_sweeps_logged"):
            log(f"{PHASE14_BASE} ok; unlocking {len(phase14)} Phase 14 continue sweeps")
            state["_phase14_sweeps_logged"] = True

    # When Phase-14 residual is thin, auto-write more overlays from the current best FULL.
    # Tonight (Beijing climb): touch results/tokyo/STOP_AUTOGEN to freeze expansion; leftover
    # Tokyo queue items stay behind Beijing via shared seats + empty/low Tokyo priority.
    remaining14 = [s for s in phase14 if not protocol_ok(s)]
    stop_autogen = (SCHED / "STOP_AUTOGEN").is_file() or os.environ.get("TOKYO_STOP_AUTOGEN") == "1"
    if stop_autogen:
        if not state.get("_autogen_stopped_logged"):
            log("STOP_AUTOGEN set; not expanding Tokyo Phase-14 autogen")
            state["_autogen_stopped_logged"] = True
    elif protocol_ok(PHASE14_BASE) and len(remaining14) < 12:
        try:
            from scripts.tokyo_climb_autogen import generate_batch  # noqa: WPS433

            created = generate_batch(max_new=24)
            for s in created:
                if s not in PHASE14_SWEEPS:
                    PHASE14_SWEEPS.append(s)
                if s not in phase14 and s not in pending and setting_yaml(s).is_file() and not protocol_ok(s):
                    phase14.append(s)
            if created:
                log(f"autogen created {len(created)} continue-climb settings: {', '.join(created[:8])}...")
                state["_phase14_autogen_batches"] = int(state.get("_phase14_autogen_batches") or 0) + 1
        except Exception as exc:  # noqa: BLE001 — keep scheduler alive
            log(f"autogen skipped: {exc!r}")

    # Keep any not-yet-started priority/sweep seeds visible even on a fresh state.
    for s in PRIORITY_QUEUE + BEST_COMBO_SWEEPS + PHASE12_SWEEPS + PHASE13_SWEEPS + PHASE14_SWEEPS:
        if s in front or s in sweeps or s in phase12 or s in phase13 or s in phase14 or s in pending:
            continue
        if not setting_yaml(s).is_file() or protocol_ok(s):
            continue
        if s in PRIORITY_QUEUE:
            front.append(s)
        elif s in BEST_COMBO_SWEEPS and protocol_ok(BEST_COMBO_BASE):
            sweeps.append(s)
        elif s in PHASE12_SWEEPS and protocol_ok(PHASE12_BASE):
            phase12.append(s)
        elif s in PHASE13_SWEEPS and protocol_ok(PHASE13_BASE):
            phase13.append(s)
        elif s in PHASE14_SWEEPS and protocol_ok(PHASE14_BASE):
            phase14.append(s)

    # Newest climb phase leads once unlocked.
    state["queue"] = phase14 + phase13 + phase12 + front + sweeps + pending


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
    """If job failed, note it in tokyo-launch.log; always delete launcher.out and launcher.pid."""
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


def cleanup_finished_launcher_outs() -> list[str]:
    """Delete launcher.out/.pid when the process is gone (finished or crashed)."""
    running = running_settings()
    settings: set[str] = set()
    for path in RESULTS.glob("*.launcher.out"):
        settings.add(path.name[: -len(".launcher.out")])
    for path in RESULTS.glob("*.launcher.pid"):
        settings.add(path.name[: -len(".launcher.pid")])
    deleted: list[str] = []
    for setting in sorted(settings):
        if setting in running:
            continue
        if _launcher_pid_alive(setting):
            # Pid file still points at a live process — leave alone.
            continue
        status, _report = _read_run_status(setting)
        out = launcher_out_path(setting)
        pid_path = launcher_pid_path(setting)
        # Finished runs (run.json present) or orphan artifacts after a dead process.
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
    """Foreground wrapper: run run_all, then delete launcher.out/.pid (log failures first)."""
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
        "--reprepare",
        # Tokyo climb: keep best.pt only when Acc@1/Acc@5/NDCG@5 beats climb_history.
        "--keep-ckpt-on-breakthrough",
    ]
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
        # Always drop out/pid, including exceptions after the child exits.
        finalize_launcher_out(setting, gpu, exit_code=code)
    return code


def launch(setting: str, gpu: int) -> int:
    """Spawn run_one wrapper in its own session; it deletes launcher.out/.pid on exit."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    log(f"LAUNCH tokyo/{setting} gpu={gpu}")
    proc = subprocess.Popen(
        [PYTHON, str(Path(__file__).resolve()), "--run-one", setting, str(gpu)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    # Wrapper pid; run_one overwrites with the inner run_all pid once started.
    launcher_pid_path(setting).write_text(str(proc.pid) + "\n", encoding="utf-8")
    return proc.pid


def fill_once(state: dict) -> None:
    ensure_queue(state)
    deleted = cleanup_finished_launcher_outs()
    if deleted:
        log(f"deleted finished launcher.out/pid: {', '.join(deleted)}")
    running = running_settings()
    counts = gpu_job_counts()
    log(f"seats {counts} running={sorted(running)}")
    # Remove finished protocol-ok heads from queue.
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
            # next pending not running
            nxt = None
            for s in state["queue"]:
                if s in running:
                    continue
                if protocol_ok(s):
                    continue
                if not setting_yaml(s).is_file():
                    continue
                nxt = s
                break
            if nxt is None:
                ensure_queue(state)
                nxt = next((s for s in state["queue"] if s not in running and not protocol_ok(s)), None)
            if nxt is None:
                return
            pid = launch(nxt, g)
            state.setdefault("launched", []).append(
                {"setting": nxt, "gpu": g, "pid": pid, "at": tokyo_now()}
            )
            # Defer removing until protocol_ok; keep in queue but mark running via ps.
            running[nxt] = g
            counts[g] = counts.get(g, 0) + 1
            time.sleep(2)  # let seat file appear


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "--run-one":
        if len(args) != 3:
            print("usage: tokyo_queue_scheduler.py --run-one SETTING GPU", file=sys.stderr)
            return 2
        setting = args[1]
        gpu = int(args[2])
        os.chdir(ROOT)
        return run_one(setting, gpu)

    os.chdir(ROOT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    SCHED.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
    log(f"scheduler start root={ROOT} max_per_gpu={MAX_SURD_JOBS_PER_GPU} pid={os.getpid()}")
    state = load_state()
    # Drop sticky / queued names already finished in climb_history (or run.json).
    dropped = [s for s in (state.get("queue") or []) if isinstance(s, str) and protocol_ok(s)]
    if dropped:
        for s in dropped:
            state.setdefault("done", []).append(
                {"setting": s, "at": tokyo_now(), "reason": "protocol_ok_or_history"}
            )
        state["queue"] = [s for s in (state.get("queue") or []) if isinstance(s, str) and s not in set(dropped)]
        log(f"dropped {len(dropped)} already-ok queue heads (run.json or climb_history)")
    # Merge seed / priority / (locked) sweep names that are not yet done.
    have = set(s for s in (state.get("queue") or []) if isinstance(s, str))
    for s in list(SEED_QUEUE) + list(PRIORITY_QUEUE) + list(BEST_COMBO_SWEEPS):
        if s not in have and not protocol_ok(s) and setting_yaml(s).is_file():
            # Sweeps stay out of the live queue until best-combo unlocks them in ensure_queue.
            if s in BEST_COMBO_SWEEPS and not protocol_ok(BEST_COMBO_BASE):
                continue
            state.setdefault("queue", []).append(s)
            have.add(s)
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
