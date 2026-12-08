#!/usr/bin/env python3
"""Keep every GPU at MAX_SURD_JOBS_PER_GPU Beijing SURD jobs from a persistent queue.

Tokyo-informed overnight climb: lead = tokyo-transfer (Tokyo p14-l02d10-batch160 stack),
then short lever sweeps unlock after the lead is protocol=sthgcn ok.

Shares the global /tmp/surd_poi_gpu_slots cap with the Tokyo scheduler (≤3/GPU, 12 total).
Does not kill other-city jobs. Stop with: touch results/beijing/QUEUE_STOP
"""

from __future__ import annotations

import csv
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
GPUS = (0, 1, 2, 3)
POLL_SEC = 15
_CLIMB_OK_CACHE: set[str] | None = None
_CLIMB_OK_MTIME: float | None = None

LEAD = "tokyo-transfer"
# Dual-protocol climb leads (updated dynamically from climb_history via autogen).
TRAIN_LEAD = "tt-l015-b96-ig-catcat-l01"
CAUSAL_LEAD = "tt-l015-b96-ig-catcat-l01-causal-all-unified"
# Soft stop for tonight's climb (Asia/Tokyo). Touch QUEUE_STOP to halt immediately.
CLIMB_UNTIL_HOUR_JST = 21

# Seed queue after leads clear. Autogen (bjt-/bjc-) extends from CURRENT best per group.
PRIORITY_CLIMB = [
    # Paired 3-seed comparison (identical seeds) before more climb overlays.
    "tt-l015-b96-ig-catcat-l01-seed1",
    "tt-l015-b96-ig-catcat-l01-causal-all-unified-seed1",
    "tt-l015-b96-ig-catcat-l01-seed2",
    "tt-l015-b96-ig-catcat-l01-causal-all-unified-seed2",
    "tt-l015-b96-ig-catcat-l01-seed3",
    "tt-l015-b96-ig-catcat-l01-causal-all-unified-seed3",
    # Cheap P-C / P-C-T proxies from existing embed+how machinery.
    "tt-l015-b96-ig-catcat-l01-pc-synergy",
    "tt-l015-b96-ig-catcat-l01-pc-how",
    TRAIN_LEAD,
    "tt-l015-b96-ig-catcat-l01-timepop",
    CAUSAL_LEAD,
    "tt-l015-b96-ig-catcat-l01-causal-all-unified-timepop",
]

# Ordered after lead clears. Prioritized by Tokyo observed gains (batch / λ / distance / lr),
# then secondary session, then seeds. Skip Tokyo flats/hurts (catcat, embed, mh-norm, testctx,
# wd, dropout) — those yamls are intentionally not in this queue.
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


def protocol_ok(setting: str) -> bool:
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


def _drop_mismatched_causal(pending: list[str]) -> list[str]:
    """Drop legacy mismatched causal_all variants; keep unified (+timepop) and bjc-* autogen."""
    keep = []
    for s in pending:
        if "causal-all" not in s and not s.startswith("bjc-"):
            keep.append(s)
            continue
        if s.startswith("bjc-") or "unified" in s:
            keep.append(s)
            continue
        # Drop first-wave include/strict/apply/sanity (superseded by unified strict rule).
        continue
    return keep


def climb_past_cutoff() -> bool:
    from datetime import datetime

    now = datetime.now(TOKYO)
    return now.hour >= CLIMB_UNTIL_HOUR_JST


def ensure_queue(state: dict) -> None:
    pending = [s for s in (state.get("queue") or []) if isinstance(s, str)]
    pending = _drop_mismatched_causal(pending)
    front: list[str] = []
    sweeps: list[str] = []
    climb: list[str] = []

    # Priority: dual-protocol climb seeds first.
    for s in PRIORITY_CLIMB:
        if not setting_yaml(s).is_file() or protocol_ok(s):
            continue
        if s in pending:
            pending.remove(s)
        if s not in front:
            front.append(s)

    # Disk pickup: autogen overlays bjt-* (train) / bjc-* (causal_all).
    for path in sorted((ROOT / "configs" / CITY).glob("bj[tc]-*.yaml")):
        s = path.stem
        if protocol_ok(s) or s in front or s in climb or s in pending:
            continue
        climb.append(s)

    # Autogen when residual climb queue is thin (until 21:00 JST or STOP_AUTOGEN).
    stop_autogen = (RESULTS / "STOP_AUTOGEN").is_file() or os.environ.get("BEIJING_STOP_AUTOGEN") == "1"
    remaining_climb = [s for s in front + climb + pending if not protocol_ok(s) and setting_yaml(s).is_file()]
    if climb_past_cutoff():
        if not state.get("_climb_cutoff_logged"):
            log(f"climb cutoff {CLIMB_UNTIL_HOUR_JST}:00 JST reached; not expanding autogen")
            state["_climb_cutoff_logged"] = True
    elif stop_autogen:
        if not state.get("_autogen_stopped_logged"):
            log("STOP_AUTOGEN set; not expanding Beijing climb autogen")
            state["_autogen_stopped_logged"] = True
    elif len(remaining_climb) < 10:
        try:
            from scripts.beijing_climb_autogen import generate_batch  # noqa: WPS433

            created = []
            for group in ("train", "causal_all"):
                created.extend(generate_batch(group, max_new=12))
            for s in created:
                if s not in climb and s not in pending and setting_yaml(s).is_file() and not protocol_ok(s):
                    climb.append(s)
            if created:
                log(f"beijing autogen created {len(created)}: {', '.join(created[:8])}...")
                state["_beijing_autogen_batches"] = int(state.get("_beijing_autogen_batches") or 0) + 1
        except Exception as exc:  # noqa: BLE001
            log(f"beijing autogen skipped: {exc!r}")

    if setting_yaml(LEAD).is_file() and not protocol_ok(LEAD):
        if LEAD in pending:
            pending.remove(LEAD)
        if LEAD not in front:
            front.insert(0, LEAD)

    if protocol_ok(LEAD):
        for s in SWEEPS:
            if not setting_yaml(s).is_file() or protocol_ok(s):
                continue
            if s in pending:
                pending.remove(s)
            if s not in front and s not in sweeps and s not in climb:
                sweeps.append(s)
        if sweeps and not state.get("_sweeps_logged"):
            log(f"{LEAD} ok; unlocking {len(sweeps)} Tokyo-transfer lever sweeps")
            state["_sweeps_logged"] = True

    # Drop already-ok leftovers and mismatched causal variants.
    pending = _drop_mismatched_causal(
        [s for s in pending if not protocol_ok(s) and setting_yaml(s).is_file()]
    )
    # Climb overlays lead; keep legacy sweeps behind.
    state["queue"] = front + climb + sweeps + pending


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
        "--reprepare",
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
        finalize_launcher_out(setting, gpu, exit_code=code)
    return code


def launch(setting: str, gpu: int) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    log(f"LAUNCH beijing/{setting} gpu={gpu}")
    proc = subprocess.Popen(
        [PYTHON, str(Path(__file__).resolve()), "--run-one", setting, str(gpu)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    launcher_pid_path(setting).write_text(str(proc.pid) + "\n", encoding="utf-8")
    return proc.pid


def fill_once(state: dict) -> None:
    ensure_queue(state)
    deleted = cleanup_finished_launcher_outs()
    if deleted:
        log(f"deleted finished launcher.out/pid: {', '.join(deleted)}")
    running = running_settings()
    counts = gpu_job_counts()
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
            nxt = None
            for s in state["queue"]:
                if s in running or protocol_ok(s) or not setting_yaml(s).is_file():
                    continue
                nxt = s
                break
            if nxt is None:
                ensure_queue(state)
                nxt = next(
                    (s for s in state["queue"] if s not in running and not protocol_ok(s)),
                    None,
                )
            if nxt is None:
                return
            pid = launch(nxt, g)
            state.setdefault("launched", []).append(
                {"setting": nxt, "gpu": g, "pid": pid, "at": tokyo_now()}
            )
            running[nxt] = g
            counts[g] = counts.get(g, 0) + 1
            time.sleep(2)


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
        if climb_past_cutoff() and not state.get("_climb_exit_logged"):
            log(f"past {CLIMB_UNTIL_HOUR_JST}:00 JST; continuing to drain queue but no new autogen")
            state["_climb_exit_logged"] = True
            save_state(state)
        try:
            HEARTBEAT.write_text(tokyo_now() + "\n", encoding="utf-8")
            fill_once(state)
            save_state(state)
        except Exception as exc:  # noqa: BLE001
            log(f"scheduler error: {exc!r}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    raise SystemExit(main())
