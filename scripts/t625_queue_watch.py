#!/usr/bin/env python3
"""Auto-refill BJ/TKY climb on CUDA 0-3 (max 3 SURD jobs per GPU).

Reads results/scheduler/t625/queue.jsonl, materializes setting YAMLs from
base+overlay, launches via scripts/run_all.py, skips finished/running settings.
Stop: touch results/scheduler/t625/STOP

Optional push: set SURD_WAVE_NOTIFY_URL to an HTTP endpoint; on each newly
completed wave the watcher POSTs a small JSON payload (no secrets required).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCHED = ROOT / "results" / "scheduler" / "t625"
QUEUE = SCHED / "queue.jsonl"
STATE = SCHED / "watcher_state.json"
STOP = SCHED / "STOP"
LOG = ROOT / "logs" / "t625-queue-watch.log"
ALLOWED_GPUS = (0, 1, 2, 3)
MAX_PER_GPU = 3
# Soft VRAM floor (MiB) before launching another SURD job on a GPU.
MIN_FREE_MIB = int(os.environ.get("SURD_MIN_FREE_MIB", "2500"))
POLL_SEC = 45
TOKYO = timezone(timedelta(hours=9))
SEAT_ROOT = Path("/tmp/surd_poi_gpu_slots")
NOTIFY_URL = os.environ.get("SURD_WAVE_NOTIFY_URL", "").strip()

REFS = {
    "beijing": (0.453, 0.640, 0.552),
    "tokyo": (0.250, 0.432, 0.350),
}

WAVE_KEYS = ("w1", "w2", "w3", "w4")


def now() -> str:
    return datetime.now(TOKYO).isoformat(timespec="seconds")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_queue() -> list[dict]:
    if not QUEUE.exists():
        return []
    rows = []
    for line in QUEUE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append(json.loads(line))
    return rows


def setting_status(city: str, setting: str) -> str | None:
    run = ROOT / "results" / city / setting / "run.json"
    if not run.exists():
        return None
    try:
        return json.loads(run.read_text(encoding="utf-8")).get("status")
    except Exception:
        return None


def running_settings() -> set[tuple[str, str]]:
    out = subprocess.check_output(["bash", "-lc", "pgrep -af 'run_all.py' || true"], text=True)
    found: set[tuple[str, str]] = set()
    for line in out.splitlines():
        if "--setting" not in line and "--worker" not in line:
            continue
        city = setting = None
        parts = line.split()
        for i, p in enumerate(parts):
            if p == "--setting" and i + 1 < len(parts):
                setting = parts[i + 1]
            if p in ("--cities", "--city") and i + 1 < len(parts):
                city = parts[i + 1].split(",")[0]
            if p == "--config" and i + 1 < len(parts):
                # results/<city>/<setting>/config.yaml
                cfg = Path(parts[i + 1])
                if cfg.parent.name and cfg.parent.parent.name in {"beijing", "tokyo"}:
                    city = cfg.parent.parent.name
                    setting = cfg.parent.name
        if city and setting:
            found.add((city, setting))
    return found


def seat_count(gpu: int) -> int:
    d = SEAT_ROOT / f"gpu{gpu}"
    if not d.exists():
        return 0
    n = 0
    for p in d.iterdir():
        try:
            pid = int(p.name)
        except ValueError:
            continue
        if Path(f"/proc/{pid}").exists():
            n += 1
        else:
            try:
                p.unlink()
            except OSError:
                pass
    return n


def free_vram_mib() -> dict[int, int]:
    """Return free MiB per GPU index; empty dict on failure."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception:
        return {}
    free: dict[int, int] = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            free[int(parts[0])] = int(float(parts[1]))
        except ValueError:
            continue
    return free


def wave_of(setting: str) -> str | None:
    if "-t625w4-" in setting or setting.startswith(("tokyo-t625w4", "beijing-t625w4")):
        return "w4"
    if "-t625w3-" in setting:
        return "w3"
    if "-t625w2-" in setting:
        return "w2"
    if "-t625q-" in setting:
        return "w1"
    return None


def queue_wave_progress(queue: list[dict] | None = None) -> dict[str, dict]:
    """Per-wave done/pending counts for queue entries."""
    queue = queue if queue is not None else load_queue()
    prog = {w: {"done": 0, "pending": 0, "settings": []} for w in WAVE_KEYS}
    for entry in queue:
        w = wave_of(entry["setting"])
        if w is None:
            continue
        st = setting_status(entry["city"], entry["setting"])
        if st == "ok":
            prog[w]["done"] += 1
        else:
            prog[w]["pending"] += 1
            prog[w]["settings"].append(f"{entry['city']}/{entry['setting']}")
    return prog


def maybe_mark_waves_done(prog: dict[str, dict]) -> list[str]:
    """Write wave_done markers + optional webhook for newly completed waves."""
    newly: list[str] = []
    for w, info in prog.items():
        total = info["done"] + info["pending"]
        if total == 0 or info["pending"] > 0:
            continue
        marker = SCHED / f"wave_done_{w}.json"
        if marker.exists():
            continue
        payload = {
            "wave": w,
            "done": info["done"],
            "finished_at": now(),
            "note": "all queue entries for this wave have status=ok",
        }
        marker.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        newly.append(w)
        log(f"wave {w} complete; wrote {marker.name}")
        if NOTIFY_URL:
            try:
                req = urllib.request.Request(
                    NOTIFY_URL,
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    log(f"notify {w} -> {NOTIFY_URL} status={resp.status}")
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                log(f"notify failed {w}: {type(e).__name__}: {e}")
    return newly


def materialize(entry: dict) -> Path:
    city = entry["city"]
    setting = entry["setting"]
    base_name = entry["base"]
    overlay = entry.get("overlay") or {}
    base_path = ROOT / "configs" / city / f"{base_name}.yaml"
    if not base_path.exists():
        raise FileNotFoundError(base_path)
    cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    cfg.update(overlay)
    out = ROOT / "configs" / city / f"{setting}.yaml"
    header = (
        f"# {city}, setting {setting}.\n"
        f"# t625 auto-queue from base={base_name}; overlay keys={sorted(overlay)}; "
        f"note={entry.get('note','')}\n"
    )
    text = header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
    out.write_text(text, encoding="utf-8")
    return out


def launch(city: str, setting: str, gpu: int) -> int:
    if gpu not in ALLOWED_GPUS:
        raise RuntimeError(f"refusing gpu={gpu}")
    out = ROOT / "logs" / f"t625-{setting}.nohup.out"
    py = Path("/home/shiyintan/miniconda3/envs/tsmoe/bin/python")
    if not py.exists():
        py = Path(sys.executable)
    # Fully detach: do not wait on run_all seat admission.
    with out.open("a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            [str(py), "scripts/run_all.py", "--cities", city, "--setting", setting, "--gpus", str(gpu)],
            cwd=str(ROOT),
            stdout=logf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    log(f"launch city={city} setting={setting} gpu={gpu} launcher_pid={proc.pid} out={out.name}")
    return int(proc.pid)


def best_so_far() -> dict:
    best = {}
    for city, refs in REFS.items():
        ra, rb, rc = refs
        top = None
        hist = ROOT / "results" / city / "climb_history.csv"
        # prefer run.json under *-t625*
        for p in (ROOT / "results" / city).glob("*-t625*/run.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if d.get("status") != "ok":
                continue
            m = (d.get("test") or {}).get("metrics") or {}
            a1, a5, n5 = m.get("recall@1"), m.get("recall@5"), m.get("ndcg@5")
            if a1 is None:
                continue
            row = {
                "setting": p.parent.name,
                "a1": a1,
                "a5": a5,
                "n5": n5,
                "vs": (
                    100 * (a1 / ra - 1),
                    100 * (a5 / rb - 1) if a5 is not None else None,
                    100 * (n5 / rc - 1) if n5 is not None else None,
                ),
                "beat_sth": bool(a5 is not None and n5 is not None and a1 >= ra and a5 >= rb and n5 >= rc),
            }
            if top is None or a1 > top["a1"]:
                top = row
        best[city] = top
        _ = hist
    return best


def write_state(extra: dict | None = None) -> None:
    SCHED.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated": now(),
        "allowed_gpus": list(ALLOWED_GPUS),
        "max_per_gpu": MAX_PER_GPU,
        "seats": {str(g): seat_count(g) for g in ALLOWED_GPUS},
        "running": sorted(f"{c}/{s}" for c, s in running_settings()),
        "best_t625": best_so_far(),
    }
    if extra:
        payload.update(extra)
    STATE.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    # human-readable board
    board = SCHED / "board.md"
    lines = [
        f"# t625 auto climb board ({now()})",
        "",
        f"GPUs: {list(ALLOWED_GPUS)}. Max {MAX_PER_GPU}/GPU (min free {MIN_FREE_MIB} MiB).",
        "",
        "## Seats",
    ]
    free = free_vram_mib()
    for g in ALLOWED_GPUS:
        fr = free.get(g)
        fr_s = f", free≈{fr}MiB" if fr is not None else ""
        lines.append(f"- GPU{g}: {seat_count(g)}/{MAX_PER_GPU}{fr_s}")
    lines += ["", "## Running"]
    for c, s in sorted(running_settings()):
        lines.append(f"- `{c}/{s}`")
    lines += ["", "## Best t625 so far (vs STHGCN %)"]
    for city, row in best_so_far().items():
        if not row:
            lines.append(f"- {city}: (none ok yet)")
            continue
        vs = row["vs"]
        flag = " BEAT_STH" if row["beat_sth"] else ""
        lines.append(
            f"- {city}: `{row['setting']}` {row['a1']:.4f}/{row['a5']:.4f}/{row['n5']:.4f} "
            f"→ {vs[0]:+.1f}%/{vs[1]:+.1f}%/{vs[2]:+.1f}%{flag}"
        )
    board.write_text("\n".join(lines) + "\n", encoding="utf-8")


def next_entry(queue: list[dict], running: set[tuple[str, str]]) -> dict | None:
    for entry in queue:
        city, setting = entry["city"], entry["setting"]
        st = setting_status(city, setting)
        if st == "ok":
            continue
        if (city, setting) in running:
            continue
        # if failed previously, still allow retry once unless note says skip_fail
        if st not in (None, "ok") and entry.get("skip_if_failed"):
            continue
        # if result dir exists and running without seat (zombie), skip if process alive
        return entry
    return None


def fill_once() -> int:
    if STOP.exists():
        log("STOP present; not launching")
        return 0
    queue = load_queue()
    running = running_settings()
    launched = 0
    free = free_vram_mib()
    # Prefer emptier GPUs first so 1/2 fill when they have headroom.
    gpus = sorted(ALLOWED_GPUS, key=lambda g: (seat_count(g), -(free.get(g, 0))))
    for gpu in gpus:
        while seat_count(gpu) < MAX_PER_GPU:
            fr = free.get(gpu)
            if fr is not None and fr < MIN_FREE_MIB:
                log(f"skip gpu{gpu}: free={fr}MiB < {MIN_FREE_MIB}MiB")
                break
            entry = next_entry(queue, running)
            if entry is None:
                log(f"queue exhausted; gpu{gpu} seats={seat_count(gpu)}")
                write_state({"queue_left": 0})
                return launched
            city, setting = entry["city"], entry["setting"]
            # re-check status after materialize race
            if setting_status(city, setting) == "ok" or (city, setting) in running:
                # advance by marking skip via running set
                running.add((city, setting))
                continue
            materialize(entry)
            before = seat_count(gpu)
            launch(city, setting, gpu)
            running.add((city, setting))
            launched += 1
            # Wait until seat file appears (or timeout) so we do not double-fill.
            for _ in range(30):
                time.sleep(1)
                if seat_count(gpu) > before:
                    break
            else:
                log(f"warn seat not claimed yet gpu={gpu} setting={setting} before={before} now={seat_count(gpu)}")
            # refresh free estimate after launch
            free = free_vram_mib()
    return launched


def main() -> int:
    os.chdir(ROOT)
    SCHED.mkdir(parents=True, exist_ok=True)
    log(
        f"watcher start allowed={ALLOWED_GPUS} max={MAX_PER_GPU} "
        f"min_free_mib={MIN_FREE_MIB} notify={bool(NOTIFY_URL)} queue={QUEUE}"
    )
    # kill bandung refill if somehow back
    subprocess.run(["bash", "-lc", "pkill -f 'scripts/t606_refill_watch.sh' || true"], check=False)
    while True:
        if STOP.exists():
            log("STOP present; exiting")
            write_state({"stopped": True})
            return 0
        try:
            n = fill_once()
            prog = queue_wave_progress()
            newly = maybe_mark_waves_done(prog)
            write_state(
                {
                    "last_launched": n,
                    "queue_n": len(load_queue()),
                    "waves": {w: {"done": v["done"], "pending": v["pending"]} for w, v in prog.items()},
                    "newly_done_waves": newly,
                }
            )
        except Exception as e:
            log(f"ERROR {type(e).__name__}: {e}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    sys.exit(main())
