#!/usr/bin/env python3
"""Run multiple Beijing settings in one process (one GPU seat).

Seed-only overlays after the first setting skip --reprepare when prepared exists
on a donor base (same signals/geometry, different seed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
PY = sys.executable
RESULTS = ROOT / "results" / "beijing"
CFG = ROOT / "configs" / "beijing"


def _parse_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw or raw.startswith("-"):
            continue
        k, _, v = raw.partition(":")
        out[k.strip()] = v.strip()
    return out


def _seed_only_pair(a: str, b: str) -> bool:
    ka, kb = _parse_kv(CFG / f"{a}.yaml"), _parse_kv(CFG / f"{b}.yaml")
    if not ka or not kb:
        return False
    fa = {k: v for k, v in ka.items() if k != "seed"}
    fb = {k: v for k, v in kb.items() if k != "seed"}
    return fa == fb


def strip_after(setting: str) -> None:
    """Archive metrics to climb_history.csv, then delete the whole setting dir."""
    try:
        from scripts.beijing_queue_scheduler import archive_and_delete_setting

        removed = archive_and_delete_setting(setting)
        if removed:
            print(f"[batch] archived+deleted {setting}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[batch] archive/delete skipped {setting}: {exc!r}", flush=True)


def _sched_start(setting: str, gpu: int, setting_pid: int) -> None:
    try:
        from scripts import beijing_schedule_log as schedule_log

        schedule_log.mark_started(
            setting,
            gpu=gpu,
            path=RESULTS / "schedule_log.csv",
            config_dir=CFG,
            setting_pid=setting_pid,
            schedule_pid=os.getpid(),  # batch worker; train pid is setting_pid
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[batch] schedule_log start skipped {setting}: {exc!r}", flush=True)


def _sched_end(setting: str, gpu: int, code: int, setting_pid: int | None = None) -> None:
    try:
        from scripts import beijing_schedule_log as schedule_log

        status = schedule_log.STATUS_DONE if code == 0 else schedule_log.STATUS_FAILED
        rj = RESULTS / setting / "run.json"
        if rj.is_file():
            try:
                report = json.loads(rj.read_text(encoding="utf-8"))
                if report.get("status") == "ok":
                    status = schedule_log.STATUS_DONE
                elif report.get("status") == "error":
                    status = schedule_log.STATUS_FAILED
            except (OSError, json.JSONDecodeError):
                pass
        schedule_log.mark_ended(
            setting,
            status=status,
            path=RESULTS / "schedule_log.csv",
            gpu=gpu,
            setting_pid=setting_pid,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[batch] schedule_log end skipped {setting}: {exc!r}", flush=True)


def run_setting(setting: str, gpu: int, reprepare: bool) -> int:
    cmd = [
        PY,
        str(ROOT / "scripts" / "run_all.py"),
        "--cities",
        "beijing",
        "--setting",
        setting,
        "--gpus",
        str(gpu),
        "--keep-ckpt-on-breakthrough",
    ]
    if reprepare:
        cmd.append("--reprepare")
    print(f"[batch] RUN {setting} gpu={gpu} reprepare={reprepare}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env={**os.environ, "PYTHONUNBUFFERED": "1"})
    _sched_start(setting, gpu, setting_pid=proc.pid)
    code = proc.wait()
    _sched_end(setting, gpu, code, setting_pid=proc.pid)
    return code


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--settings", required=True, help="comma-separated settings")
    args = ap.parse_args()
    settings = [s.strip() for s in args.settings.split(",") if s.strip()]
    if not settings:
        return 2
    codes = []
    first = settings[0]
    # Always reprepare first unless prepared already ready and not forced.
    from scripts.run_all import prepared_ready

    prep0 = RESULTS / first / "prepared"
    reprep0 = not prepared_ready(prep0)
    codes.append(run_setting(first, args.gpu, reprepare=reprep0))
    for s in settings[1:]:
        # If seed-only vs first and first prepared exists, copy prepared symlink/reuse by skipping reprepare
        # after copying donor prepared into this setting dir when missing.
        donor_prep = RESULTS / first / "prepared"
        dest = RESULTS / s
        dest.mkdir(parents=True, exist_ok=True)
        dest_prep = dest / "prepared"
        reprep = True
        if _seed_only_pair(first, s) and prepared_ready(donor_prep):
            if not prepared_ready(dest_prep):
                # hardlink/copy tree is heavy; use run_all without reprepare after cloning config into donor?
                # Simplest reliable path: point prepared via symlink to donor prepared (read-only reuse).
                if dest_prep.exists() or dest_prep.is_symlink():
                    if dest_prep.is_symlink():
                        dest_prep.unlink()
                    else:
                        # leave existing partial
                        pass
                if not dest_prep.exists():
                    os.symlink(donor_prep.resolve(), dest_prep)
            reprep = False
        codes.append(run_setting(s, args.gpu, reprepare=reprep))
    # Strip only after the whole batch finishes so donor prepared stays for siblings.
    for s in settings:
        strip_after(s)
    # nonzero if any failed
    return 0 if all(c == 0 for c in codes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
