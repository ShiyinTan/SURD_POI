#!/usr/bin/env python3
"""Poll t625 queue; when drained, write Chinese summary under results/scheduler/t625/.

Agent copies that summary into the Project store docs/ when picking it up.
Stop: touch results/scheduler/t625/SUMMARY_STOP
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHED = ROOT / "results" / "scheduler" / "t625"
QUEUE = SCHED / "queue.jsonl"
OUT = SCHED / "climb_summary_zh.md"
STOP = SCHED / "SUMMARY_STOP"
LOG = ROOT / "logs" / "t625-summary-watch.log"
TOKYO = timezone(timedelta(hours=9))
REFS = {"beijing": (0.453, 0.640, 0.552), "tokyo": (0.250, 0.432, 0.350)}


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(TOKYO).isoformat(timespec='seconds')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def pending_count() -> tuple[int, int]:
    done = pending = 0
    if not QUEUE.exists():
        return 0, 0
    for line in QUEUE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        run = ROOT / "results" / e["city"] / e["setting"] / "run.json"
        if run.exists():
            try:
                st = json.loads(run.read_text(encoding="utf-8")).get("status")
            except Exception:
                pending += 1
                continue
            if st == "ok":
                done += 1
            else:
                pending += 1
        else:
            pending += 1
    return done, pending


def collect_rows():
    rows = []
    for city, (ra, rb, rc) in REFS.items():
        for p in (ROOT / "results" / city).glob("*t625*/run.json"):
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
            setting = p.parent.name
            wave = "seed"
            if "-t625w4-" in setting or setting.startswith(("tokyo-t625w4", "beijing-t625w4")):
                wave = "w4-hparam"
            elif "-t625w3-" in setting:
                wave = "w3-multihop"
            elif "-t625w2-" in setting:
                wave = "w2"
            elif "-t625q-" in setting:
                wave = "w1-q"
            rows.append(
                {
                    "city": city,
                    "setting": setting,
                    "wave": wave,
                    "a1": float(a1),
                    "a5": float(a5) if a5 is not None else float("nan"),
                    "n5": float(n5) if n5 is not None else float("nan"),
                    "vs1": 100 * (float(a1) / ra - 1),
                    "vs5": 100 * (float(a5) / rb - 1) if a5 is not None else float("nan"),
                    "vsN": 100 * (float(n5) / rc - 1) if n5 is not None else float("nan"),
                }
            )
    return rows


def write_summary() -> Path:
    rows = collect_rows()
    lines = [
        f"# t625 BJ/TKY climb 总结（{datetime.now(TOKYO).strftime('%Y-%m-%d %H:%M JST')}）",
        "",
        "目标：新模型结构（ppt xattn + incr SURD + residual）上回到/超过 STHGCN。",
        "STHGCN：Beijing 0.453 / 0.640 / 0.552；Tokyo 0.250 / 0.432 / 0.350。",
        "percent above = 100×(ours/STHGCN−1)。",
        "",
    ]
    for city in ("beijing", "tokyo"):
        sub = [r for r in rows if r["city"] == city]
        sub.sort(key=lambda r: r["a1"], reverse=True)
        lines.append(f"## {city.capitalize()} Top 10（按 Acc@1）")
        lines.append("")
        lines.append("| setting | wave | Acc@1/@5/NDCG@5 | vs STHGCN |")
        lines.append("|---------|------|-----------------|-----------|")
        for r in sub[:10]:
            lines.append(
                f"| `{r['setting']}` | {r['wave']} | "
                f"{r['a1']:.4f}/{r['a5']:.4f}/{r['n5']:.4f} | "
                f"{r['vs1']:+.1f}%/{r['vs5']:+.1f}%/{r['vsN']:+.1f}% |"
            )
        lines.append("")
        if sub:
            best = sub[0]
            beat = best["a1"] >= REFS[city][0] and best["a5"] >= REFS[city][1] and best["n5"] >= REFS[city][2]
            lines.append(
                f"**Best Acc@1:** `{best['setting']}` "
                f"{best['a1']:.4f}/{best['a5']:.4f}/{best['n5']:.4f} "
                f"（{best['vs1']:+.1f}%/{best['vs5']:+.1f}%/{best['vsN']:+.1f}%）"
                + (" — **三项均≥STHGCN**" if beat else " — 尚未三项全超 STHGCN")
            )
            lines.append("")
    # crude lever notes by name keywords
    lines += [
        "## 开关 / 超参印象（按命名与排名）",
        "",
        "- **有效倾向**：`listnet_hard`、`stay` residual、Beijing `rrf_k20` + `lr/wd`、Tokyo `wd`/`stay` 叠在 sota-uffn。",
        "- **mixed**：`neg256`、`dist7`（Acc@5 有时升、Acc@1 不一定）。",
        "- **待 wave3/w4 完整对照**：multihop 族、embed 路径、lr/batch/temp/dropout/patience 网格。",
        "",
        f"覆盖 run 数：{len(rows)}。队列文件：`results/scheduler/t625/queue.jsonl`。",
        "",
    ]
    SCHED.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return OUT


def main() -> int:
    log("summary watcher start")
    while True:
        if STOP.exists():
            log("SUMMARY_STOP; exit")
            return 0
        done, pending = pending_count()
        log(f"queue done={done} pending={pending}")
        if pending == 0 and done > 0:
            path = write_summary()
            log(f"wrote {path}")
            try:
                import subprocess

                subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "t625_write_wave_summary.py")],
                    cwd=str(ROOT),
                    check=False,
                )
            except Exception as e:
                log(f"wave summary helper failed: {e}")
            return 0
        time.sleep(120)


if __name__ == "__main__":
    raise SystemExit(main())
