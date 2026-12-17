#!/usr/bin/env python3
"""Write Chinese per-wave climb summaries under results/scheduler/t625/docs/.

Usage:
  python scripts/t625_write_wave_summary.py            # all finished waves + interim
  python scripts/t625_write_wave_summary.py --wave w2  # one wave
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHED = ROOT / "results" / "scheduler" / "t625"
OUT_DIR = SCHED / "docs"
TOKYO = timezone(timedelta(hours=9))
REFS = {"beijing": (0.453, 0.640, 0.552), "tokyo": (0.250, 0.432, 0.350)}


def wave_of(setting: str) -> str:
    if "-t625w4-" in setting or setting.startswith(("tokyo-t625w4", "beijing-t625w4")):
        return "w4"
    if "-t625w3-" in setting:
        return "w3"
    if "-t625w2-" in setting:
        return "w2"
    if "-t625q-" in setting:
        return "w1"
    if "-t625-" in setting:
        return "seed"
    return "other"


def collect() -> list[dict]:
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
            rows.append(
                {
                    "city": city,
                    "setting": p.parent.name,
                    "wave": wave_of(p.parent.name),
                    "a1": float(a1),
                    "a5": float(a5) if a5 is not None else float("nan"),
                    "n5": float(n5) if n5 is not None else float("nan"),
                    "vs1": 100 * (float(a1) / ra - 1),
                    "vs5": 100 * (float(a5) / rb - 1) if a5 is not None else float("nan"),
                    "vsN": 100 * (float(n5) / rc - 1) if n5 is not None else float("nan"),
                }
            )
    return rows


def lever_notes(wave: str, rows: list[dict]) -> list[str]:
    """Heuristic notes from setting names vs Acc@1 rank."""
    notes: list[str] = []
    by_city = defaultdict(list)
    for r in rows:
        by_city[r["city"]].append(r)
    for city, sub in by_city.items():
        sub = sorted(sub, key=lambda r: r["a1"], reverse=True)
        if not sub:
            continue
        top = sub[:5]
        names = " ".join(r["setting"] for r in top)
        good, weak = [], []
        for key, label in [
            ("listhard", "listnet_hard"),
            ("-lh-", "listnet_hard"),
            ("stay", "stay residual"),
            ("lrwd", "lr+wd"),
            ("k20", "rrf_k=20"),
            ("dist7", "dist7"),
            ("neg256", "neg256"),
            ("bs128", "batch128"),
            ("wd", "weight_decay"),
            ("mh", "multihop"),
            ("temp", "logit_temp"),
            ("drop", "dropout"),
        ]:
            hit = [r for r in sub if key in r["setting"]]
            if not hit:
                continue
            best_hit = max(hit, key=lambda r: r["a1"])
            # compare to city median
            med = sorted(r["a1"] for r in sub)[len(sub) // 2]
            if best_hit["a1"] >= med and best_hit in top[:3] or best_hit["a1"] == sub[0]["a1"]:
                good.append(f"{label}（{city} best {best_hit['a1']:.4f}）")
            elif best_hit["a1"] < med:
                weak.append(f"{label}（{city} 未进前列）")
        if good:
            notes.append(f"- **{city} 偏有效**：{', '.join(dict.fromkeys(good))}")
        if weak:
            notes.append(f"- **{city} 偏无效/弱**：{', '.join(dict.fromkeys(weak))}")
        notes.append(f"- {city} Top 命名线索：`{names[:180]}`")
    if wave == "w1":
        notes.insert(0, "- Wave1（t625q）在 seed 基座上扫开关/轻量超参。")
    elif wave == "w2":
        notes.insert(0, "- Wave2 在 Wave1 优胜组合上叠 listhard / stay / k20 / lrwd 等。")
    elif wave == "w3":
        notes.insert(0, "- Wave3 打开 multihop / 额外信号类开关。")
    elif wave == "w4":
        notes.insert(0, "- Wave4 在当前 best 基座上做 lr/wd/batch/温度/dropout/neg/k/epochs 网格。")
    return notes


def render_wave(wave: str, rows: list[dict], complete: bool) -> str:
    stamp = datetime.now(TOKYO).strftime("%Y-%m-%d %H:%M JST")
    title = {
        "seed": "Seed 基座",
        "w1": "Wave1（t625q 策略队列）",
        "w2": "Wave2（listhard/stay 叠层）",
        "w3": "Wave3（multihop / 信号）",
        "w4": "Wave4（超参 sweep）",
    }.get(wave, wave)
    status = "已完结" if complete else "进行中（已完结子集）"
    lines = [
        f"# t625 {title} 效果摘要（{status}）",
        "",
        f"生成时间：{stamp}",
        "",
        "STHGCN 对照：Beijing 0.453 / 0.640 / 0.552；Tokyo 0.250 / 0.432 / 0.350。",
        "percent above = 100×(ours/STHGCN−1)。负值表示仍低于 STHGCN。",
        "",
    ]
    for city in ("beijing", "tokyo"):
        sub = [r for r in rows if r["city"] == city and r["wave"] == wave]
        sub.sort(key=lambda r: r["a1"], reverse=True)
        lines.append(f"## {city.capitalize()}（n={len(sub)}）")
        lines.append("")
        if not sub:
            lines.append("（尚无 ok run）")
            lines.append("")
            continue
        lines.append("| setting | Acc@1/@5/NDCG@5 | vs STHGCN % |")
        lines.append("|---------|-----------------|-------------|")
        for r in sub[:12]:
            lines.append(
                f"| `{r['setting']}` | {r['a1']:.4f}/{r['a5']:.4f}/{r['n5']:.4f} | "
                f"{r['vs1']:+.1f}/{r['vs5']:+.1f}/{r['vsN']:+.1f} |"
            )
        best = sub[0]
        beat = best["a1"] >= REFS[city][0] and best["a5"] >= REFS[city][1] and best["n5"] >= REFS[city][2]
        lines.append("")
        lines.append(
            f"**Best Acc@1:** `{best['setting']}` "
            f"{best['a1']:.4f}/{best['a5']:.4f}/{best['n5']:.4f} "
            f"（{best['vs1']:+.1f}% / {best['vs5']:+.1f}% / {best['vsN']:+.1f}%）"
            + (" — 三项均≥STHGCN" if beat else " — 尚未三项全超")
        )
        lines.append("")
    lines.append("## 开关 / 超参印象")
    lines.append("")
    lines.extend(lever_notes(wave, [r for r in rows if r["wave"] == wave]) or ["- （样本不足）"])
    lines.append("")
    return "\n".join(lines) + "\n"


def queue_wave_complete(wave: str) -> bool:
    q = SCHED / "queue.jsonl"
    if not q.exists():
        return False
    any_entry = False
    for line in q.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if wave_of(e["setting"]) != wave:
            continue
        any_entry = True
        run = ROOT / "results" / e["city"] / e["setting"] / "run.json"
        if not run.exists():
            return False
        try:
            if json.loads(run.read_text(encoding="utf-8")).get("status") != "ok":
                return False
        except Exception:
            return False
    return any_entry


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave", choices=["seed", "w1", "w2", "w3", "w4"], default=None)
    args = ap.parse_args()
    rows = collect()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    waves = [args.wave] if args.wave else ["seed", "w1", "w2", "w3", "w4"]
    written = []
    for w in waves:
        sub = [r for r in rows if r["wave"] == w]
        if not sub and w not in ("w1", "w2"):
            continue
        complete = queue_wave_complete(w) if w.startswith("w") else True
        # always write if we have rows, or wave requested
        if not sub and not args.wave:
            continue
        text = render_wave(w, rows, complete=complete)
        path = OUT_DIR / f"t625-{w}-summary-zh.md"
        path.write_text(text, encoding="utf-8")
        written.append(str(path))
        print(f"wrote {path} complete={complete} n={len(sub)}")
    # combined board for finished + interim
    combo = [
        f"# t625 climb 分 wave 总览（{datetime.now(TOKYO).strftime('%Y-%m-%d %H:%M JST')}）",
        "",
        "详见同目录 `t625-w*-summary-zh.md`。",
        "",
    ]
    for w in ("seed", "w1", "w2", "w3", "w4"):
        sub = [r for r in rows if r["wave"] == w]
        if not sub:
            combo.append(f"- {w}: 尚无 ok")
            continue
        complete = queue_wave_complete(w) if w.startswith("w") else True
        combo.append(f"- {w}（{'完结' if complete else '进行中'}，n={len(sub)}）:")
        for city in ("beijing", "tokyo"):
            csub = sorted([r for r in sub if r["city"] == city], key=lambda r: r["a1"], reverse=True)
            if not csub:
                combo.append(f"  - {city}: —")
                continue
            b = csub[0]
            combo.append(
                f"  - {city} best `{b['setting']}` "
                f"{b['a1']:.4f}/{b['a5']:.4f}/{b['n5']:.4f} "
                f"（{b['vs1']:+.1f}%/{b['vs5']:+.1f}%/{b['vsN']:+.1f}%）"
            )
    board = OUT_DIR / "t625-waves-overview-zh.md"
    board.write_text("\n".join(combo) + "\n", encoding="utf-8")
    print(f"wrote {board}")
    print("WRITTEN", json.dumps(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
