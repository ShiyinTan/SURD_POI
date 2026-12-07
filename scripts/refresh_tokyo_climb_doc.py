#!/usr/bin/env python3
"""Refresh tokyo-climb-results.md from climb_history.csv.

Relative vs STHGCN target (user reporting rule, 2026-12-07):
  pct = (ours / STHGCN - 1) * 100
  STHGCN Acc@1/Acc@5/NDCG@5 = 0.250 / 0.432 / 0.350
Absolute deltas (ours - target) are kept alongside.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

JST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "tokyo"
OUT = ROOT / "results" / "tokyo-climb-results.md"
TARGET = {"acc1": 0.250, "acc5": 0.432, "ndcg5": 0.350}


def f(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:
        return None


def fmt(x, n=4):
    return "—" if x is None else f"{x:.{n}f}"


def fmt_pct(x, n=2):
    """Format relative percent, e.g. +4.00 / -1.25."""
    if x is None:
        return "—"
    return f"{x:+.{n}f}"


def rel_pct(ours: float | None, target: float) -> float | None:
    if ours is None or target == 0:
        return None
    return (ours / target - 1.0) * 100.0


def main() -> None:
    now = datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
    by: dict[str, dict] = {}
    hist = RESULTS / "climb_history.csv"
    with hist.open() as fh:
        for row in csv.DictReader(fh):
            s = row.get("setting")
            if not s:
                continue
            acc1 = f(row.get("test_acc@1"))
            if acc1 is None:
                continue
            acc5 = f(row.get("test_acc@5"))
            ndcg5 = f(row.get("test_ndcg@5"))
            mrr = f(row.get("test_mrr"))
            rec = {
                "setting": s,
                "protocol": row.get("protocol") or "",
                "acc1": acc1,
                "acc5": acc5,
                "ndcg5": ndcg5,
                "mrr": mrr,
                "best_epoch": row.get("best_epoch"),
                "timestamp": row.get("timestamp"),
                "d_acc1": acc1 - TARGET["acc1"],
                "d_acc5": None if acc5 is None else acc5 - TARGET["acc5"],
                "d_ndcg5": None if ndcg5 is None else ndcg5 - TARGET["ndcg5"],
                "p_acc1": rel_pct(acc1, TARGET["acc1"]),
                "p_acc5": rel_pct(acc5, TARGET["acc5"]),
                "p_ndcg5": rel_pct(ndcg5, TARGET["ndcg5"]),
                "full": (
                    acc1 >= TARGET["acc1"]
                    and acc5 is not None
                    and acc5 >= TARGET["acc5"]
                    and ndcg5 is not None
                    and ndcg5 >= TARGET["ndcg5"]
                ),
            }
            prev = by.get(s)
            if prev is None or (rec["timestamp"] or "") >= (prev["timestamp"] or ""):
                by[s] = rec
    rows = list(by.values())

    def family(name: str) -> str:
        if name.startswith("p14-") or name.startswith("p14x-"):
            return "Phase14"
        if name.startswith("ffn256-") or name == "best128-ffn-256":
            return "Phase13"
        if name.startswith("best128-") or name == "best-combo-batch-128":
            return "Phase12"
        if name.startswith("best-combo") or name in ("all-early", "all-early-batch-128"):
            return "best-combo / Phase11"
        if name.startswith("all-early"):
            return "all-early family"
        return "other"

    for r in rows:
        r["family"] = family(r["setting"])

    def top_n(key: str, n: int):
        return sorted([r for r in rows if r.get(key) is not None], key=lambda x: -x[key])[:n]

    top_acc1 = top_n("acc1", 15)
    top_acc5 = top_n("acc5", 5)
    top_ndcg = top_n("ndcg5", 5)
    fulls = sorted(
        [r for r in rows if r["full"]],
        key=lambda x: (-x["acc1"], -x["acc5"], -x["ndcg5"]),
    )

    def table(rs):
        lines = [
            "| setting | protocol | Acc@1 | Acc@5 | NDCG@5 | MRR | best_ep | ΔAcc@1 | ΔAcc@5 | ΔNDCG@5 | %Acc@1 | %Acc@5 | %NDCG@5 | FULL |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for r in rs:
            lines.append(
                f"| {r['setting']} | {r['protocol'] or '—'} | {fmt(r['acc1'])} | {fmt(r['acc5'])} | "
                f"{fmt(r['ndcg5'])} | {fmt(r['mrr'])} | {r['best_epoch'] or '—'} | "
                f"{fmt(r['d_acc1'])} | {fmt(r['d_acc5'])} | {fmt(r['d_ndcg5'])} | "
                f"{fmt_pct(r['p_acc1'])} | {fmt_pct(r['p_acc5'])} | {fmt_pct(r['p_ndcg5'])} | "
                f"{'YES' if r['full'] else 'no'} |"
            )
        return "\n".join(lines)

    md = [
        "# Tokyo SURD climb results (STHGCN protocol)",
        "",
        f"_Updated: {now}. Source: `results/tokyo/climb_history.csv`. Not pushed to git._",
        "",
        "## Targets",
        "",
        "STHGCN Tokyo fair-protocol targets: **Acc@1 ≥ 0.250**, **Acc@5 ≥ 0.432**, **NDCG@5 ≥ 0.350**.",
        "",
        "Relative columns: **%Metric = (ours / STHGCN − 1) × 100** (negative = below target). Absolute **Δ** = ours − target.",
        "",
        "## Current lead / climb bases",
        "",
        "| role | setting | Acc@1 | Acc@5 | NDCG@5 | MRR | %Acc@1 | %Acc@5 | %NDCG@5 | FULL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for role, s in [
        ("Phase12 base", "best-combo-batch-128"),
        ("Phase13 base", "best128-ffn-256"),
        ("Phase14 lead", "ffn256-lambda-0.2"),
        ("basin", "ffn256-distance-km-10"),
        ("basin", "ffn256-ffn-384"),
        ("basin", "best128-session"),
        ("basin", "best128-attention-8"),
        ("live best", "p14-l02d10-batch160"),
    ]:
        r = by.get(s)
        if not r:
            md.append(f"| {role} | {s} | — | — | — | — | — | — | — | — |")
            continue
        md.append(
            f"| {role} | {s} | {fmt(r['acc1'])} | {fmt(r['acc5'])} | {fmt(r['ndcg5'])} | {fmt(r['mrr'])} | "
            f"{fmt_pct(r['p_acc1'])} | {fmt_pct(r['p_acc5'])} | {fmt_pct(r['p_ndcg5'])} | "
            f"{'YES' if r['full'] else 'no'} |"
        )
    md += [
        "",
        "## Stage evolution & conclusions",
        "",
        "- Phase12 batch-128 → Phase13 ffn-256 FULL → Phase14 overlays/seeds/dropout-wd/autogen through 2026-12-08 evening JST.",
        "- Combos rarely beat good singles; λ / distance / FFN width / session / attn heads are the active basins.",
        "- Not climbed: LR warmup, label smoothing, epoch/patience, fusion redesigns.",
        "",
        f"## STHGCN FULL clears (n={len(fulls)})",
        "",
        table(fulls),
        "",
        "## Global tops",
        "",
        "### Top 15 Acc@1",
        table(top_acc1),
        "",
        "### Top 5 Acc@5",
        table(top_acc5),
        "",
        "### Top 5 NDCG@5",
        table(top_ndcg),
        "",
    ]
    for fam in [
        "Phase14",
        "Phase13",
        "Phase12",
        "best-combo / Phase11",
        "all-early family",
        "other",
    ]:
        rs = sorted(
            [r for r in rows if r["family"] == fam],
            key=lambda x: (-(x["acc1"] or -1), -(x["acc5"] or -1)),
        )
        if not rs:
            continue
        md += [f"## {fam} (n={len(rs)})", "", table(rs), ""]
    md += [
        "## Inventory",
        "",
        f"- Unique settings with metrics: **{len(rows)}**",
        f"- FULL clears: **{len(fulls)}**",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(md))

    keep = {
        "best-combo",
        "best-combo-batch-128",
        "best128-ffn-256",
        "ffn256-lambda-0.2",
        "ffn256-distance-km-10",
        "ffn256-ffn-384",
        "best128-session",
        "best128-attention-8",
        "best128-lambda-0.2",
        "p14-l02d10-batch160",
    }
    for lst in (top_acc1, top_acc5, top_ndcg, fulls):
        for r in lst:
            keep.add(r["setting"])
    (RESULTS / "_cleanup_keep.json").write_text(
        json.dumps(
            {
                "generated_at": now,
                "keep": sorted(keep),
                "fulls": [r["setting"] for r in fulls],
            },
            indent=2,
        )
        + "\n"
    )
    print("REFRESH_OK", now, "rows", len(rows), "fulls", len(fulls), "out", OUT)


if __name__ == "__main__":
    main()
