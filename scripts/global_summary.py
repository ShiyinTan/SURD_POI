"""Recompute metrics from ranked IDs, including candidate misses and cold starts."""

import csv
import json
from pathlib import Path
import sys
import numpy as np


def recompute(y, top, expected):
    if top.shape[0] != len(y) or top.shape[1] < 5:
        raise ValueError("prediction length mismatch")
    ordered = np.sort(top[:, :5], axis=1)
    if np.any((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)):
        raise ValueError("repeated POI in top 5")
    rank = top[:, :5] == y[:, None]
    hits = rank.sum(0)
    m = dict(
        n=len(y),
        hits1=int(hits[0]),
        hits5=int(hits.sum()),
        acc1=float(hits[0] / len(y)),
        acc5=float(hits.sum() / len(y)),
        ndcg5=float(sum(hits / np.log2(np.arange(2, 7))) / len(y)),
    )
    for key in m:
        if not np.isclose(m[key], expected[key], rtol=0, atol=1e-12):
            raise ValueError("score mismatch: " + key)
    return m


def summarize(out):
    out = Path(out)
    rows = []
    for directory in sorted((out / "results").iterdir()):
        if not directory.is_dir():
            continue
        for part in ("validation", "test"):
            y = None
            for f in sorted(directory.glob(f"*_{part}.npz")):
                mode = f.stem[: -len(part) - 1]
                with np.load(f) as z:
                    if y is not None and not np.array_equal(y, z["y"]):
                        raise ValueError("unmatched targets")
                    y = z["y"]
                    r = json.loads(f.with_suffix(".json").read_text())
                    for model, expected in r.items():
                        p = z["top"] if mode == model else z["fixed"]
                        m = recompute(y, p, expected)
                        rows.append(
                            dict(
                                city=directory.name,
                                split=part,
                                history=mode,
                                model=model,
                                **m,
                                covered=int(z["covered"].sum()),
                                seen=int(z["seen"].sum()),
                            )
                        )
            if part != "test" or y is None:
                continue
            for f in sorted(directory.glob("online_*.npz")):
                with np.load(f) as z:
                    if not np.array_equal(y, z["y"]):
                        raise ValueError("online target mismatch")
                    m = recompute(y, z["top"], json.loads(f.with_suffix(".json").read_text()))
                    rows.append(
                        dict(city=directory.name, split=part, history=f.stem[7:], model="online", **m)
                    )
            if (directory / "blend.json").exists():
                for sel, report in json.loads((directory / "blend.json").read_text()).items():
                    m = recompute(y, np.load(directory / f"blend_{sel}.npy"), report["blend"])
                    rows.append(
                        dict(
                            city=directory.name,
                            split=part,
                            history="all_target",
                            model="blend_" + sel,
                            **m,
                        )
                    )
                    rows.append(
                        dict(
                            city=directory.name,
                            split=part,
                            history="previous",
                            model="base_" + sel,
                            **report["previous"],
                        )
                    )
    if not rows:
        raise ValueError("no predictions")
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pairwise(out)
    return rows


def pairwise(out):
    rows = []
    for directory in sorted((out / "results").iterdir()):
        if not directory.is_dir():
            continue

        def compare(a, b, label, key="top"):
            if not a.exists() or not b.exists():
                return
            with np.load(a) as old, np.load(b) as new:
                if not np.array_equal(old["y"], new["y"]):
                    raise ValueError("target mismatch")
                y = old["y"]
                old_pred = old[key][:, :5] == y[:, None]
                new_pred = new["top"][:, :5] == y[:, None]
                r = dict(city=directory.name, comparison=label, n=len(y))
                for k in [1, 5]:
                    prev = old_pred[:, :k].any(1)
                    cur = new_pred[:, :k].any(1)
                    r["gained" + str(k)] = int((cur & ~prev).sum())
                    r["lost" + str(k)] = int((prev & ~cur).sum())
                    r["delta" + str(k) + "_pp"] = 100 * (cur.mean() - prev.mean())
                if "seen" in old:
                    extra = ~old["seen"] & new["seen"]
                    r["new_prior_visit"] = int(extra.sum())
                    r["new_prior_visit_delta_hits1"] = int(new_pred[extra, 0].sum()) - int(
                        old_pred[extra, 0].sum()
                    )
                    r["delta_recalled"] = int(new["covered"].sum()) - int(old["covered"].sum())
                rows.append(r)

        d = directory
        both = d / "all_target_test.npz"
        a = d / "train_prefix_test.npz"
        b = d / "train_target_test.npz"
        c = d / "all_prefix_test.npz"
        compare(a, b, "train_clock")
        compare(a, c, "scope_at_prefix")
        compare(c, both, "all_clock")
        compare(b, both, "scope_at_target")
        compare(a, both, "joint")
        compare(a, both, "joint_fixed", "fixed")
        compare(b, both, "scope_fixed", "fixed")
        compare(d / "online_train_target.npz", d / "online_all_target.npz", "scope_online")
    if rows:
        with (out / "paired.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    summarize(sys.argv[1])
