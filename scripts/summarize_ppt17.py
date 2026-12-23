"""Paired evaluation from one or more ppt17_compare run directories. No refitting."""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json

import numpy as np


def compare(city_path):
    r = json.loads((city_path / "report.json").read_text())
    if r["model"] != "ppt17_compare":
        raise ValueError(f"{city_path} was not trained with ppt17_compare")
    with np.load(city_path / "predictions.npz") as p:
        if str(p["key_hash"]) != r["keys"]["test"] or len(p["output_ids"]) != r["sizes"]["n_poi"]:
            raise ValueError(f"cohort mismatch in {city_path}")
        y = p["y"]
        single = p["length"] == 1
        for subset, select in [
            ("overall", np.ones(len(y), bool)),
            ("singleton", single),
            ("multi", ~single),
        ]:
            if not select.any():
                continue
            ref = p["dynamic_rank"][select] == 1
            for mode, m in r["results"].items():
                ranks = p[mode + "_rank"]
                if len(ranks) != m["n"] or not np.array_equal(
                    ranks == 1, p[mode + "_top"][:, 0] == y
                ):
                    raise ValueError(f"inconsistent predictions in {city_path} for {mode}")
                rank = ranks[select]
                top = rank == 1
                yield dict(
                    city=r["city"],
                    history=r["history"],
                    subset=subset,
                    mode=mode,
                    n=len(rank),
                    hits1=int(top.sum()),
                    hits5=int((rank <= 5).sum()),
                    acc1=top.mean(),
                    acc5=(rank <= 5).mean(),
                    ndcg5=((rank <= 5) / np.log2(rank + 1)).mean(),
                    dynamic_gains=int((ref & ~top).sum()),
                    dynamic_losses=int((top & ~ref).sum()),
                    dynamic_delta_pp=100 * (ref.mean() - top.mean()),
                )


def summarize(paths):
    result = []
    cohorts = {}
    seen = set()
    for p in paths:
        files = (
            [p / "report.json"]
            if (p / "report.json").is_file()
            else sorted(p.glob("*/report.json"))
        )
        if not files:
            raise ValueError(f"no completed reports in {p}")
        for f in files:
            report = json.loads(f.read_text())
            city = report["city"]
            key = (city, report["history"])
            if key in seen:
                raise ValueError(f"duplicate experiment {key}")
            seen.add(key)
            with np.load(f.parent / "predictions.npz") as preds:
                values = (str(preds["key_hash"]), preds["output_ids"], preds["y"], preds["length"])
                if city in cohorts and not all(
                    np.array_equal(a, b) for a, b in zip(cohorts[city], values)
                ):
                    raise ValueError(f"different test populations for {city}")
                cohorts[city] = values
            result.extend(compare(f.parent))
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = summarize(args.paths)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for history, mode in sorted({(r["history"], r["mode"]) for r in rows}):
        part = [
            r
            for r in rows
            if r["history"] == history and r["mode"] == mode and r["subset"] == "overall"
        ]
        score = [round(100 * np.mean([r[k] for r in part]), 3) for k in ("acc1", "acc5", "ndcg5")]
        print(history, mode, len(part), "cities, macro %", *score)


if __name__ == "__main__":
    main()
