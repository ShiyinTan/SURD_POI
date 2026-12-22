"""Audit target and output identities without fitting or materializing SURD tables."""

from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.global_replay import PARTS, REVISIONS, ledger, read_city
from src.data.sthgcn_filter import visibility


def cohort(a, phase):
    keep, allowed, _, _ = visibility(a)
    q = a["q"]
    q = q[keep[q] & (a["part"][q] == phase)]
    if not len(q) or np.any(a["t"][q - 1] >= a["t"][q]):
        raise ValueError("empty or invalid prefix")
    # The ledger hash commits to the canonical sequence of user/trail/slot keys.
    return (
        str(a[PARTS[phase] + "_hash"]),
        np.flatnonzero(allowed),
        a["p"][q],
        a["t"][q],
        a["slot"][q],
    )


def audit(city, raw):
    frames = read_city(city, raw)
    a = ledger(city, frames)
    reference = [cohort(a, phase) for phase in range(3)]
    del a
    for phase in (0, 1):
        current = cohort(ledger(city, frames[: phase + 1]), phase)
        if not all(np.array_equal(x, y) for x, y in zip(reference[phase], current)):
            raise ValueError(f"{city} differs at {PARTS[phase]}")
    return (
        [len(reference[0][1])]
        + [len(x[2]) for x in reference]
        + [int((reference[-1][-1] == 1).sum())]
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("replay_data"))
    p.add_argument("--cities", nargs="+", choices=sorted(REVISIONS), default=sorted(REVISIONS))
    args = p.parse_args()
    print("city vocab train validation test singleton_test", flush=True)
    for city in args.cities:
        print(city, *audit(city, args.raw), flush=True)
