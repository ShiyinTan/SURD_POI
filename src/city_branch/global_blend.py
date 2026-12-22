"""Optional reranking of the previous run. Always separate from the causal controls."""

from pathlib import Path
import json
import numpy as np
from src.city_branch.global_history import metrics

GRID = [(w / 10.0, s) for s in (0.5, 1.0, 2.0) for w in range(11)]


class Ballot:
    def __init__(self, base, new, z):
        if len(base) != len(new) or base.shape[1] != 5 or z.shape != new.shape:
            raise ValueError("misaligned prior")
        # Union of two ranked lists with distinct, nonnegative internal ids.
        ids = np.column_stack([base, new])
        dup = new[:, :, None] == base[:, None, :]
        ids[:, 5:][dup.any(2)] = -1
        self.ids = ids
        self.a = np.zeros(ids.shape, dtype="f")
        self.a[:, :5] = 1.0 / np.arange(1.0, 6.0)
        # Correct for the finite context by centering on the best logit.
        delta = z - np.where(np.isfinite(z[:, :1]), z[:, :1], 0.0)
        self.b = {}
        for s in (0.5, 1.0, 2.0):
            v = np.exp(delta / s)
            v /= np.maximum(1.0, v.sum(1, keepdims=True))
            old = (dup * v[:, :, None]).sum(1)
            self.b[s] = np.column_stack([old, v])

    def score(self, params):
        w, s = params
        score = (1 - w) * self.a + w * self.b[s]
        score[self.ids < 0] = -np.inf
        return score

    def top(self, params):
        rows = np.arange(len(self.ids))
        best = self.score(params["first"]).argmax(1)
        x = self.score(params["rest"])
        x[rows, best] = np.inf
        return np.take_along_axis(self.ids, np.argsort(-x, axis=1, kind="stable")[:, :5], axis=1)

    def fit(self, y):
        rows = np.arange(len(y))

        def top1(p):
            return (self.ids[rows, self.score(p).argmax(1)] == y).sum()

        first = max(GRID, key=top1)
        winner = self.score(first).argmax(1)
        match = self.ids == y[:, None]
        label = match.argmax(1)
        found = match.any(1)
        cols = np.arange(self.ids.shape[1])

        def rest_quality(p):
            x = self.score(p)
            x[rows, winner] = np.inf
            actual = x[rows, label, None]
            rank = 1 + ((x > actual) | ((x == actual) & (cols < label[:, None]))).sum(1)
            hit = (rank <= 5) & found
            dcg = (hit / np.log2(rank + 1)).sum()
            return hit.sum() + dcg, dcg

        return dict(first=first, rest=max(GRID, key=rest_quality))


def blend(folder, base, tune_test=False, frozen=None):
    folder = Path(folder)
    data = {}
    for split in ("validation", "test"):
        with np.load(folder / f"all_target_{split}.npz") as f:
            data[split] = dict(f)
    with np.load(base) as f:
        prior = dict(f)

    def ballots(split, selection):
        d = data[split]
        if str(d["key_hash"]) != str(prior[split + "_hash"]):
            raise ValueError("ledger mismatch")
        pred = prior[split + "_" + selection]
        return Ballot(pred, d["top"], d["scores"]), pred

    report = {}
    if frozen is not None and tune_test:
        raise ValueError("choose either frozen weights or tuning")
    selections = frozen if frozen is not None else (["val", "test"] if tune_test else ["val"])
    if not selections or set(selections) - {"val", "test"}:
        raise ValueError("expected val and/or test fusion parameters")
    for sel in selections:
        split = "validation" if sel == "val" else "test"
        if frozen is not None:
            params = frozen[sel]
            if set(params) != {"first", "rest"} or any(
                tuple(v) not in GRID for v in params.values()
            ):
                raise ValueError("invalid frozen weights")
        else:
            params = ballots(split, sel)[0].fit(data[split]["y"])
        ballot, pred = ballots("test", sel)
        top = ballot.top(params)
        y = data["test"]["y"]
        report[sel] = dict(params=params, previous=metrics(y, pred), blend=metrics(y, top))
        np.save(folder / f"blend_{sel}.npy", top)
    (folder / "blend.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
