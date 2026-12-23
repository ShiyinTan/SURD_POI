"""Matched history ablations. The output vocabulary is fixed at train POIs."""

from pathlib import Path
import json
import numpy as np
from src.data.global_replay import ROOT, PARTS

NAMES = (ROOT / "configs/global_route_features.txt").read_text().split()
MODES = ("train_prefix", "train_target", "all_prefix", "all_target")


def schedule(a, q, mode):
    if mode not in MODES:
        raise ValueError(mode)
    # Prefix controls include a previous visit at its own second. Both target
    # arms strictly exclude the entire target second, irrespective of partition.
    t = a["t"]
    if not np.all((a["slot"][q] > 0) & (t[q - 1] < t[q])):
        raise ValueError("invalid query ledger")
    before = t[q] if mode.endswith("target") else t[q - 1] + 1
    eligible = np.arange(len(t)) if mode.startswith("all") else np.flatnonzero(a["part"] == 0)
    order = eligible[np.argsort(t[eligible], kind="stable")]
    return before, order


def training_queries(a, limit=1500, sample_seed=0):
    q = a["q"]
    train = q[a["part"][q] == 0]
    if limit and len(train) > limit:
        train = train[
            np.sort(np.random.default_rng(sample_seed).choice(len(train), limit, replace=False))
        ]
    return train


def batches(a, path, q, mode, batch_size=512):
    from src.city_branch._global_stream import Stream

    before, order = schedule(a, q, mode)
    tape = np.column_stack([a[k] for k in ("t", "u", "p", "c", "trip", "slot", "edge")])
    index = Stream(tape, a["xyz"], order, int(a["n_train_poi"]))
    scope = mode.split("_")[0]
    with np.load(Path(path) / f"{scope}_prior.npz") as data:
        released, teacher = data["cut"], data["values"]
    if len(released) and (
        np.any(np.diff(released) <= 0) or teacher.shape != (len(released), int(a["n_train_poi"]), 8)
    ):
        raise ValueError("invalid release table")
    expected = np.searchsorted(a["t"][order], before, side="left")
    perm = np.argsort(before, kind="stable")
    for lo in range(0, len(q), batch_size):
        r = perm[lo : lo + batch_size]
        # Neither labels nor target metadata go to the query code.
        ids, g, x, observed = index.batch(q[r] - 1, before[r])
        if not np.array_equal(expected[r], observed):
            raise RuntimeError("history cursor skipped an event or crossed the cutoff")
        sid = np.searchsorted(released, before[r], side="left") - 1
        snapshot = np.repeat(sid, g)
        extra = np.zeros((len(ids), 8), dtype="f")
        active = (snapshot >= 0) & (ids >= 0)
        extra[active] = teacher[snapshot[active], ids[active]]
        yield r, ids, g, np.column_stack((x, extra))


def learning_rows(a, path, mode, limit, sample_seed=0):
    q = training_queries(a, limit, sample_seed)
    xs, gs, ys = [], [], []
    for r, ids, g, x in batches(a, path, q, mode):
        label = ids == np.repeat(a["p"][q[r]], g)
        keep = (np.add.reduceat(label, g.cumsum() - g) == 1) & (g > 1)
        sel = np.repeat(keep, g)
        xs.append(x[sel])
        gs.append(g[keep])
        ys.append(label[sel].astype("f"))
    return tuple(map(np.concatenate, (xs, gs, ys)))


TRAIN_DEFAULTS = dict(
    limit=1500,
    sample_seed=0,
    trees=120,
    learning_rate=0.08,
    num_leaves=15,
    max_bin=63,
    min_data_in_leaf=35,
    min_sum_hessian_in_leaf=3.0,
    max_delta_step=3.0,
    lambda_l2=1.0,
    feature_fraction=0.85,
    num_threads=1,
    seed=0,
)


def fit(x, g, y, trees=120, train_device="cpu", **options):
    import lightgbm as lgb

    start = g.cumsum() - g
    if not np.all(np.add.reduceat(y, start) == 1):
        raise ValueError("invalid group labels")

    def objective(scores, data):
        z = np.exp(scores - np.repeat(np.maximum.reduceat(scores, start), g))
        prob = z / np.repeat(np.add.reduceat(z, start), g)
        return prob - y, np.maximum(prob * (1 - prob), 1e-6)

    params = {k: v for k, v in TRAIN_DEFAULTS.items() if k not in ("trees", "limit", "sample_seed")}
    if set(options) - set(params):
        raise ValueError(f"unknown training keys: {set(options)-set(params)}")
    params.update(options, objective=objective, verbosity=-1)
    if train_device == "cpu":
        params["force_col_wise"] = True
    else:
        params.update(device_type="cuda", gpu_device_id=int(train_device.split(":")[1]))
    return lgb.train(params, lgb.Dataset(x, label=y, feature_name=NAMES), num_boost_round=trees)


def read_events(path):
    with np.load(Path(path) / "events.npz") as f:
        return dict(f)


def train(cache, models, cities, mode, limit=1500, sample_seed=0, **options):
    # One training set per scope and time policy. No val or test labels used
    # as optimization targets. Earlier held-out observations are valid history.
    xs, gs, ys = [], [], []
    counts = {}
    for city in cities:
        path = Path(cache) / city
        a = read_events(path)
        x, g, y = learning_rows(a, path, mode, limit, sample_seed)
        counts[city] = [len(training_queries(a, limit, sample_seed)), len(g), len(x)]
        print(mode, city, counts[city], flush=True)
        xs.append(x)
        gs.append(g)
        ys.append(y)
        del a, x, g, y
    x = np.concatenate(xs)
    del xs
    model = fit(x, np.concatenate(gs), np.concatenate(ys), **options)
    models = Path(models)
    models.mkdir(parents=True, exist_ok=True)
    model.save_model(str(models / f"{mode}.txt"))
    (models / f"{mode}.json").write_text(json.dumps(counts, indent=2) + "\n")
    print("trained", mode, flush=True)


def metrics(y, top):
    m = top[:, :5] == y[:, None]
    return dict(
        n=len(y),
        hits1=int(m[:, 0].sum()),
        hits5=int(m.sum()),
        acc1=float(m[:, 0].mean()),
        acc5=float(m.any(1).mean()),
        ndcg5=float((m @ (1 / np.log2(np.arange(2, 7)))).mean()),
    )


def topk(ids, g, z, k=12):
    # Ascending internal POI id breaks ties, including at the top-k boundary.
    start = g.cumsum() - g
    row = np.repeat(np.arange(len(g)), g)
    ix = np.lexsort((ids, -z, row))
    rank = np.arange(len(ids)) - start[row]
    sel = rank < k
    p = np.full((len(g), k), -1, dtype="i")
    scores = np.full((len(g), k), -np.inf, dtype="f")
    p[row[sel], rank[sel]] = ids[ix[sel]]
    scores[row[sel], rank[sel]] = z[ix[sel]]
    return p, scores


def evaluate(
    cache,
    models,
    out,
    city,
    mode,
    compare_fixed=True,
    *,
    device="cpu",
    chunk_rows=8192,
    batch_size=1024,
):
    import lightgbm as lgb

    path = Path(cache) / city
    a = read_events(path)
    q = a["q"]
    q = q[a["part"][q] != 0]
    y = a["p"][q]
    names = [mode]
    if compare_fixed and mode in ("train_prefix", "train_target"):
        names.append("all_target")
    forest = {k: lgb.Booster(model_file=str(Path(models) / f"{k}.txt")) for k in names}
    if any(tree.feature_name() != NAMES for tree in forest.values()):
        raise ValueError("model mismatch")
    if device != "cpu":
        from src.city_branch.global_device import TorchForest

        forest = {k: TorchForest(tree, device, chunk_rows) for k, tree in forest.items()}
    saved = {k: (np.empty((len(q), 12), "i"), np.empty((len(q), 12), "f")) for k in names}
    covered, seen = np.zeros((2, len(q)), bool)
    sizes = np.zeros(len(q), "i")
    for r, ids, g, x in batches(a, path, q, mode, batch_size):
        for key, model in forest.items():
            z = (
                model.predict(x, raw_score=True, num_threads=1)
                if device == "cpu"
                else model.predict(x)
            )
            saved[key][0][r], saved[key][1][r] = topk(ids, g, z)
        # Only diagnostics use labels. Candidate retrieval and sorting are complete.
        same = ids == np.repeat(y[r], g)
        start = g.cumsum() - g
        sizes[r] = np.add.reduceat(ids >= 0, start)
        covered[r] = np.logical_or.reduceat(same, start)
        seen[r] = np.logical_or.reduceat(same & (x[:, NAMES.index("u_seen")] > 0), start)
    folder = Path(out) / city
    folder.mkdir(parents=True, exist_ok=True)
    for k in (1, 2):
        part = PARTS[k]
        mask = a["part"][q] == k
        b = {key: metrics(y[mask], vals[0][mask]) for key, vals in saved.items()}
        for key in names:
            b[key].update(
                covered=int(covered[mask].sum()),
                seen=int(seen[mask].sum()),
                mean_candidates=float(sizes[mask].mean()),
            )
        print(city, mode, part, b[mode], flush=True)
        extra = {}
        if len(names) > 1:
            extra["fixed"] = saved["all_target"][0][mask]
        stem = folder / f"{mode}_{part}"
        np.savez(
            stem.with_suffix(".npz"),
            y=y[mask],
            top=saved[mode][0][mask],
            scores=saved[mode][1][mask],
            covered=covered[mask],
            seen=seen[mask],
            key_hash=a[part + "_hash"],
            **extra,
        )
        stem.with_suffix(".json").write_text(json.dumps(b, indent=2) + "\n")
