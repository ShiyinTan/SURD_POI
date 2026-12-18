"""Beijing LightGBM branch F(x,j).

Custom group softmax objective over a mixed candidate pool (strong keeps +
sampled tail with offset correction). Inference scores the full vocabulary.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.city_branch.place_evidence import EvidenceIndex


def _require_lgb():
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Beijing tree branch requires lightgbm. Install with: pip install lightgbm"
        ) from e
    return lgb


def select_train_candidates(
    n_poi: int,
    *,
    y: int,
    last_poi: int,
    user_visit: np.ndarray,
    direct_row: np.ndarray,
    back_row: np.ndarray,
    hist_poi: np.ndarray,
    dist: np.ndarray,
    global_pop: np.ndarray,
    rng: np.random.Generator,
    n_near: int = 35,
    n_hot: int = 25,
    n_rand: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (candidate ids, offset o_j).

    Keeps target, origin, prefix POIs, personal visits, forward/back transfers;
    then nearest 35 (NaN distances last), hottest 25 from visible pop, then up to
    96 uniform samples from the remainder with sampling-offset correction.
    """
    keep: set[int] = set()
    keep.add(int(y))
    if last_poi >= 0:
        keep.add(int(last_poi))
    for j, v in enumerate(user_visit):
        if v > 0:
            keep.add(int(j))
    for j, v in enumerate(direct_row):
        if v > 0:
            keep.add(int(j))
    for j, v in enumerate(back_row):
        if v > 0:
            keep.add(int(j))
    for j in hist_poi.tolist():
        if int(j) >= 0:
            keep.add(int(j))
    # Missing distances sort last for NN filter; tree input keeps NaN.
    dist_key = np.asarray(dist, dtype=np.float64).copy()
    dist_key[~np.isfinite(dist_key)] = np.inf
    for j in np.argsort(dist_key)[:n_near]:
        keep.add(int(j))
    for j in np.argsort(-np.asarray(global_pop, dtype=np.float64))[:n_hot]:
        keep.add(int(j))
    keep = {j for j in keep if 0 <= j < n_poi}
    rest = [j for j in range(n_poi) if j not in keep]
    m = min(int(n_rand), len(rest))
    sampled = set(int(x) for x in rng.choice(rest, size=m, replace=False)) if m > 0 else set()
    R = len(rest)
    cands = sorted(keep | sampled)
    offset = np.zeros(len(cands), dtype=np.float64)
    if m > 0 and R > 0:
        log_o = float(np.log(R / max(m, 1)))
        keep_only = keep
        for i, j in enumerate(cands):
            if j in sampled and j not in keep_only:
                offset[i] = log_o
    return np.asarray(cands, dtype=np.int64), offset


def _softmax_grad(scores: np.ndarray, y_index: int) -> tuple[np.ndarray, np.ndarray]:
    m = float(scores.max())
    ex = np.exp(scores - m)
    p = ex / ex.sum()
    g = p.copy()
    g[y_index] -= 1.0
    h = np.maximum(p * (1.0 - p), 1e-8)
    return g.astype(np.float64), h.astype(np.float64)


def select_last_transfer_examples(
    train_examples: list[dict],
    *,
    max_trails: int | None = None,
) -> list[dict]:
    """One training query per valid trail: last transfer, sorted by (as_of, event_key).

    Default ``max_trails=None`` keeps every trail. Cap only when the caller passes
    an explicit positive integer (e.g. 400 for ablations).
    """
    by_trail: dict[tuple[int, str], dict] = {}
    for ex in train_examples:
        key = (int(ex["uid"]), str(ex["trail_id"]))
        prev = by_trail.get(key)
        if prev is None or int(ex.get("target_index", 0)) >= int(prev.get("target_index", 0)):
            by_trail[key] = ex
    rows = sorted(
        by_trail.values(),
        key=lambda e: (int(e.get("as_of", 0)), str(e.get("event_key", e.get("trail_id", "")))),
    )
    if max_trails is not None:
        rows = rows[: max(0, int(max_trails))]
    return rows


def fit_tree(
    evidence: EvidenceIndex,
    train_examples: list[dict],
    *,
    seed: int = 0,
    num_trees: int = 100,
    learning_rate: float = 0.12,
    num_leaves: int = 7,
    max_depth: int = 5,
    lambda_l2: float = 2.0,
    max_trails: int | None = None,
) -> object:
    """Fit LightGBM booster on last transfer per (uid, trail).

    ``max_trails=None`` (default) uses every valid trail after last-transfer
    selection and ``(as_of, event_key)`` ordering. Hot negatives use per-query
    visible popularity (feature col 29).
    """
    lgb = _require_lgb()
    rng = np.random.default_rng(seed)
    rows = select_last_transfer_examples(train_examples, max_trails=max_trails)

    X_parts: list[np.ndarray] = []
    init_parts: list[np.ndarray] = []
    labels_parts: list[np.ndarray] = []
    group: list[int] = []

    for ex in rows:
        uid = int(ex["uid"])
        as_of = int(ex["as_of"])
        trail = str(ex["trail_id"])
        poi = np.asarray(ex["poi"])
        cat = np.asarray(ex["category"])
        loc = np.asarray(ex["loc"])
        valid = np.ones(len(poi), dtype=np.bool_)
        feats = evidence.feature_matrix(
            uid=uid,
            as_of=as_of,
            trail_id=trail,
            prefix_poi=poi,
            prefix_cat=cat,
            prefix_loc=loc,
            prefix_valid=valid,
        )
        last_poi = int(poi[-1]) - 2 if len(poi) and int(poi[-1]) >= 2 else -1
        hist = np.array([int(p) - 2 for p in poi if int(p) >= 2], dtype=np.int64)
        cands, offset = select_train_candidates(
            evidence.n_poi,
            y=int(ex["y"]),
            last_poi=last_poi,
            user_visit=feats[:, 8],
            direct_row=feats[:, 37],
            back_row=feats[:, 38],
            hist_poi=hist,
            dist=feats[:, 24],
            global_pop=feats[:, 29],
            rng=rng,
        )
        y = int(ex["y"])
        y_pos = np.where(cands == y)[0]
        if y_pos.size == 0:
            continue
        X_parts.append(feats[cands])
        init_parts.append(offset)
        lab = np.zeros(len(cands), dtype=np.float32)
        lab[int(y_pos[0])] = 1.0
        labels_parts.append(lab)
        group.append(len(cands))

    if not X_parts:
        raise RuntimeError("no Beijing tree training rows")

    X = np.concatenate(X_parts, axis=0)
    init_score = np.concatenate(init_parts, axis=0)
    labels = np.concatenate(labels_parts, axis=0)
    group_arr = np.asarray(group, dtype=np.int32)

    def _obj(preds, dataset):
        del dataset
        preds = np.asarray(preds, dtype=np.float64) + init_score
        grad = np.zeros_like(preds)
        hess = np.zeros_like(preds)
        start = 0
        for gsz in group_arr:
            end = start + int(gsz)
            y_local = int(np.argmax(labels[start:end]))
            g, h = _softmax_grad(preds[start:end], y_local)
            grad[start:end] = g
            hess[start:end] = h
            start = end
        return grad, hess

    train = lgb.Dataset(X, label=labels, group=group_arr, free_raw_data=False)
    params = {
        "objective": _obj,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "lambda_l2": lambda_l2,
        "verbosity": -1,
        "seed": seed,
        "max_delta_step": 4,
        "min_sum_hessian_in_leaf": 1.5,
        "min_data_in_leaf": 20,
        "feature_fraction": 0.88,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": 2,
    }
    return lgb.train(params, train, num_boost_round=int(num_trees))


def predict_tree(booster, feats: np.ndarray) -> np.ndarray:
    return np.asarray(booster.predict(feats), dtype=np.float32)


def save_tree(booster, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path))


def load_tree(path: Path):
    lgb = _require_lgb()
    return lgb.Booster(model_file=str(path))
