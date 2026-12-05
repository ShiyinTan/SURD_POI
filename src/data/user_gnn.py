"""Train-only user–user graph snapshots for `user_mode: gnn`.

Edges come from co-visited POIs on the train split only (no val/test rows).
Weight is cosine overlap of binary POI sets. Embeddings are layer-averaged
normalized-adjacency propagation (LightGCN-style) followed by truncated SVD.
Cutoffs are 0 so every sample can read the static train graph; leakage control
is the train-only construction, not a per-`as_of` rebuild.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.data.massive_steps import _json_user
from src.model.users import Snapshot, load_snapshot_dir, save_snapshot

SNAPSHOT_VERSION = "user_gnn_v1"
SNAPSHOT_ID = "train-user-gnn-v1"
DEFAULT_DIM = 16
DEFAULT_HOPS = 2
DEFAULT_MIN_OVERLAP = 1
DEFAULT_SEED = 0
EPS = 1e-12


def snapshot_dir_for(cfg, prepared_dir):
    """Directory `user_mode: gnn` should read. Explicit snapshot_dir wins."""
    prepared_dir = Path(prepared_dir)
    configured = cfg.get("snapshot_dir")
    if configured:
        return Path(configured)
    return prepared_dir / "user_gnn_snapshots"


def snapshot_ready(directory):
    path = Path(directory)
    return path.is_dir() and any(path.glob("*.npz"))


def user_poi_sets(train_rows):
    """Map raw user key -> set of venue ids from train check-ins only."""
    sets = defaultdict(set)
    for row in train_rows:
        user = _json_user(row["user_id"])
        sets[user].add(int(row["venue_id"]))
    return {user: frozenset(pois) for user, pois in sets.items() if pois}


def cosine_overlap(a, b):
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter <= 0:
        return 0.0
    return inter / float(np.sqrt(len(a) * len(b)))


def build_user_user_adjacency(users, poi_sets, min_overlap=DEFAULT_MIN_OVERLAP):
    """Symmetric cosine-weighted adjacency with self-loops of weight 1.

    An off-diagonal edge is kept only when |P_i ∩ P_j| >= min_overlap.
    """
    n = len(users)
    min_overlap = int(min_overlap)
    if min_overlap < 1:
        raise ValueError("user_gnn_min_overlap must be >= 1")
    adj = np.eye(n, dtype=np.float64)
    for i in range(n):
        pi = poi_sets.get(users[i], frozenset())
        if not pi:
            continue
        for j in range(i + 1, n):
            pj = poi_sets.get(users[j], frozenset())
            inter = len(pi & pj)
            if inter < min_overlap:
                continue
            weight = inter / float(np.sqrt(len(pi) * len(pj)))
            if weight <= 0.0:
                continue
            adj[i, j] = weight
            adj[j, i] = weight
    return adj


def normalized_adjacency(adj):
    deg = adj.sum(axis=1)
    inv_sqrt = np.zeros_like(deg)
    mask = deg > 0.0
    inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
    return inv_sqrt[:, None] * adj * inv_sqrt[None, :]


def lightgcn_svd_embeddings(norm_adj, dim=DEFAULT_DIM, hops=DEFAULT_HOPS, seed=DEFAULT_SEED):
    """Layer-average Ã^k I, then truncated SVD to `dim`. Seed kept for API stability."""
    del seed  # deterministic SVD path; seed reserved for future randomized variants
    n = int(norm_adj.shape[0])
    dim = int(dim)
    hops = int(hops)
    if dim < 1:
        raise ValueError("user_gnn_dim must be >= 1")
    if hops < 0:
        raise ValueError("user_gnn_hops must be >= 0")
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    prop = np.eye(n, dtype=np.float64)
    acc = prop.copy()
    for _ in range(hops):
        prop = norm_adj @ prop
        acc = acc + prop
    acc = acc / float(hops + 1)
    # Compact SVD. For Massive-STEPS city sizes (hundreds–low thousands of users) this is fine.
    u, s, _vt = np.linalg.svd(acc, full_matrices=False)
    rank = min(dim, n, int((s > EPS).sum()) or 1)
    factors = u[:, :rank] * np.sqrt(np.maximum(s[:rank], 0.0))
    if rank < dim:
        pad = np.zeros((n, dim - rank), dtype=np.float64)
        factors = np.concatenate([factors, pad], axis=1)
    norms = np.linalg.norm(factors, axis=1, keepdims=True)
    factors = np.divide(factors, np.maximum(norms, EPS))
    return factors.astype(np.float32)


def embed_users_from_train(
    train_rows,
    users,
    dim=DEFAULT_DIM,
    hops=DEFAULT_HOPS,
    min_overlap=DEFAULT_MIN_OVERLAP,
    seed=DEFAULT_SEED,
):
    """Return [n_users, dim] embeddings aligned with `users` (raw keys, train vocab order)."""
    users = [_json_user(user) for user in users]
    poi_sets = user_poi_sets(train_rows)
    adj = build_user_user_adjacency(users, poi_sets, min_overlap=min_overlap)
    norm = normalized_adjacency(adj)
    return lightgcn_svd_embeddings(norm, dim=dim, hops=hops, seed=seed)


def build_train_snapshot(
    train_rows,
    vocab,
    cfg,
    data_cutoff=0,
    param_cutoff=0,
    available_time=0,
):
    """One Snapshot from train rows + train vocab. Val/test never enter the graph."""
    dim = int(cfg.get("user_gnn_dim", DEFAULT_DIM))
    hops = int(cfg.get("user_gnn_hops", DEFAULT_HOPS))
    min_overlap = int(cfg.get("user_gnn_min_overlap", DEFAULT_MIN_OVERLAP))
    seed = int(cfg.get("user_gnn_seed", cfg.get("seed", DEFAULT_SEED)))
    vectors = embed_users_from_train(
        train_rows,
        vocab.users,
        dim=dim,
        hops=hops,
        min_overlap=min_overlap,
        seed=seed,
    )
    user_to_row = {_json_user(user): index for index, user in enumerate(vocab.users)}
    return Snapshot(
        snapshot_id=SNAPSHOT_ID,
        city=str(vocab.city),
        vectors=vectors,
        user_to_row=user_to_row,
        data_cutoff=int(data_cutoff),
        param_cutoff=int(param_cutoff),
        available_time=int(available_time),
        version=SNAPSHOT_VERSION,
    )


def write_train_snapshot(train_rows, vocab, cfg, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Drop stale files so load_snapshot_dir does not mix versions.
    for path in directory.glob("*.npz"):
        path.unlink()
    snapshot = build_train_snapshot(train_rows, vocab, cfg)
    path = directory / f"{snapshot.snapshot_id}.npz"
    save_snapshot(path, snapshot)
    return path, snapshot


def ensure_user_gnn_snapshots(cfg, prepared_dir, train_rows=None, vocab=None, force=False):
    """Build the train snapshot when `user_mode` is gnn and the directory is empty.

    Returns a shallow-copied cfg with `snapshot_dir` resolved. No-op for other modes.
    """
    cfg = dict(cfg)
    if cfg.get("user_mode") != "gnn":
        return cfg
    prepared_dir = Path(prepared_dir)
    directory = snapshot_dir_for(cfg, prepared_dir)
    cfg["snapshot_dir"] = str(directory)
    if snapshot_ready(directory) and not force:
        load_snapshot_dir(directory)  # validate readable
        return cfg
    if vocab is None:
        from src.data.massive_steps import load_vocab

        vocab = load_vocab(prepared_dir / "vocab.json")
    if train_rows is None:
        raise ValueError("user_mode gnn needs train rows to build a missing snapshot")
    if str(vocab.city) != str(cfg["city"]):
        raise ValueError(f"vocab city {vocab.city} != config city {cfg['city']}")
    write_train_snapshot(train_rows, vocab, cfg, directory)
    return cfg
