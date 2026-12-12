#!/usr/bin/env python3
"""Reuse Beijing prepared/ artifacts across settings with the same prepare fingerprint.

Training-only knobs (lr, dropout, layers, seed, …) do not need re-prepare.
Signal / history / distance / graph feature knobs do.
"""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "beijing"
RESULTS = ROOT / "results" / "beijing"
CACHE = RESULTS / "_prepared_cache"

# Keys that affect prepare / feature tables (must match for reuse).
PREPARE_KEYS = (
    "dataset_id",
    "max_history",
    "history_widths",
    "n_clusters",
    "id_hash_dim",
    "summary_decay",
    "kappa_n",
    "kappa_I",
    "prior_cutoff",
    "prior_cutoff_quantile",
    "head_quantile",
    "test_context",
    "causal_train_val_mode",
    "causal_apply_to_train",
    "causal_index_scope",
    "causal_widen_history",
    "remove_unseen_user_poi",
    "distance_km",
    "session_gap_hours",
    "knn_m",
    "multihop_hops",
    "multihop_norm_hops",
    "multihop_norm_gamma",
    "user_multihop_hops",
    "collab_min_overlap",
    "repeat_decay",
    "shrink_alpha",
    "ppr_alpha",
    "ppr_iters",
    "trans_decay_hours",
    "time_popularity_alpha",
    "embed_topk",
    "loc_cell_deg",
    "user_graph_embed_topk",
    "user_graph_embed_min_shared",
    "user_graph_embed_gamma",
    "user_mode",
    "user_gnn_dim",
    "user_gnn_hops",
    "user_gnn_min_overlap",
)

SIGNAL_PREFIXES = ("use_",)


def _parse_yaml(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw or raw.startswith("-"):
            continue
        k, _, v = raw.partition(":")
        out[k.strip()] = v.strip()
    return out


def prepare_fingerprint(setting: str) -> str:
    kv = _parse_yaml(CFG / "base.yaml")
    kv.update(_parse_yaml(CFG / f"{setting}.yaml"))
    parts: list[str] = []
    for key in PREPARE_KEYS:
        if key in kv:
            parts.append(f"{key}={kv[key]}")
    for key in sorted(kv):
        if any(key.startswith(p) for p in SIGNAL_PREFIXES):
            parts.append(f"{key}={kv[key]}")
    try:
        from src.data.signals import SIGNAL_VERSION

        parts.append(f"SIGNAL_VERSION={SIGNAL_VERSION}")
    except Exception:
        parts.append("SIGNAL_VERSION=unknown")
    blob = "|".join(parts).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()[:16]


def cache_dir_for(setting: str) -> Path:
    return CACHE / prepare_fingerprint(setting)


def ensure_prepared_link(setting: str) -> bool:
    """If a cache hit exists, symlink results/beijing/<setting>/prepared → cache.

    Returns True when prepared is ready (linked or already present).
    """
    from scripts.run_all import prepared_ready

    dest_root = RESULTS / setting
    dest = dest_root / "prepared"
    if prepared_ready(dest):
        # Promote into cache if missing.
        cdir = cache_dir_for(setting)
        if not prepared_ready(cdir):
            try:
                cdir.parent.mkdir(parents=True, exist_ok=True)
                if not cdir.exists():
                    # copy via symlink to current prepared (stable path)
                    if dest.is_symlink():
                        target = dest.resolve()
                        if prepared_ready(target) and not cdir.exists():
                            os.symlink(target, cdir)
                    elif dest.is_dir():
                        os.symlink(dest.resolve(), cdir)
            except OSError:
                pass
        return True

    cdir = cache_dir_for(setting)
    if prepared_ready(cdir):
        dest_root.mkdir(parents=True, exist_ok=True)
        if dest.exists() or dest.is_symlink():
            try:
                if dest.is_symlink() or dest.is_file():
                    dest.unlink()
            except OSError:
                return False
        try:
            os.symlink(cdir.resolve(), dest)
            return prepared_ready(dest)
        except OSError:
            return False
    return False


def publish_prepared(setting: str) -> None:
    """Copy prepared/ into the fingerprint cache so archive rmtree cannot break reuse.

    After publishing, replace the setting's prepared/ with a symlink into the cache
    so deleting results/beijing/<setting>/ only removes the symlink.
    """
    from scripts.run_all import prepared_ready

    src = RESULTS / setting / "prepared"
    if not prepared_ready(src):
        return
    cdir = cache_dir_for(setting)
    cdir.parent.mkdir(parents=True, exist_ok=True)

    if not prepared_ready(cdir):
        # Materialize a durable directory copy (never a symlink into a setting dir).
        tmp = cdir.parent / f".{cdir.name}.tmp-{os.getpid()}"
        if tmp.exists() or tmp.is_symlink():
            if tmp.is_dir() and not tmp.is_symlink():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        try:
            real_src = src.resolve() if src.is_symlink() else src
            shutil.copytree(real_src, tmp, symlinks=True)
            tmp.rename(cdir)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            return

    if not prepared_ready(cdir):
        return
    # Point setting prepared → cache so rmtree is safe.
    try:
        if src.is_symlink():
            if src.resolve() == cdir.resolve():
                return
            src.unlink()
        elif src.is_dir():
            shutil.rmtree(src)
        os.symlink(cdir.resolve(), src)
    except OSError:
        pass
