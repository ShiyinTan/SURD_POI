"""Apply unified city-branch fusion onto backbone scores z."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.city_branch.fusion import CityBranchState, resolve_fusion_weights
from src.city_branch.fusion_weights import active_branches, combine
from src.model.score_residual import true_last_output_ids


def _batch_last_fields(batch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    last = true_last_output_ids(batch.poi, batch.valid).detach().cpu().numpy()
    bsz = int(batch.poi.shape[0])
    last_cat = np.zeros(bsz, dtype=np.int64)
    last_xyz = np.zeros((bsz, 3), dtype=np.float32)
    last_xyz_valid = np.zeros(bsz, dtype=np.bool_)
    cat = batch.category.detach().cpu().numpy()
    loc = batch.loc.detach().cpu().numpy()
    valid = batch.valid.detach().cpu().numpy()
    for b in range(bsz):
        steps = np.where(valid[b])[0]
        if steps.size == 0:
            continue
        t = int(steps[-1])
        last_cat[b] = int(cat[b, t])
        if loc.shape[-1] >= 7 and float(loc[b, t, 6]) > 0.5:
            last_xyz[b] = loc[b, t, :3]
            last_xyz_valid[b] = True
    return last, last_cat, last_xyz, last_xyz_valid


def _prefix_lists(batch) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    poi = batch.poi.detach().cpu().numpy()
    cat = batch.category.detach().cpu().numpy()
    loc = batch.loc.detach().cpu().numpy()
    valid = batch.valid.detach().cpu().numpy()
    prefix_poi, prefix_cat, prefix_loc, prefix_valid = [], [], [], []
    for b in range(poi.shape[0]):
        steps = np.where(valid[b])[0]
        if steps.size == 0:
            prefix_poi.append(np.zeros(0, dtype=np.int64))
            prefix_cat.append(np.zeros(0, dtype=np.int64))
            prefix_loc.append(np.zeros((0, loc.shape[-1]), dtype=np.float32))
            prefix_valid.append(np.zeros(0, dtype=np.bool_))
            continue
        prefix_poi.append(poi[b, steps].astype(np.int64))
        prefix_cat.append(cat[b, steps].astype(np.int64))
        prefix_loc.append(loc[b, steps].astype(np.float32))
        prefix_valid.append(np.ones(steps.size, dtype=np.bool_))
    return prefix_poi, prefix_cat, prefix_loc, prefix_valid


def apply_city_branch(
    scores: torch.Tensor,
    batch,
    state: CityBranchState | None,
    cfg: dict[str, Any],
) -> torch.Tensor:
    """Unified: s = w_z z + w_D D + w_F F + w_M M (raw add, no per-branch softmax)."""
    if state is None:
        return scores
    weights = resolve_fusion_weights(cfg)
    if weights is None:
        return scores
    want = active_branches(weights)
    # Only ppt active → identity (optional scale already in weights["ppt"])
    if not (want["depart"] or want["tree"] or want["pref"]):
        w_ppt = float(weights["ppt"])
        return scores if w_ppt == 1.0 else scores * w_ppt

    need_tree = want["tree"] and state.tree is not None
    need_depart = want["depart"] and state.depart is not None
    need_pref = want["pref"] and state.pref is not None
    if want["depart"] and state.depart is None:
        raise FileNotFoundError("fusion weight depart>0 but Depart artifacts not loaded")
    if want["tree"] and (state.tree is None or state.evidence is None):
        raise FileNotFoundError("fusion weight tree>0 but tree/evidence artifacts not loaded")
    if want["pref"] and state.pref is None:
        raise FileNotFoundError("fusion weight pref>0 but timestamped preference.npz not loaded")

    # The cache belongs to this fixed set of branch artifacts. Key on the
    # complete inputs and their order, never on a batch number or uid alone.
    # Different weights may reuse raw components when the active set matches.
    ppt = scores.detach().cpu().numpy().astype(np.float32, copy=False)
    key = None
    overhead = 0
    if state.cache_limit_bytes > 0:
        fields = (batch.uid, batch.as_of, batch.poi, batch.category, batch.loc, batch.valid)
        payload = tuple((tuple(t.shape), t.dtype, t.detach().cpu().numpy().tobytes()) for t in fields)
        trails = tuple(getattr(batch, "trail_id", None) or ())
        splits = tuple(getattr(batch, "split", None) or ())
        key = (need_depart, need_tree, need_pref, trails, splits, payload)
        overhead = sum(len(item[2]) for item in payload)
    cached = state.aux_cache.get(key) if key is not None else None
    if cached is not None:
        parts = {"ppt": ppt, **cached}
    else:
        uids = batch.uid.detach().cpu().numpy().astype(np.int64)
        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        last_poi, last_cat, last_xyz, last_xyz_valid = _batch_last_fields(batch)

        prefix_poi = prefix_cat = prefix_loc = prefix_valid = trail_ids = None
        if need_tree:
            prefix_poi, prefix_cat, prefix_loc, prefix_valid = _prefix_lists(batch)
            trail_ids = list(getattr(batch, "trail_id", None) or [f"batch-{i}" for i in range(uids.shape[0])])

        parts = state.components(
            ppt,
            uids=uids,
            last_poi=last_poi,
            last_cat=last_cat,
            as_of=as_of,
            last_xyz=last_xyz,
            last_xyz_valid=last_xyz_valid,
            want={
                "ppt": True,
                "depart": need_depart,
                "tree": need_tree,
                "pref": need_pref,
            },
            prefix_poi=prefix_poi,
            prefix_cat=prefix_cat,
            prefix_loc=prefix_loc,
            prefix_valid=prefix_valid,
            trail_ids=trail_ids,
        )
        if key is not None:
            aux = {k: v for k, v in parts.items() if k != "ppt"}
            size = overhead + sum(arr.nbytes for arr in aux.values())
            if state.cache_bytes + size <= state.cache_limit_bytes:
                state.aux_cache[key] = aux
                state.cache_bytes += size
    # Zero-weight branches must not appear in parts for combine when missing — strip zeros.
    active_parts = {k: parts[k] for k in parts if float(weights.get(k, 0.0)) > 0.0}
    fused = combine(active_parts, weights)
    out = torch.as_tensor(fused, device=scores.device, dtype=scores.dtype)
    if out.shape != scores.shape:
        raise ValueError(f"fused shape {tuple(out.shape)} != scores {tuple(scores.shape)}")
    return out
