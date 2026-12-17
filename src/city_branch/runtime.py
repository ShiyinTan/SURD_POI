"""Apply city-branch additions onto backbone scores z."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.city_branch.fusion import CityBranchState
from src.model.score_residual import true_last_output_ids


def _batch_last_fields(batch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """last_poi (out id/-1), last_cat (input id), last_xyz [B,3], last_xyz_valid [B]."""
    last = true_last_output_ids(batch.poi, batch.valid).detach().cpu().numpy()
    bsz = int(batch.poi.shape[0])
    last_cat = np.zeros(bsz, dtype=np.int64)
    last_xyz = np.zeros((bsz, 3), dtype=np.float32)
    last_xyz_valid = np.zeros(bsz, dtype=np.bool_)
    poi = batch.poi.detach().cpu().numpy()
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
        _ = poi  # silence lint; last from true_last_output_ids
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
        # right-aligned history in collate — take only valid steps in order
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
    """Combine backbone z with city branches.

    Tokyo:  s = D + scale * z
    Beijing: s = z + F + M
    """
    if state is None:
        return scores
    use_depart = bool(cfg.get("use_tokyo_depart", False)) and state.depart is not None
    use_tree = bool(cfg.get("use_beijing_tree", False)) and state.tree is not None
    use_pref = bool(cfg.get("use_beijing_user_pref", False)) and state.pref is not None
    if not (use_depart or use_tree or use_pref):
        return scores

    uids = batch.uid.detach().cpu().numpy().astype(np.int64)
    as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
    last_poi, last_cat, last_xyz, last_xyz_valid = _batch_last_fields(batch)

    trail_ids = None
    prefix_poi = prefix_cat = prefix_loc = prefix_valid = None
    if use_tree:
        prefix_poi, prefix_cat, prefix_loc, prefix_valid = _prefix_lists(batch)
        # trail_id not on Batch — use raw_user_key placeholder? Prefer attribute if present.
        if hasattr(batch, "trail_id"):
            trail_ids = list(batch.trail_id)
        else:
            # Fallback: unique synthetic trails per row (weakens peer/trail filters).
            trail_ids = [f"batch-{i}" for i in range(int(uids.shape[0]))]

    state.use_depart = use_depart
    state.use_tree = use_tree
    state.use_pref = use_pref
    add = state.predict_additions(
        uids=uids,
        last_poi=last_poi,
        last_cat=last_cat,
        as_of=as_of,
        last_xyz=last_xyz,
        last_xyz_valid=last_xyz_valid,
        prefix_poi=prefix_poi,
        prefix_cat=prefix_cat,
        prefix_loc=prefix_loc,
        prefix_valid=prefix_valid,
        trail_ids=trail_ids,
    )
    add_t = torch.as_tensor(add, device=scores.device, dtype=scores.dtype)
    if add_t.shape != scores.shape:
        raise ValueError(f"city branch shape {tuple(add_t.shape)} != scores {tuple(scores.shape)}")

    scale = float(cfg.get("tokyo_depart_ppt_scale", state.ppt_scale if state.ppt_scale else 0.5))
    if use_depart:
        # s = D + scale * z  (D already in add)
        return add_t + scale * scores
    # Beijing: s = z + F + M
    return scores + add_t
