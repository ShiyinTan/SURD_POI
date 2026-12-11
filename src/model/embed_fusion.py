"""Optional transition mass fused into source embeds / gate synergy blocks.

Each EMBED_FUSION_FLAGS entry is independent and default-off. Features come from
the attached SignalIndex with unix time <= sample as_of (target excluded).
"""

import numpy as np
import torch
import torch.nn as nn

from src.data.signals import (
    DEFAULT_EMBED_TOPK,
    DEFAULT_LOC_CELL_DEG,
    EMBED_FUSION_FLAGS,
    LOC_CELL_MOD,
    embed_fusion_enabled,
    loc_cell_id,
)


def _weighted_sum(embedding, ids, weights, device, dtype):
    if ids.size == 0:
        return None
    idx = torch.as_tensor(ids, device=device, dtype=torch.long)
    w = torch.as_tensor(weights, device=device, dtype=dtype).unsqueeze(-1)
    return (embedding(idx) * w).sum(dim=0)


class TransitionEmbedFusion(nn.Module):
    """Add causal transition aggregates into P/C/L tokens and PC/PL synergy."""

    def __init__(self, cfg, n_poi_in, n_category_in, d_model, interaction_dim):
        super().__init__()
        self.use = {flag: bool(cfg.get(flag, False)) for flag in EMBED_FUSION_FLAGS}
        if not any(self.use.values()):
            raise ValueError("TransitionEmbedFusion needs at least one embed flag on")
        self.topk = int(cfg.get("embed_topk", DEFAULT_EMBED_TOPK) or DEFAULT_EMBED_TOPK)
        self.use_soft_embed_topk = bool(cfg.get("use_soft_embed_topk", False))
        self.soft_embed_temp = float(cfg.get("soft_embed_temp", 1.0) or 1.0)
        self.loc_cell_deg = float(cfg.get("loc_cell_deg", DEFAULT_LOC_CELL_DEG) or DEFAULT_LOC_CELL_DEG)
        self.edge_dropout = float(cfg.get("graph_edge_dropout", 0.0) or 0.0)
        self.d_model = int(d_model)
        self.interaction_dim = int(interaction_dim)
        self._topk_kwargs = {
            "k": self.topk,
            "soft": self.use_soft_embed_topk,
            "soft_temp": self.soft_embed_temp,
        }
        # Discrete loc cells (hashed). Padding idx 0 unused; cells are 0..MOD-1 shifted +1.
        self.cell_embed = nn.Embedding(LOC_CELL_MOD + 1, self.d_model, padding_idx=0)
        nn.init.normal_(self.cell_embed.weight, std=0.02)
        self.cell_embed.weight.data[0].zero_()
        self.proj_p = nn.Linear(self.d_model, self.d_model) if self.use["use_embed_poi_transition"] else None
        self.proj_c = nn.Linear(self.d_model, self.d_model) if self.use["use_embed_cat_transition"] else None
        self.proj_l = nn.Linear(self.d_model, self.d_model) if self.use["use_embed_loc_transition"] else None
        self.proj_pc = (
            nn.Linear(self.d_model, self.interaction_dim) if self.use["use_embed_poi_cat_synergy"] else None
        )
        self.proj_pl = (
            nn.Linear(self.d_model, self.interaction_dim) if self.use["use_embed_poi_loc_synergy"] else None
        )
        for proj in (self.proj_p, self.proj_c, self.proj_l, self.proj_pc, self.proj_pl):
            if proj is not None:
                nn.init.zeros_(proj.bias)
                nn.init.xavier_uniform_(proj.weight, gain=0.1)

    def token_deltas(self, batch, encoder, index):
        """Return dict P/C/L -> [B, T, D] deltas (zeros where unused/invalid)."""
        device = batch.poi.device
        dtype = encoder.poi.weight.dtype
        bsz, length = batch.poi.shape
        zeros = torch.zeros(bsz, length, self.d_model, device=device, dtype=dtype)
        out = {"P": zeros, "C": zeros.clone(), "L": zeros.clone()}
        if index is None:
            return out

        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        poi = batch.poi.detach().cpu().numpy().astype(np.int64)
        cat = batch.category.detach().cpu().numpy().astype(np.int64)
        valid = batch.valid.detach().cpu().numpy()
        loc = batch.loc.detach().cpu().numpy()
        cache = {}

        def cached(key, build):
            hit = cache.get(key)
            if hit is not None:
                return hit
            value = build()
            cache[key] = value
            return value

        need_p = self.use["use_embed_poi_transition"]
        need_c = self.use["use_embed_cat_transition"]
        need_l = self.use["use_embed_loc_transition"]
        if not (need_p or need_c or need_l):
            return out

        delta_p = out["P"]
        delta_c = out["C"]
        delta_l = out["L"]
        for row in range(bsz):
            stamp = int(as_of[row])
            for step in range(length):
                if not valid[row, step]:
                    continue
                if need_p:
                    src_in = int(poi[row, step])
                    src = src_in - 2 if src_in >= 2 else -1
                    if 0 <= src < index.n_poi:

                        def build_p(src=src, stamp=stamp):
                            return index.topk_poi_transition(stamp, src, **self._topk_kwargs)

                        ids, weights = cached(("p", stamp, src, int(self.use_soft_embed_topk)), build_p)
                        if ids.size:
                            emb_ids = ids + 2
                            vec = _weighted_sum(encoder.poi, emb_ids, weights, device, dtype)
                            if vec is not None:
                                delta_p[row, step] = self.proj_p(vec)
                if need_c:
                    src_cat = int(cat[row, step])
                    # category input uses padding; SignalIndex categories are 0-based.
                    cat_idx = src_cat - 2 if src_cat >= 2 else -1
                    if cat_idx >= 0:

                        def build_c(cat_idx=cat_idx, stamp=stamp):
                            return index.topk_cat_cat(stamp, cat_idx, **self._topk_kwargs)

                        ids, weights = cached(("c", stamp, cat_idx, int(self.use_soft_embed_topk)), build_c)
                        # Map category index back to embedding rows ( +2 for specials).
                        if ids.size:
                            emb_ids = ids + 2
                            vec = _weighted_sum(encoder.category, emb_ids, weights, device, dtype)
                            if vec is not None:
                                delta_c[row, step] = self.proj_c(vec)
                if need_l:
                    src_in = int(poi[row, step])
                    src = src_in - 2 if src_in >= 2 else -1
                    cell = int(index.poi_cell[src]) if 0 <= src < index.n_poi else -1
                    if cell < 0 and float(loc[row, step, 6]) >= 0.5:
                        x, y, z = loc[row, step, :3]
                        z = float(np.clip(z, -1.0, 1.0))
                        lat = float(np.degrees(np.arcsin(z)))
                        lon = float(np.degrees(np.arctan2(y, x)))
                        cell = loc_cell_id(lat, lon, deg=self.loc_cell_deg)
                    if cell >= 0:

                        def build_l(cell=cell, stamp=stamp):
                            return index.topk_loc_loc(stamp, cell, **self._topk_kwargs)

                        ids, weights = cached(("l", stamp, cell, int(self.use_soft_embed_topk)), build_l)
                        if ids.size:
                            emb_ids = ids + 1  # shift for padding idx 0
                            vec = _weighted_sum(self.cell_embed, emb_ids, weights, device, dtype)
                            if vec is not None:
                                delta_l[row, step] = self.proj_l(vec)
        if self.training and self.edge_dropout > 0.0:
            keep = 1.0 - self.edge_dropout
            for key in ("P", "C", "L"):
                mask = (torch.rand(bsz, length, 1, device=device, dtype=dtype) < keep).to(dtype)
                out[key] = out[key] * mask
        return out

    def synergy_deltas(self, batch, encoder, index):
        """Return optional PC/PL additives in interaction_dim for the last valid step."""
        device = batch.poi.device
        dtype = encoder.poi.weight.dtype
        bsz = batch.poi.shape[0]
        out = {}
        if index is None:
            return out
        need_pc = self.use["use_embed_poi_cat_synergy"]
        need_pl = self.use["use_embed_poi_loc_synergy"]
        if not (need_pc or need_pl):
            return out

        as_of = batch.as_of.detach().cpu().numpy().astype(np.int64)
        poi = batch.poi.detach().cpu().numpy().astype(np.int64)
        valid = batch.valid.detach().cpu().numpy()
        if need_pc:
            out["PC"] = torch.zeros(bsz, self.interaction_dim, device=device, dtype=dtype)
        if need_pl:
            out["PL"] = torch.zeros(bsz, self.interaction_dim, device=device, dtype=dtype)

        for row in range(bsz):
            steps = np.flatnonzero(valid[row])
            if steps.size == 0:
                continue
            last = int(steps[-1])
            src_in = int(poi[row, last])
            src = src_in - 2 if src_in >= 2 else -1
            stamp = int(as_of[row])
            if not (0 <= src < index.n_poi):
                continue
            if need_pc:
                ids, weights = index.topk_poi_cat(stamp, src, **self._topk_kwargs)
                if ids.size:
                    emb_ids = ids + 2
                    vec = _weighted_sum(encoder.category, emb_ids, weights, device, dtype)
                    if vec is not None:
                        out["PC"][row] = self.proj_pc(vec)
            if need_pl:
                ids, weights = index.topk_poi_loc(stamp, src, **self._topk_kwargs)
                if ids.size:
                    emb_ids = ids + 1
                    vec = _weighted_sum(self.cell_embed, emb_ids, weights, device, dtype)
                    if vec is not None:
                        out["PL"][row] = self.proj_pl(vec)
        return out


def build_embed_fusion(cfg, n_poi_in, n_category_in, d_model, interaction_dim):
    if not embed_fusion_enabled(cfg):
        return None
    return TransitionEmbedFusion(cfg, n_poi_in, n_category_in, d_model, interaction_dim)
