"""City branch artifacts + fit/load helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.city_branch.bjtree import fit_tree, load_tree, predict_tree, save_tree
from src.city_branch.departure import DepartModel
from src.city_branch.events import build_depart_events, build_pref_events, estimate_poi_coords
from src.city_branch.place_evidence import (
    build_evidence_from_examples,
    load_evidence_meta,
    save_evidence_meta,
)
from src.city_branch.user_preference import UserPreference


def city_branch_enabled(cfg: dict) -> bool:
    return bool(cfg.get("use_tokyo_depart", False)) or bool(cfg.get("use_beijing_tree", False)) or bool(
        cfg.get("use_beijing_user_pref", False)
    )


def branch_dir_from_cfg(cfg: dict, data_dir: Path) -> Path:
    raw = cfg.get("city_branch_dir")
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (Path(data_dir) / p)
    return Path(data_dir) / "city_branch"


@dataclass
class CityBranchState:
    city: str
    depart: DepartModel | None = None
    tree: Any | None = None
    pref: UserPreference | None = None
    evidence: Any | None = None
    ppt_scale: float = 0.5
    use_depart: bool = False
    use_tree: bool = False
    use_pref: bool = False
    meta: dict = field(default_factory=dict)

    def predict_additions(
        self,
        *,
        uids: np.ndarray,
        last_poi: np.ndarray,
        last_cat: np.ndarray,
        as_of: np.ndarray,
        last_xyz: np.ndarray,
        last_xyz_valid: np.ndarray,
        prefix_poi: list[np.ndarray] | None = None,
        prefix_cat: list[np.ndarray] | None = None,
        prefix_loc: list[np.ndarray] | None = None,
        prefix_valid: list[np.ndarray] | None = None,
        trail_ids: list[str] | None = None,
    ) -> np.ndarray:
        """Return additive scores [B,V] (not including backbone z)."""
        bsz = int(uids.shape[0])
        n_poi = None
        if self.depart is not None:
            n_poi = self.depart.n_poi
        elif self.pref is not None:
            n_poi = self.pref.n_poi
        elif self.evidence is not None:
            n_poi = self.evidence.n_poi
        else:
            raise RuntimeError("city branch state is empty")
        add = np.zeros((bsz, int(n_poi)), dtype=np.float32)

        if self.use_depart and self.depart is not None:
            add = add + self.depart.predict_queries(
                uids, last_poi, last_cat, as_of, last_xyz, last_xyz_valid
            )

        if (self.use_tree or self.use_pref) and self.use_tree and self.tree is not None and self.evidence is not None:
            if prefix_poi is None or trail_ids is None:
                raise ValueError("Beijing tree needs prefix tensors and trail_ids")
            for i in range(bsz):
                feats = self.evidence.feature_matrix(
                    uid=int(uids[i]),
                    as_of=int(as_of[i]),
                    trail_id=str(trail_ids[i]),
                    prefix_poi=prefix_poi[i],
                    prefix_cat=prefix_cat[i],
                    prefix_loc=prefix_loc[i],
                    prefix_valid=prefix_valid[i],
                )
                add[i] = add[i] + predict_tree(self.tree, feats)

        if self.use_pref and self.pref is not None:
            add = add + self.pref.scores(uids)
        return add


def save_city_branch(state: CityBranchState, directory: Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta = {
        "city": state.city,
        "ppt_scale": state.ppt_scale,
        "use_depart": state.use_depart,
        "use_tree": state.use_tree,
        "use_pref": state.use_pref,
        **state.meta,
    }
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if state.depart is not None:
        state.depart.save(directory / "depart.npz")
    if state.pref is not None:
        state.pref.save(directory / "preference.npy")
    if state.tree is not None:
        save_tree(state.tree, directory / "tree.txt")
    if state.evidence is not None:
        save_evidence_meta(state.evidence, directory / "evidence.npz")


def load_city_branch(directory: Path, cfg: dict | None = None) -> CityBranchState:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    cfg = cfg or {}
    use_depart = bool(cfg.get("use_tokyo_depart", meta.get("use_depart", False)))
    use_tree = bool(cfg.get("use_beijing_tree", meta.get("use_tree", False)))
    use_pref = bool(cfg.get("use_beijing_user_pref", meta.get("use_pref", False)))
    state = CityBranchState(
        city=str(meta.get("city", "")),
        ppt_scale=float(cfg.get("tokyo_depart_ppt_scale", meta.get("ppt_scale", 0.5))),
        use_depart=use_depart,
        use_tree=use_tree,
        use_pref=use_pref,
        meta=meta,
    )
    if use_depart and (directory / "depart.npz").is_file():
        state.depart = DepartModel.load(directory / "depart.npz")
    if use_pref and (directory / "preference.npy").is_file():
        state.pref = UserPreference.load(directory / "preference.npy")
    if (use_tree or use_pref) and (directory / "evidence.npz").is_file():
        state.evidence = load_evidence_meta(directory / "evidence.npz")
    if use_tree and (directory / "tree.txt").is_file():
        state.tree = load_tree(directory / "tree.txt")
    return state


def fit_city_branch(
    *,
    city: str,
    train_examples: list[dict],
    n_poi: int,
    n_user: int,
    n_cat_in: int,
    utc_offset_hours: float,
    out_dir: Path,
    fit_depart: bool = False,
    fit_tree: bool = False,
    fit_pref: bool = False,
    ppt_scale: float = 0.5,
    seed: int = 0,
) -> CityBranchState:
    out_dir = Path(out_dir)
    state = CityBranchState(
        city=city,
        ppt_scale=ppt_scale,
        use_depart=fit_depart,
        use_tree=fit_tree,
        use_pref=fit_pref,
    )
    if fit_depart:
        events = build_depart_events(train_examples, utc_offset_hours=utc_offset_hours)
        depart = DepartModel(n_poi, n_user, n_cat_in, utc_offset_hours=utc_offset_hours)
        xyz, valid = estimate_poi_coords(train_examples, n_poi)
        depart.set_poi_coords(xyz, valid)
        info = depart.fit(events)
        state.depart = depart
        state.meta["depart_fit"] = info
    if fit_tree or fit_pref:
        evidence = build_evidence_from_examples(
            train_examples, n_poi=n_poi, n_cat_in=n_cat_in, utc_offset_hours=utc_offset_hours
        )
        state.evidence = evidence
    if fit_tree:
        booster = fit_tree(state.evidence, train_examples, seed=seed)
        state.tree = booster
        state.meta["tree_fit"] = {"num_trees": 100}
    if fit_pref:
        pref = UserPreference(n_user, n_poi)
        info = pref.fit(build_pref_events(train_examples))
        state.pref = pref
        state.meta["pref_fit"] = info
    save_city_branch(state, out_dir)
    return state
