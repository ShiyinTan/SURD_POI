"""City branch artifacts + fit/load helpers (Unified weighted fusion)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.city_branch.bjtree import fit_tree as train_tree, load_tree, predict_tree, save_tree
from src.city_branch.departure import DepartModel
from src.city_branch.causal import TIME_POLICY, CausalDepart, CausalPreference, train_visits, validate_history
from src.city_branch.fusion_weights import active_branches, read_weights, validate
from src.city_branch.place_evidence import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    build_evidence_from_examples,
    load_evidence_meta,
    load_place_table,
    save_evidence_meta,
)
from src.city_branch.user_preference import UserPreference

ROOT = Path(__file__).resolve().parents[2]


def resolve_fusion_weights(cfg: dict) -> dict[str, float] | None:
    """Return validated weights when city fusion is active; else None.

    Priority:
      1. use_city_fusion + city_fusion_mix / city_fusion_weights
      2. legacy use_tokyo_depart → tokyo preset
      3. legacy use_beijing_tree / use_beijing_user_pref → beijing preset
    """
    if bool(cfg.get("use_city_fusion", False)):
        if cfg.get("city_fusion_mix") is not None:
            return read_weights({"mix": cfg["city_fusion_mix"]})
        raw = cfg.get("city_fusion_weights")
        if raw is None:
            # default shared when master switch on
            return read_weights(ROOT / "configs" / "fusion" / "shared.yaml")
        if isinstance(raw, dict):
            return read_weights(raw if "weights" in raw or "mix" in raw else {"weights": raw})
        path = Path(str(raw))
        if not path.is_absolute():
            cand = ROOT / path
            path = cand if cand.is_file() else path
        return read_weights(path)
    # Legacy Architecture-style flags → Unified presets
    if bool(cfg.get("use_tokyo_depart", False)):
        scale = float(cfg.get("tokyo_depart_ppt_scale", 0.5))
        return validate({"ppt": scale, "depart": 1.0, "tree": 0.0, "pref": 0.0})
    if bool(cfg.get("use_beijing_tree", False)) or bool(cfg.get("use_beijing_user_pref", False)):
        return validate(
            {
                "ppt": 1.0,
                "depart": 0.0,
                "tree": 1.0 if bool(cfg.get("use_beijing_tree", False)) else 0.0,
                "pref": 1.0 if bool(cfg.get("use_beijing_user_pref", False)) else 0.0,
            }
        )
    return None


def city_branch_enabled(cfg: dict) -> bool:
    return resolve_fusion_weights(cfg) is not None


def branch_dir_from_cfg(cfg: dict, data_dir: Path) -> Path:
    raw = cfg.get("city_branch_dir")
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (Path(data_dir) / p)
    return Path(data_dir) / "city_branch"


@dataclass
class CityBranchState:
    city: str
    depart: CausalDepart | DepartModel | None = None
    tree: Any | None = None
    pref: CausalPreference | UserPreference | None = None
    evidence: Any | None = None
    ppt_scale: float = 0.5
    use_depart: bool = False
    use_tree: bool = False
    use_pref: bool = False
    meta: dict = field(default_factory=dict)

    # Enabled only by the multi-epoch trainer. Never serialize scores or
    # retain PPT logits. A new state gets a new cache, even for the same city.
    cache_limit_bytes: int = field(default=0, repr=False, compare=False)
    cache_bytes: int = field(default=0, init=False, repr=False, compare=False)
    aux_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def n_poi(self) -> int:
        if self.depart is not None:
            return int(self.depart.n_poi)
        if self.pref is not None:
            return int(self.pref.n_poi)
        if self.evidence is not None:
            return int(self.evidence.n_poi)
        raise RuntimeError("city branch state is empty")

    def components(
        self,
        ppt: np.ndarray,
        *,
        uids: np.ndarray,
        last_poi: np.ndarray,
        last_cat: np.ndarray,
        as_of: np.ndarray,
        last_xyz: np.ndarray,
        last_xyz_valid: np.ndarray,
        want: dict[str, bool],
        prefix_poi: list[np.ndarray] | None = None,
        prefix_cat: list[np.ndarray] | None = None,
        prefix_loc: list[np.ndarray] | None = None,
        prefix_valid: list[np.ndarray] | None = None,
        trail_ids: list[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Return aligned score matrices for active branches (ppt always provided)."""
        parts: dict[str, np.ndarray] = {"ppt": np.asarray(ppt, dtype=np.float32)}
        bsz = int(uids.shape[0])
        n_poi = self.n_poi()
        if parts["ppt"].shape != (bsz, n_poi):
            raise ValueError(f"ppt shape {parts['ppt'].shape} != {(bsz, n_poi)}")

        if want.get("depart") and self.depart is not None:
            parts["depart"] = self.depart.predict_queries(
                uids, last_poi, last_cat, as_of, last_xyz, last_xyz_valid
            )
        if want.get("tree") and self.tree is not None and self.evidence is not None:
            if prefix_poi is None or trail_ids is None:
                raise ValueError("tree branch needs prefix tensors and trail_ids")
            tree_scores = np.zeros((bsz, n_poi), dtype=np.float32)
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
                tree_scores[i] = predict_tree(self.tree, feats)
            parts["tree"] = tree_scores
        if want.get("pref") and self.pref is not None:
            if isinstance(self.pref, CausalPreference):
                parts["pref"] = self.pref.scores(uids, as_of)
            else:
                # Low-level callers can inject a standalone table for formula tests.
                parts["pref"] = self.pref.scores(uids)
        return parts

    def predict_additions(self, **kwargs) -> np.ndarray:
        """Backward-compatible sum of enabled auxiliaries (no ppt). Prefer components+combine. """
        bsz = int(kwargs["uids"].shape[0])
        add = np.zeros((bsz, self.n_poi()), dtype=np.float32)
        want = {"depart": self.use_depart, "tree": self.use_tree, "pref": self.use_pref, "ppt": False}
        dummy = np.zeros((bsz, self.n_poi()), dtype=np.float32)
        parts = self.components(dummy, want=want, **kwargs)
        for key in ("depart", "tree", "pref"):
            if key in parts:
                add = add + parts[key]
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
    if state.depart is not None:
        if not isinstance(state.depart, CausalDepart):
            raise ValueError("refusing to save a static Depart table")
        state.depart.save(directory / "depart.npz")
    if state.pref is not None:
        if not isinstance(state.pref, CausalPreference):
            raise ValueError("refusing to save a static preference table")
        state.pref.save(directory / "preference.npz")
    if state.tree is not None:
        save_tree(state.tree, directory / "tree.txt")
    if state.evidence is not None:
        save_evidence_meta(state.evidence, directory / "evidence.npz")
    (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def load_city_branch(directory: Path, cfg: dict | None = None) -> CityBranchState:
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    cfg = cfg or {}
    weights = resolve_fusion_weights(cfg)
    if weights is not None:
        want = active_branches(weights)
        use_depart, use_tree, use_pref = want["depart"], want["tree"], want["pref"]
    else:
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
    # Never load the former full-period tables, even for legacy config flags.
    if use_depart or use_pref:
        validate_history(cfg)
        for name, active in (("depart", use_depart), ("preference", use_pref)):
            if active and not (directory / f"{name}.npz").is_file():
                raise ValueError(
                    f"missing timestamped {name} in {directory}; "
                    "rerun scripts/fit_city_branch.py --depart --pref"
                )
    if use_depart:
        state.depart = CausalDepart.load(directory / "depart.npz")
    if use_pref:
        state.pref = CausalPreference.load(directory / "preference.npz")
    if use_depart and use_pref:
        # Both branches must describe the same training visits, including ties.
        # Depart is chronological, Pref stores the original per-trail SGD order.
        d, m = state.depart, state.pref
        pref_by_time = m.visits[np.argsort(m.visits["time"], kind="stable")]
        if (d.n_user, d.n_poi) != (m.n_user, m.n_poi) or any(
            not np.array_equal(d.visits[field], pref_by_time[field]) for field in ("time", "uid", "y")
        ):
            raise ValueError("Depart/Pref training visits differ; rerun scripts/fit_city_branch.py --depart --pref")
    if (directory / "evidence.npz").is_file():
        state.evidence = load_evidence_meta(directory / "evidence.npz")
    if (directory / "tree.txt").is_file():
        meta_ver = meta.get("feature_version")
        ev_ver = getattr(state.evidence, "feature_version", None) if state.evidence else None
        if meta_ver is not None and ev_ver is not None and int(meta_ver) != int(ev_ver):
            raise ValueError(
                f"refuse mixed artifacts: meta feature_version={meta_ver} "
                f"vs evidence feature_version={ev_ver}; wipe city_branch and refit"
            )
        if use_tree and ev_ver is not None and int(ev_ver) != int(FEATURE_VERSION):
            raise ValueError(
                f"evidence feature_version={ev_ver} != {FEATURE_VERSION}; refit tree+evidence"
            )
        try:
            state.tree = load_tree(directory / "tree.txt")
        except ImportError:
            if use_tree:
                raise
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
    weights: dict[str, float] | None = None,
    max_trails: int | None = None,
    place_xyz: np.ndarray | None = None,
    place_xyz_valid: np.ndarray | None = None,
    place_cat: np.ndarray | None = None,
    vocab_fingerprint: str | None = None,
    signals_path: Path | str | None = None,
) -> CityBranchState:
    out_dir = Path(out_dir)
    if weights is not None:
        want = active_branches(weights)
        fit_depart = fit_depart or want["depart"]
        fit_tree = fit_tree or want["tree"]
        fit_pref = fit_pref or want["pref"]
    state = CityBranchState(
        city=city,
        ppt_scale=ppt_scale,
        use_depart=fit_depart,
        use_tree=fit_tree,
        use_pref=fit_pref,
    )
    if fit_depart or fit_pref:
        visits = train_visits(train_examples, n_poi, utc_offset_hours)
        if vocab_fingerprint is not None:
            state.meta["vocab_fingerprint"] = str(vocab_fingerprint)
        if fit_depart:
            state.depart = CausalDepart(visits, n_user, n_poi, n_cat_in, utc_offset_hours)
            state.meta["depart_fit"] = dict(time_policy=TIME_POLICY, events=len(visits), epochs=1)
        if fit_pref:
            state.pref = CausalPreference(visits, n_user, n_poi)
            state.meta["pref_fit"] = dict(time_policy=TIME_POLICY, events=len(visits), epochs=9)
    if (fit_depart or fit_pref) and not fit_tree and (out_dir / "meta.json").is_file():
        # An in-place D/M upgrade must leave an existing Tree and its metadata intact.
        old = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        if old.get("city") != city or (
            vocab_fingerprint and old.get("vocab_fingerprint") not in (None, vocab_fingerprint)
        ):
            raise ValueError("city or vocabulary changed; use a new branch directory")
        # Also support upgrading one branch at a time, without re-enabling
        # an old, static artifact merely because it remains on disk.
        for name, fitting, filename in (("depart", fit_depart, "depart.npz"),
                                        ("pref", fit_pref, "preference.npz")):
            info = old.get(f"{name}_fit") or {}
            if not fitting and info.get("time_policy") == TIME_POLICY and (out_dir / filename).is_file():
                state.meta[f"{name}_fit"] = info
                state.meta[f"use_{name}"] = bool(old.get(f"use_{name}", False))
        if (out_dir / "tree.txt").is_file() and (out_dir / "evidence.npz").is_file():
            for key in ("feature_version", "feature_names", "n_checkins", "n_transfers",
                        "n_starts", "n_ends", "tree_fit", "vocab_fingerprint"):
                if key in old:
                    state.meta[key] = old[key]
            state.meta["use_tree"] = bool(old.get("use_tree", False))
    if fit_tree:
        if signals_path is not None and place_xyz is None:
            place_xyz, place_xyz_valid, place_cat = load_place_table(
                Path(signals_path), n_poi=n_poi, n_cat_in=n_cat_in
            )
        evidence = build_evidence_from_examples(
            train_examples,
            n_poi=n_poi,
            n_cat_in=n_cat_in,
            utc_offset_hours=utc_offset_hours,
            place_xyz=place_xyz,
            place_xyz_valid=place_xyz_valid,
            place_cat=place_cat,
        )
        state.evidence = evidence
        state.meta["feature_version"] = int(FEATURE_VERSION)
        state.meta["feature_names"] = list(FEATURE_NAMES)
        state.meta["n_checkins"] = len(evidence.checkins)
        state.meta["n_transfers"] = len(evidence.transfers)
        state.meta["n_starts"] = sum(1 for c in evidence.checkins if c.is_start)
        state.meta["n_ends"] = sum(1 for c in evidence.checkins if c.is_end)
        if vocab_fingerprint is not None:
            state.meta["vocab_fingerprint"] = str(vocab_fingerprint)
    if fit_tree:
        from src.city_branch.bjtree import select_last_transfer_examples

        selected = select_last_transfer_examples(train_examples, max_trails=max_trails)
        booster = train_tree(
            state.evidence, train_examples, seed=seed, max_trails=max_trails
        )
        state.tree = booster
        state.meta["tree_fit"] = {
            "num_trees": 100,
            "n_trails": len(selected),
            "max_trails": max_trails,
            "sort": ["as_of", "event_key"],
            "feature_version": int(FEATURE_VERSION),
        }
    if weights is not None:
        state.meta["fusion_weights"] = dict(weights)
    save_city_branch(state, out_dir)
    return state
