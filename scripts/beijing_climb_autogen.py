#!/usr/bin/env python3
"""Beijing climb autogen: structural overlays on Top-K Acc@1 bases (seed=0).

Policy (2026-12-11 structural wave):
  - Deduplicate Top-10 seed=0 settings into distinct base configs.
  - Each candidate = one base + one structural change (defaults off globally).
  - Hyperparam probes capped at <10% of autogen budget.
  - No multi-seed / seed-scan waves.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "beijing"
RESULTS = ROOT / "results" / "beijing"
CLIMB = RESULTS / "climb_history.csv"
STHGCN = (0.453, 0.640, 0.552)

DEFAULT_LEAD = {
    "train": "bjt-knn-distancekm-7p0",
    "causal_all": "tt-l015-b96-ig-catcat-l01-causal-all-unified",
}
FALLBACK_TRAIN_LEAD = "bjt-1p0em5-lr-0p0028"
TOP_BASES_N = 10

# Pure hyper knobs — minority budget only.
HYPER_KNOBS = [
    ("lr", ["0.0020", "0.0028", "0.0035"]),
    ("lambda_surd", ["0.06", "0.08", "0.10"]),
    ("batch_size", ["64", "96"]),
    ("dropout", ["0.05", "0.10"]),
    ("weight_decay", ["1.0e-5", "5.0e-5"]),
]

# Keys ignored when fingerprinting "same base structure".
_HYPER_FP_KEYS = {
    "lr",
    "lambda_surd",
    "batch_size",
    "dropout",
    "weight_decay",
    "early_stop_patience",
    "epochs",
    "seed",
    "notes",
}

# Structural recipes: new code-backed + existing graph/arch/fuse/signal flags.
STRUCTURAL_RECIPES: list[tuple[str, dict[str, str]]] = [
    # Contrastive / aug / ML structure
    ("cl-infonce", {"contrastive_weight": "0.05", "traj_aug": "mask", "traj_aug_p": "0.15"}),
    ("cl-infonce-strong", {"contrastive_weight": "0.10", "traj_aug": "crop", "traj_aug_p": "0.2"}),
    ("aug-mask", {"traj_aug": "mask", "traj_aug_p": "0.15"}),
    ("aug-crop", {"traj_aug": "crop", "traj_aug_p": "0.2"}),
    ("aug-reorder", {"traj_aug": "reorder", "traj_aug_p": "0.0"}),
    ("aug-dropout", {"traj_aug": "dropout", "traj_aug_p": "0.15"}),
    ("lsmooth-01", {"label_smoothing": "0.05"}),
    ("lsmooth-02", {"label_smoothing": "0.1"}),
    ("logit-temp08", {"logit_temp": "0.8"}),
    ("logit-temp12", {"logit_temp": "1.2"}),
    ("ema", {"use_ema": "true", "ema_decay": "0.999"}),
    ("ema-swa", {"use_ema": "true", "ema_decay": "0.995", "use_swa": "true"}),
    # Graph structure
    ("graph-mh-hops3", {"use_multihop_norm": "true", "multihop_norm_hops": "3", "multihop_norm_gamma": "0.4"}),
    ("graph-ugraph", {"use_user_graph_embed": "true"}),
    ("graph-collab", {"use_collab": "true"}),
    ("graph-ppr", {"use_ppr": "true"}),
    ("graph-edgedrop", {"graph_edge_dropout": "0.1", "use_embed_poi_transition": "true"}),
    ("graph-knn", {"use_knn": "true"}),
    ("graph-trans-decay", {"use_transition": "true", "use_transition_decay": "true"}),
    # Info injection / fusion
    ("fuse-poitrans", {"use_embed_poi_transition": "true"}),
    ("fuse-pc-syn", {"use_embed_poi_cat_synergy": "true"}),
    ("fuse-pl-syn", {"use_embed_poi_loc_synergy": "true"}),
    ("fuse-all-trans", {
        "use_embed_poi_transition": "true",
        "use_embed_cat_transition": "true",
        "use_embed_loc_transition": "true",
    }),
    ("sig-session", {"use_session": "true"}),
    ("sig-transition", {"use_transition": "true"}),
    ("sig-timepop", {"use_time_popularity": "true", "use_popularity": "false"}),
    ("sig-catwalk", {"use_cat_walk": "true"}),
    ("sig-tfidf", {"use_tfidf": "true"}),
    ("fusion-gate", {"fusion_mode": "gate"}),
    ("fusion-residual", {"fusion_mode": "residual"}),
    ("fusion-film", {"fusion_mode": "film"}),
    # Encoder structure
    ("arch-layers3", {"encoder_layers": "3"}),
    ("arch-layers4", {"encoder_layers": "4"}),
    ("arch-heads8", {"attention_heads": "8"}),
    ("arch-ffn192", {"ffn_dim": "192"}),
    ("arch-ffn256", {"ffn_dim": "256"}),
    ("arch-edim64", {"encoder_dim": "64", "attention_heads": "4"}),
    ("arch-hist40", {"max_history": "40"}),
    ("arch-user-gnn", {"user_mode": "gnn", "user_gnn_hops": "2"}),
]

# Back-compat alias used by older callers.
METHOD_RECIPES = STRUCTURAL_RECIPES

HYPER_BUDGET_FRAC = 0.08
_BOOL_TRUE = {"true", "True", "yes", "1"}


def _f(x, default=float("nan")):
    try:
        return float(x)
    except Exception:
        return default


def _is_causal(cfg: dict, setting: str) -> bool:
    ctx = str(cfg.get("test_context") or "")
    if ctx == "causal_all":
        return True
    return "causal-all" in setting and "sanity" not in setting


def _looks_like_seed_scan(name: str) -> bool:
    if name.startswith(("bjt-ms-", "bjc-ms-")) or "topseed" in name:
        return True
    if "-wave" in name and "-seed-" in name:
        return True
    return re_search_seed_nonzero(name)


def re_search_seed_nonzero(name: str) -> bool:
    m = re.search(r"-seed-?(\d+)$", name)
    if not m:
        m = re.search(r"-seed(\d+)$", name)
    if not m:
        return False
    return int(m.group(1)) != 0


def _parse_setting_yaml(name: str) -> dict[str, str]:
    path = CFG / f"{name}.yaml"
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw or raw.startswith("notes"):
            continue
        key, _, val = raw.partition(":")
        key = key.strip()
        val = val.strip()
        if key and not key.startswith("-"):
            out[key] = val
    return out


def _structure_fingerprint(kv: dict[str, str]) -> str:
    parts = []
    for key in sorted(kv):
        if key in _HYPER_FP_KEYS:
            continue
        parts.append(f"{key}={kv[key]}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _load_ok_rows() -> list[dict]:
    rows = []
    if not CLIMB.is_file():
        return rows
    with CLIMB.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "ok":
                continue
            setting = row.get("setting") or ""
            if _looks_like_seed_scan(setting):
                continue
            a1 = _f(row.get("test_acc@1"))
            a5 = _f(row.get("test_acc@5"))
            n5 = _f(row.get("test_ndcg@5"))
            if a1 != a1:
                continue
            cfg = {}
            run = RESULTS / setting / "run.json"
            if run.is_file():
                try:
                    rep = json.loads(run.read_text(encoding="utf-8"))
                    if isinstance(rep.get("config"), dict):
                        cfg = rep["config"]
                except json.JSONDecodeError:
                    pass
            rows.append(
                {
                    "setting": setting,
                    "a1": a1,
                    "a5": a5,
                    "n5": n5,
                    "causal": _is_causal(cfg, setting),
                    "config": cfg,
                }
            )
    return rows


def pick_lead(group: str) -> dict:
    rows = _load_ok_rows()
    if group == "causal_all":
        pool = [r for r in rows if r["causal"] and "unified" in r["setting"]]
        if not pool:
            pool = [r for r in rows if r["causal"] and "sanity" not in r["setting"]]
    else:
        pool = [r for r in rows if not r["causal"]]
    if not pool:
        name = DEFAULT_LEAD[group]
        if group == "train" and not (CFG / f"{name}.yaml").is_file():
            name = FALLBACK_TRAIN_LEAD
        return {"setting": name, "a1": float("nan"), "a5": float("nan"), "n5": float("nan"), "config": {}}
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))


def pick_top_bases(group: str = "train", n: int = TOP_BASES_N) -> list[dict]:
    """Distinct structural bases from top Acc@1 seed=0 settings."""
    rows = _load_ok_rows()
    pool = [r for r in rows if (r["causal"] if group == "causal_all" else not r["causal"])]
    pool.sort(key=lambda r: (r["a1"], r["n5"], r["a5"]), reverse=True)
    out: list[dict] = []
    seen_fp: set[str] = set()
    preferred = [
        "bjt-knn-distancekm-7p0",
        "bjt-1p0em5-lr-0p0028",
        "bjt-m-fuse-pc-syn",
        "bjt-m-fuse-loctrans",
    ]
    for name in preferred:
        kv = _parse_setting_yaml(name)
        if not kv:
            continue
        fp = _structure_fingerprint(kv)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        hit = next((r for r in pool if r["setting"] == name), None)
        out.append(
            {
                "setting": name,
                "a1": hit["a1"] if hit else float("nan"),
                "a5": hit["a5"] if hit else float("nan"),
                "n5": hit["n5"] if hit else float("nan"),
                "kv": kv,
                "fp": fp,
            }
        )
    for r in pool:
        if len(out) >= n:
            break
        kv = _parse_setting_yaml(r["setting"])
        if not kv:
            continue
        fp = _structure_fingerprint(kv)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        out.append({**r, "kv": kv, "fp": fp})
    if not out:
        lead = pick_lead(group)
        kv = _parse_setting_yaml(lead["setting"]) or _parse_setting_yaml(FALLBACK_TRAIN_LEAD)
        name = lead["setting"] if kv else FALLBACK_TRAIN_LEAD
        if not kv:
            kv = _parse_setting_yaml(FALLBACK_TRAIN_LEAD)
        out.append({"setting": name, "a1": lead.get("a1"), "kv": kv, "fp": _structure_fingerprint(kv)})
    return out[:n]


def _write(name: str, base_kv: dict[str, str], overrides: dict[str, str], note: str) -> bool:
    path = CFG / f"{name}.yaml"
    if path.is_file():
        return False
    kv = dict(base_kv)
    kv.update(overrides)
    kv["seed"] = "0"
    if kv.get("use_time_popularity", "").lower() in _BOOL_TRUE:
        kv["use_popularity"] = "false"
        kv.setdefault("time_popularity_alpha", "1.0")
    order = list(kv.keys())
    header = (
        f"# beijing, setting {name}. Structural climb overlay.\n"
        f"# {note}\n"
        f"# seed fixed to 0.\n"
    )
    body = "\n".join(f"{k}: {kv[k]}" for k in order if k != "notes")
    path.write_text(header + body + "\n", encoding="utf-8")
    return True


def _slug(key: str, val: str) -> str:
    v = val.replace(".", "p").replace("-", "m").replace("+", "")
    k = key.replace("use_", "").replace("_", "")
    return f"{k}-{v}"


def _base_tag(base_name: str) -> str:
    # short stable tag from base name
    raw = re.sub(r"^bjt-", "", base_name)
    raw = re.sub(r"[^a-zA-Z0-9]+", "", raw)
    return raw[:18] or "base"


def generate_structural_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """Overlay one structural recipe onto each Top-K distinct base."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    # Round-robin bases × recipes for diversity.
    for tag, overrides in STRUCTURAL_RECIPES:
        for base in bases:
            if len(created) >= max_new:
                return created
            base_name = base["setting"]
            base_kv = base.get("kv") or _parse_setting_yaml(base_name)
            if not base_kv:
                continue
            if all(str(base_kv.get(k, "")).lower() == str(v).lower() for k, v in overrides.items()):
                continue
            name = f"{prefix}-m-{_base_tag(base_name)}-{tag}"
            if len(name) > 80:
                name = f"{prefix}-m-{_base_tag(base_name)[:10]}-{tag}-{abs(hash(base_name + tag)) % 10000}"
            note = (
                f"structural '{tag}' on base {base_name} ({group}); "
                f"base Acc@1={base.get('a1')}; seed=0"
            )
            if _write(name, base_kv, overrides, note):
                created.append(name)
    return created


def generate_method_batch(group: str = "train", max_new: int = 32) -> list[str]:
    return generate_structural_batch(group=group, max_new=max_new)


def generate_hyper_batch(group: str = "train", max_new: int = 8) -> list[str]:
    """Sparse hyper probes (<10% budget); prefer lead base only."""
    bases = pick_top_bases(group=group, n=1)
    if not bases:
        return []
    base_name = bases[0]["setting"]
    base_kv = bases[0].get("kv") or _parse_setting_yaml(base_name)
    if not base_kv:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    for key, values in HYPER_KNOBS:
        for val in values:
            if base_kv.get(key) == val:
                continue
            name = f"{prefix}-h-{_slug(key, val)}"
            if len(name) > 72:
                name = f"{prefix}-h-{_slug(key, val)[:40]}-x{abs(hash(base_name + key + val)) % 10000}"
            note = f"hyper minority probe on {base_name}; seed=0"
            if _write(name, base_kv, {key: val}, note):
                created.append(name)
            if len(created) >= max_new:
                return created
    return created


def generate_batch(group: str = "train", max_new: int = 16) -> list[str]:
    methods = max(1, int(round(max_new * (1.0 - HYPER_BUDGET_FRAC))))
    created = generate_structural_batch(group=group, max_new=methods)
    if len(created) >= max_new:
        return created[:max_new]
    created.extend(generate_hyper_batch(group=group, max_new=max_new - len(created)))
    return created[:max_new]


def pct_vs_sthgcn(a1: float, a5: float, n5: float) -> tuple[float, float, float]:
    return tuple((x / t - 1.0) * 100.0 for x, t in zip((a1, a5, n5), STHGCN))


def generate_never_dry(group: str = "train", max_new: int = 48) -> list[str]:
    """Keep queue fed with structural diversity on top bases."""
    created: list[str] = []
    methods_n = max(8, int(round(max_new * (1.0 - HYPER_BUDGET_FRAC))))
    created.extend(generate_structural_batch(group=group, max_new=methods_n))
    if len(created) >= max_new:
        return created[:max_new]
    created.extend(generate_hyper_batch(group=group, max_new=max_new - len(created)))
    if len(created) >= max_new:
        return created[:max_new]
    # Timed structural fillers still seed=0.
    bases = pick_top_bases(group=group, n=min(3, TOP_BASES_N))
    prefix = "bjc" if group == "causal_all" else "bjt"
    wave = time.strftime("%H%M%S")
    fillers = [
        ("cl-mask", {"contrastive_weight": "0.05", "traj_aug": "mask"}),
        ("aug-crop", {"traj_aug": "crop", "traj_aug_p": "0.2"}),
        ("ema", {"use_ema": "true"}),
        ("fuse-pc", {"use_embed_poi_cat_synergy": "true"}),
        ("graph-mh", {"use_multihop_norm": "true"}),
        ("arch-l3", {"encoder_layers": "3"}),
    ]
    for i, (tag, ov) in enumerate(fillers):
        if len(created) >= max_new:
            break
        base = bases[i % len(bases)]
        base_kv = base.get("kv") or _parse_setting_yaml(base["setting"])
        if not base_kv:
            continue
        name = f"{prefix}-m-wave{wave}-{tag}-{i}"
        if _write(name, base_kv, ov, f"timed structural filler on {base['setting']}; seed=0"):
            created.append(name)
    return created[:max_new]


def generate_stability_batch(group: str = "train", max_new: int = 24) -> list[str]:
    return generate_structural_batch(group=group, max_new=max_new)


if __name__ == "__main__":
    for g in ("train",):
        lead = pick_lead(g)
        bases = pick_top_bases(g, n=TOP_BASES_N)
        print(g, "lead", lead["setting"], lead.get("a1"))
        print("bases", [b["setting"] for b in bases])
        created = generate_batch(g, max_new=12)
        print("created", created)
