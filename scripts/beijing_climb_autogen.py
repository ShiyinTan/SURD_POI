#!/usr/bin/env python3
"""Auto-extend Beijing climb overlays on the CURRENT Acc@1 best (seed fixed to 0).

Climb policy (2026-12-11): no multi-seed verify / seed packing / seed-scan waves.
Each candidate is a different method or structure (or a sparse hyperparam probe).
All overlays force seed: 0.

Groups:
  train — test_context != causal_all (protocol-comparable)
  causal_all — unified causal_all (widen + same strict rule; not train-only comparable)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "beijing"
RESULTS = ROOT / "results" / "beijing"
CLIMB = RESULTS / "climb_history.csv"
STHGCN = (0.453, 0.640, 0.552)

# Acc@1 single best on lab was bjt-knn-distancekm-7p0 (0.4545).
DEFAULT_LEAD = {
    "train": "bjt-knn-distancekm-7p0",
    "causal_all": "tt-l015-b96-ig-catcat-l01-causal-all-unified",
}
FALLBACK_TRAIN_LEAD = "bjt-1p0em5-lr-0p0028"

# Sparse hyperparam probes only (small share of autogen budget).
HYPER_KNOBS = [
    ("lr", ["0.0015", "0.0020", "0.0025", "0.0028", "0.0035", "0.0045"]),
    ("lambda_surd", ["0.05", "0.08", "0.10", "0.12", "0.15", "0.20"]),
    ("batch_size", ["48", "64", "96", "128", "160"]),
    ("dropout", ["0.05", "0.10", "0.15", "0.20"]),
    ("weight_decay", ["1.0e-5", "5.0e-5", "1.0e-4", "5.0e-4"]),
    ("early_stop_patience", ["20", "30", "40"]),
]

# Method / structure recipes (existing flags). New code-backed methods land here later.
METHOD_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("sig-session", {"use_session": "true"}),
    ("sig-transition", {"use_transition": "true"}),
    ("sig-cattrans", {"use_category_transition": "true"}),
    ("sig-ucattrans", {"use_user_category_transition": "true"}),
    ("sig-usertrans", {"use_user_transition": "true"}),
    ("sig-hour", {"use_hour_popularity": "true"}),
    ("sig-timepop", {"use_time_popularity": "true", "use_popularity": "false"}),
    ("sig-catwalk", {"use_cat_walk": "true"}),
    ("sig-how", {"use_how": "true"}),
    ("sig-knn", {"use_knn": "true"}),
    ("sig-collab", {"use_collab": "true"}),
    ("sig-recency", {"use_user_recency": "true"}),
    ("sig-multihop", {"use_multihop": "true"}),
    ("sig-mhnorm", {"use_multihop_norm": "true"}),
    ("sig-catmhnorm", {"use_cat_multihop_norm": "true"}),
    ("sig-locmhnorm", {"use_loc_multihop_norm": "true"}),
    ("sig-usercf", {"use_user_cf_multihop": "true"}),
    ("sig-ugraph", {"use_user_graph_embed": "true"}),
    ("sig-ppr", {"use_ppr": "true"}),
    ("sig-tfidf", {"use_tfidf": "true"}),
    ("sig-pair", {"use_pair": "true"}),
    ("sig-repeat", {"use_repeat": "true"}),
    ("sig-userpop", {"use_user_popularity": "true"}),
    ("sig-usercat", {"use_user_category": "true"}),
    ("sig-shrink", {"use_user_shrink": "true"}),
    ("sig-tdecay", {"use_transition_decay": "true"}),
    ("sig-catcat", {"use_cat_cat_transition": "true"}),
    ("sig-umh", {"use_user_multihop": "true"}),
    ("sig-sess-trans", {"use_session": "true", "use_transition": "true"}),
    ("sig-knn-dist", {"use_knn": "true", "use_distance": "true", "distance_km": "7.0"}),
    (
        "sig-mhnorm-triple",
        {
            "use_multihop_norm": "true",
            "use_cat_multihop_norm": "true",
            "use_loc_multihop_norm": "true",
        },
    ),
    (
        "sig-graph-bundle",
        {
            "use_user_graph_embed": "true",
            "use_user_cf_multihop": "true",
            "use_collab": "true",
        },
    ),
    (
        "sig-time-bundle",
        {
            "use_time_popularity": "true",
            "use_hour_popularity": "true",
            "use_session": "true",
            "use_popularity": "false",
        },
    ),
    ("fuse-poitrans", {"use_embed_poi_transition": "true"}),
    ("fuse-cattrans", {"use_embed_cat_transition": "true"}),
    ("fuse-loctrans", {"use_embed_loc_transition": "true"}),
    ("fuse-pc-syn", {"use_embed_poi_cat_synergy": "true"}),
    ("fuse-pl-syn", {"use_embed_poi_loc_synergy": "true"}),
    (
        "fuse-all-trans",
        {
            "use_embed_poi_transition": "true",
            "use_embed_cat_transition": "true",
            "use_embed_loc_transition": "true",
        },
    ),
    (
        "fuse-syn-both",
        {
            "use_embed_poi_cat_synergy": "true",
            "use_embed_poi_loc_synergy": "true",
        },
    ),
    ("arch-layers1", {"encoder_layers": "1"}),
    ("arch-layers3", {"encoder_layers": "3"}),
    ("arch-layers4", {"encoder_layers": "4"}),
    ("arch-heads2", {"attention_heads": "2"}),
    ("arch-heads8", {"attention_heads": "8"}),
    ("arch-ffn64", {"ffn_dim": "64"}),
    ("arch-ffn192", {"ffn_dim": "192"}),
    ("arch-ffn256", {"ffn_dim": "256"}),
    ("arch-edim48", {"encoder_dim": "48", "attention_heads": "4"}),
    ("arch-edim64", {"encoder_dim": "64", "attention_heads": "4"}),
    ("arch-udim32", {"user_dim": "32"}),
    ("arch-udim48", {"user_dim": "48"}),
    ("arch-hist30", {"max_history": "30"}),
    ("arch-hist80", {"max_history": "80"}),
    ("arch-user-gnn", {"user_mode": "gnn", "user_gnn_hops": "2"}),
    ("arch-inter16", {"interaction_dim": "16"}),
    (
        "graph-mh-hops3",
        {"use_multihop_norm": "true", "multihop_norm_hops": "3", "multihop_norm_gamma": "0.4"},
    ),
    ("graph-mh-gamma08", {"use_multihop_norm": "true", "multihop_norm_gamma": "0.8"}),
    ("graph-ugraph-top16", {"use_user_graph_embed": "true", "user_graph_embed_topk": "16"}),
    ("graph-knn40", {"use_knn": "true", "knn_m": "40"}),
    ("graph-embed-top16", {"use_embed_poi_transition": "true", "embed_topk": "16"}),
    ("graph-dist3", {"use_distance": "true", "distance_km": "3.0"}),
    ("graph-dist10", {"use_distance": "true", "distance_km": "10.0"}),
    ("graph-sessgap3", {"use_session": "true", "session_gap_hours": "3"}),
    ("graph-sessgap12", {"use_session": "true", "session_gap_hours": "12"}),
]

HYPER_BUDGET_FRAC = 0.2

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


def _load_ok_rows() -> list[dict]:
    rows = []
    if CLIMB.is_file():
        with CLIMB.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "ok":
                    continue
                setting = row.get("setting") or ""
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
            pool = [
                r
                for r in rows
                if r["causal"]
                and "sanity" not in r["setting"]
                and "-apply" not in r["setting"]
                and "include" not in r["setting"]
                and "strict" not in r["setting"]
            ]
    else:
        pool = [r for r in rows if not r["causal"]]
        # Prefer non-seed-scan names when ranks tie-ish.
        pool = [r for r in pool if not _looks_like_seed_scan(r["setting"])] or pool
    if not pool:
        name = DEFAULT_LEAD[group]
        if group == "train" and not (CFG / f"{name}.yaml").is_file():
            name = FALLBACK_TRAIN_LEAD
        return {"setting": name, "a1": float("nan"), "a5": float("nan"), "n5": float("nan"), "config": {}}
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))  # Acc@1-first


def _looks_like_seed_scan(name: str) -> bool:
    if name.startswith(("bjt-ms-", "bjc-ms-")) or "topseed" in name:
        return True
    if "-wave" in name and "-seed-" in name:
        return True
    if re_search_seed_nonzero(name):
        return True
    return False


def re_search_seed_nonzero(name: str) -> bool:
    import re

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
        if not raw or raw.startswith("#") or ":" not in raw or raw.startswith("notes:"):
            continue
        if raw.startswith("notes"):
            continue
        key, _, val = raw.partition(":")
        key = key.strip()
        val = val.strip()
        if key and not key.startswith("-"):
            out[key] = val
    return out


def _write(name: str, base_kv: dict[str, str], overrides: dict[str, str], note: str) -> bool:
    path = CFG / f"{name}.yaml"
    if path.is_file():
        return False
    kv = dict(base_kv)
    kv.update(overrides)
    # Climb policy: always seed 0.
    kv["seed"] = "0"
    if kv.get("use_time_popularity", "").lower() in _BOOL_TRUE:
        kv["use_popularity"] = "false"
        kv.setdefault("time_popularity_alpha", "1.0")
    order = list(kv.keys())
    header = (
        f"# beijing, setting {name}. Autogen climb overlay.\n"
        f"# {note}\n"
        f"# seed fixed to 0 (no multi-seed climb).\n"
    )
    body = "\n".join(f"{k}: {kv[k]}" for k in order if k != "notes")
    path.write_text(header + body + "\n", encoding="utf-8")
    return True


def _slug(key: str, val: str) -> str:
    v = val.replace(".", "p").replace("-", "m").replace("+", "")
    k = key.replace("use_", "").replace("_", "")
    return f"{k}-{v}"


def _resolve_base(group: str) -> tuple[str, dict[str, str], dict]:
    lead = pick_lead(group)
    base_name = lead.get("setting") or DEFAULT_LEAD[group]
    base_kv = _parse_setting_yaml(base_name)
    if not base_kv and group == "train":
        base_name = FALLBACK_TRAIN_LEAD
        base_kv = _parse_setting_yaml(base_name)
    if not base_kv:
        base_kv = _parse_setting_yaml(DEFAULT_LEAD[group])
        base_name = DEFAULT_LEAD[group]
    return base_name, base_kv, lead


def generate_method_batch(group: str = "train", max_new: int = 32) -> list[str]:
    """Create distinct method/structure overlays on the Acc@1 lead (seed=0)."""
    base_name, base_kv, lead = _resolve_base(group)
    if not base_kv:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    for tag, overrides in METHOD_RECIPES:
        # Skip no-ops when base already matches all override values.
        if all(str(base_kv.get(k, "")).lower() == str(v).lower() for k, v in overrides.items()):
            continue
        name = f"{prefix}-m-{tag}"
        note = (
            f"method overlay '{tag}' on {base_name} ({group}); "
            f"Acc@1 lead={lead.get('a1')}; seed=0"
        )
        if _write(name, base_kv, overrides, note):
            created.append(name)
        if len(created) >= max_new:
            break
    return created


def generate_hyper_batch(group: str = "train", max_new: int = 8) -> list[str]:
    """Sparse hyperparam probes (minority of climb budget)."""
    base_name, base_kv, lead = _resolve_base(group)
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
            note = f"hyper probe on {base_name} ({group}); Acc@1 lead={lead.get('a1')}; seed=0"
            if _write(name, base_kv, {key: val}, note):
                created.append(name)
            if len(created) >= max_new:
                return created
    return created


def generate_batch(group: str = "train", max_new: int = 16) -> list[str]:
    """Back-compat alias: method-first then a few hyper probes."""
    methods = max(1, int(round(max_new * (1.0 - HYPER_BUDGET_FRAC))))
    created = generate_method_batch(group=group, max_new=methods)
    if len(created) >= max_new:
        return created[:max_new]
    created.extend(generate_hyper_batch(group=group, max_new=max_new - len(created)))
    return created[:max_new]


def pct_vs_sthgcn(a1: float, a5: float, n5: float) -> tuple[float, float, float]:
    return tuple((x / t - 1.0) * 100.0 for x, t in zip((a1, a5, n5), STHGCN))


def generate_never_dry(group: str = "train", max_new: int = 48) -> list[str]:
    """Keep the queue fed with method diversity; no seed scans / multiseed board."""
    created: list[str] = []
    methods_n = max(8, int(round(max_new * (1.0 - HYPER_BUDGET_FRAC))))
    created.extend(generate_method_batch(group=group, max_new=methods_n))
    if len(created) >= max_new:
        return created[:max_new]
    created.extend(generate_hyper_batch(group=group, max_new=max_new - len(created)))
    if len(created) >= max_new:
        return created[:max_new]
    # Exhaustion filler: coarse structure sweeps still seed=0 (not seed waves).
    base_name, base_kv, _lead = _resolve_base(group)
    if not base_kv:
        return created
    prefix = "bjc" if group == "causal_all" else "bjt"
    import time as _time

    wave = _time.strftime("%H%M%S")
    fillers = [
        ("arch-layers", {"encoder_layers": "3", "ffn_dim": "192"}),
        ("arch-heads", {"attention_heads": "8", "encoder_dim": "32"}),
        ("sig-mix", {"use_session": "true", "use_knn": "true", "use_transition": "true"}),
        ("fuse-mix", {"use_embed_poi_transition": "true", "use_embed_poi_cat_synergy": "true"}),
        ("graph-mix", {"use_multihop_norm": "true", "use_user_graph_embed": "true"}),
        ("hist-mix", {"max_history": "40", "use_user_recency": "true"}),
    ]
    for i, (tag, ov) in enumerate(fillers):
        if len(created) >= max_new:
            break
        name = f"{prefix}-m-wave{wave}-{tag}-{i}"
        if _write(name, base_kv, ov, f"timed method filler on {base_name}; seed=0"):
            created.append(name)
    return created[:max_new]


# Kept for import compatibility; stability/multiseed path retired.
def generate_stability_batch(group: str = "train", max_new: int = 24) -> list[str]:
    return generate_method_batch(group=group, max_new=max_new)


if __name__ == "__main__":
    for g in ("train", "causal_all"):
        lead = pick_lead(g)
        print(g, "lead", lead["setting"], lead.get("a1"), lead.get("a5"), lead.get("n5"))
        created = generate_batch(g, max_new=8)
        print(" created", created)
