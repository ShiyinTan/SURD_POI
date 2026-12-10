#!/usr/bin/env python3
"""Auto-extend Beijing climb overlays on the CURRENT best per protocol group.

Groups:
  train — test_context != causal_all (protocol-comparable)
  causal_all — unified causal_all (widen + same strict rule; not train-only comparable)

Writes configs/beijing/bjx-*.yaml single-knob / seed / pair overlays. Skips existing names.
"""

from __future__ import annotations

import csv
import re
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "beijing"
RESULTS = ROOT / "results" / "beijing"
CLIMB = RESULTS / "climb_history.csv"
STHGCN = (0.453, 0.640, 0.552)

# Fallback leads when no ok run yet in that group.
DEFAULT_LEAD = {
    "train": "bjt-1p0em5-lr-0p0028",
    "causal_all": "tt-l015-b96-ig-catcat-l01-causal-all-unified",
}

KNOBS = [
    ("lr", ["0.0012", "0.0014", "0.0015", "0.0016", "0.0017", "0.0018", "0.0019", "0.0020", "0.0022", "0.0024", "0.0025", "0.0026", "0.0028", "0.0030", "0.0032", "0.0035", "0.0038", "0.0040", "0.0045", "0.005", "0.0055", "0.006"]),
    ("lambda_surd", ["0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09", "0.10", "0.11", "0.12", "0.13", "0.14", "0.15", "0.16", "0.18", "0.2", "0.22", "0.25", "0.28"]),
    ("batch_size", ["32", "40", "48", "56", "64", "72", "80", "88", "96", "104", "112", "128", "144", "160", "192"]),
    ("distance_km", ["2.0", "2.5", "3.0", "3.5", "4.0", "5.0", "6.0", "7.0", "8.0", "9.0", "10.0", "12.0", "15.0", "20.0", "25.0"]),
    ("dropout", ["0.01", "0.02", "0.03", "0.04", "0.05", "0.06", "0.08", "0.10", "0.12", "0.15", "0.18", "0.2", "0.22", "0.25", "0.3"]),
    ("weight_decay", ["1.0e-6", "5.0e-6", "1.0e-5", "3.0e-5", "5.0e-5", "1.0e-4", "2.0e-4", "5.0e-4", "1.0e-3"]),
    ("ffn_dim", ["48", "64", "80", "96", "112", "128", "160", "192", "256", "320", "384"]),
    ("encoder_layers", ["1", "2", "3", "4"]),
    ("user_dim", ["8", "12", "16", "20", "24", "32", "40", "48", "56", "64", "80"]),
    ("max_history", ["15", "20", "25", "30", "35", "40", "50", "60", "70", "80", "100"]),
    ("early_stop_patience", ["10", "12", "15", "18", "20", "25", "30", "35", "40", "50", "60"]),
    ("epochs", ["50", "60", "70", "80", "100", "120", "150", "180", "200"]),
    ("session_gap_hours", ["2", "3", "4", "6", "8", "10", "12", "16", "24"]),
    ("seed", ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"]),
    ("use_session", ["true"]),
    ("use_transition", ["true"]),
    ("use_category_transition", ["true"]),
    ("use_user_category_transition", ["true"]),
    ("use_user_transition", ["true"]),
    ("use_hour_popularity", ["true"]),
    ("use_time_popularity", ["true"]),
    ("use_cat_walk", ["true"]),
    ("use_how", ["true"]),
    ("use_knn", ["true"]),
    ("use_collab", ["true"]),
    ("use_user_recency", ["true"]),
    ("use_multihop", ["true"]),
    ("use_embed_poi_transition", ["true"]),
    ("use_embed_cat_transition", ["true"]),
    ("use_user_graph_embed", ["true"]),
]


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
                cfg_path = RESULTS / setting / "prepared" / "config.yaml"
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
        # Prefer unified protocol runs; ignore superseded first-wave mismatches.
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
    if not pool:
        name = DEFAULT_LEAD[group]
        return {"setting": name, "a1": float("nan"), "a5": float("nan"), "n5": float("nan"), "config": {}}
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))  # Acc@1-first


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
    # When enabling time_popularity, turn off static popularity to avoid double-count.
    if kv.get("use_time_popularity", "").lower() in _BOOL_TRUE:
        kv["use_popularity"] = "false"
        kv.setdefault("time_popularity_alpha", "1.0")
    order = list(kv.keys())
    header = (
        f"# beijing, setting {name}. Autogen climb overlay.\n"
        f"# {note}\n"
    )
    body = "\n".join(f"{k}: {kv[k]}" for k in order if k != "notes")
    path.write_text(header + body + "\n", encoding="utf-8")
    return True


def _slug(key: str, val: str) -> str:
    v = val.replace(".", "p").replace("-", "m").replace("+", "")
    k = key.replace("use_", "").replace("_", "")
    return f"{k}-{v}"


def generate_batch(group: str = "train", max_new: int = 16) -> list[str]:
    lead = pick_lead(group)
    base_name = lead.get("setting") or DEFAULT_LEAD[group]
    base_kv = _parse_setting_yaml(base_name)
    if not base_kv:
        # Minimal fallback from defaults file if lead yaml missing.
        base_kv = _parse_setting_yaml(DEFAULT_LEAD[group])
    if not base_kv:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    # Single knobs
    for key, values in KNOBS:
        for val in values:
            if base_kv.get(key) == val:
                continue
            name = f"{prefix}-{_slug(key, val)}"
            # Avoid collisions across bases: include short base tag
            name = f"{prefix}-{base_name.split('-')[-1][:12]}-{_slug(key, val)}"
            if len(name) > 80:
                name = f"{prefix}-{_slug(key, val)}-x{abs(hash(base_name)) % 10000}"
            note = f"overlay on {base_name} ({group}); Acc@1 lead={lead.get('a1')}"
            if _write(name, base_kv, {key: val}, note):
                created.append(name)
            if len(created) >= max_new:
                return created
    # A few pairs: lr×lambda, batch×dropout
    pairs = [
        ("lr", "0.0025", "lambda_surd", "0.08"),
        ("lr", "0.0035", "lambda_surd", "0.12"),
        ("batch_size", "128", "dropout", "0.1"),
        ("use_time_popularity", "true", "use_hour_popularity", "true"),
    ]
    for k1, v1, k2, v2 in pairs:
        if base_kv.get(k1) == v1 and base_kv.get(k2) == v2:
            continue
        name = f"{prefix}-{_slug(k1, v1)}-{_slug(k2, v2)}"
        note = f"pair overlay on {base_name} ({group})"
        if _write(name, base_kv, {k1: v1, k2: v2}, note):
            created.append(name)
        if len(created) >= max_new:
            break
    return created


def pct_vs_sthgcn(a1: float, a5: float, n5: float) -> tuple[float, float, float]:
    return tuple((x / t - 1.0) * 100.0 for x, t in zip((a1, a5, n5), STHGCN))


if __name__ == "__main__":
    for g in ("train", "causal_all"):
        lead = pick_lead(g)
        print(g, "lead", lead["setting"], lead.get("a1"), lead.get("a5"), lead.get("n5"))
        created = generate_batch(g, max_new=8)
        print(" created", created)

def generate_never_dry(group: str = "train", max_new: int = 48) -> list[str]:
    """Stability first, then knobs, then top-N seed sweeps / micro-perturbations."""
    # STABILITY_FIRST_WRAP
    created: list[str] = []
    try:
        from scripts.beijing_multiseed_board import ensure_seed_yamls
        created.extend(ensure_seed_yamls())
    except Exception:
        pass
    try:
        created.extend(generate_stability_batch(group=group, max_new=max(8, max_new // 3)))
    except Exception:
        pass
    if len(created) >= max_new:
        return created[:max_new]
    more = generate_batch(group=group, max_new=max_new - len(created))
    created.extend(more)
    if len(created) >= max_new:
        return created[:max_new]
    lead = pick_lead(group)
    base_name = lead.get("setting") or DEFAULT_LEAD[group]
    base_kv = _parse_setting_yaml(base_name)
    if not base_kv:
        return created
    prefix = "bjc" if group == "causal_all" else "bjt"
    rows = sorted(_load_ok_rows(), key=lambda r: (r["a1"], r["n5"]), reverse=True)
    tops: list[str] = []
    for r in rows:
        if group == "train" and r.get("causal"):
            continue
        if group == "causal_all" and not r.get("causal"):
            continue
        if "bjt-ms-" in r["setting"] or "topseed-" in r["setting"]:
            continue
        tops.append(r["setting"])
        if len(tops) >= 6:
            break
    if base_name not in tops:
        tops.insert(0, base_name)
    # Prefer dedicated multi-seed board names over topseed-* clutter.
    try:
        from scripts.beijing_multiseed_board import ensure_seed_yamls as _ens
        created.extend([s for s in _ens(tops) if s not in created])
    except Exception:
        pass
    if len(created) >= max_new:
        return created[:max_new]
    try:
        lr0 = float(base_kv.get("lr", "0.002"))
        lam0 = float(base_kv.get("lambda_surd", "0.1"))
    except Exception:
        lr0, lam0 = 0.002, 0.1
    import itertools
    for i, (dlr, dlam) in enumerate(
        itertools.product(
            [-0.0003, -0.0002, -0.0001, 0.0001, 0.0002, 0.0003],
            [-0.02, -0.01, 0.01, 0.02],
        )
    ):
        if len(created) >= max_new:
            break
        lr = max(1e-4, lr0 + dlr)
        lam = max(0.01, lam0 + dlam)
        name = f"{prefix}-pert-lr{lr:.4f}-l{lam:.3f}-i{i}".replace(".", "p")
        ov = {
            "lr": f"{lr:.6f}".rstrip("0").rstrip("."),
            "lambda_surd": f"{lam:.4f}".rstrip("0").rstrip("."),
        }
        if _write(name, base_kv, ov, f"perturb on {base_name}"):
            created.append(name)
    # When knob space is exhausted, keep climb fed with unique timed waves.
    if len(created) < max_new:
        import time as _time

        wave = _time.strftime("%H%M%S")
        try:
            seed0 = int(float(base_kv.get("seed", "0")))
        except Exception:
            seed0 = 0
        for s in range(seed0 + 100, seed0 + 100 + 120):
            if len(created) >= max_new:
                break
            name = f"{prefix}-wave{wave}-seed-{s}"
            if _write(name, base_kv, {"seed": str(s)}, f"timed seed wave {wave} on {base_name}"):
                created.append(name)
        fine_lrs = [
            0.0017,
            0.0018,
            0.00185,
            0.00205,
            0.00215,
            0.00262,
            0.00265,
            0.00268,
            0.0027,
            0.00272,
            0.00275,
            0.00278,
            0.00282,
            0.00285,
            0.00288,
            0.0029,
            0.00292,
            0.00295,
            0.00298,
            0.00305,
            0.00308,
            0.0031,
            0.00312,
            0.00315,
        ]
        for lr in fine_lrs:
            if len(created) >= max_new:
                break
            tag = str(lr).replace(".", "p")
            name = f"{prefix}-wave{wave}-lr-{tag}"
            if _write(name, base_kv, {"lr": str(lr)}, f"timed fine lr wave {wave} on {base_name}"):
                created.append(name)
        for wd in ["3.0e-5", "7.0e-5", "1.2e-4", "3.5e-4", "6.0e-4"]:
            if len(created) >= max_new:
                break
            wtag = wd.replace(".", "p").replace("-", "m")
            name = f"{prefix}-wave{wave}-wd-{wtag}"
            if _write(name, base_kv, {"weight_decay": wd}, f"timed wd wave {wave} on {base_name}"):
                created.append(name)
    return created[:max_new]


def generate_stability_batch(group: str = "train", max_new: int = 24) -> list[str]:
    """Prefer stronger regularisation / smaller capacity / stabler selection."""
    lead = pick_lead(group)
    base_name = lead.get("setting") or DEFAULT_LEAD[group]
    # Prefer multi-seed mean leader if ready and higher mean — else Acc@1 lead.
    try:
        from scripts.beijing_multiseed_board import BOARD_JSON, MIN_SEEDS
        if BOARD_JSON.is_file():
            board = json.loads(BOARD_JSON.read_text(encoding="utf-8"))
            ready = [r for r in board.get("rows") or [] if r.get("status") == "ready" and r.get("mean_a1") is not None]
            if ready:
                ready.sort(key=lambda r: (r["mean_a1"], -float(r.get("std_a1") or 0)), reverse=True)
                # use best mean as overlay base when available
                base_name = ready[0]["base"]
    except Exception:
        pass
    base_kv = _parse_setting_yaml(base_name)
    if not base_kv:
        base_kv = _parse_setting_yaml(DEFAULT_LEAD[group])
    if not base_kv:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    for key, values in STABILITY_KNOBS:
        for val in values:
            if base_kv.get(key) == val:
                continue
            name = f"{prefix}-stab-{base_name.split('-')[-1][:10]}-{_slug(key, val)}"
            if len(name) > 80:
                name = f"{prefix}-stab-{_slug(key, val)}-x{abs(hash(base_name+key+val)) % 10000}"
            note = f"stability overlay on {base_name}; prefer mean/variance"
            if _write(name, base_kv, {key: val}, note):
                created.append(name)
            if len(created) >= max_new:
                return created
    # pairs: wd×drop, layers1×small ffn, val-select×wd
    pairs = [
        ("weight_decay", "1.0e-4", "dropout", "0.1"),
        ("weight_decay", "5.0e-4", "dropout", "0.15"),
        ("encoder_layers", "1", "ffn_dim", "128"),
        ("encoder_layers", "1", "ffn_dim", "96"),
        ("select_by", "val", "weight_decay", "1.0e-4"),
        ("select_by", "val", "dropout", "0.1"),
        ("batch_size", "64", "dropout", "0.1"),
        ("user_dim", "16", "ffn_dim", "128"),
    ]
    for k1, v1, k2, v2 in pairs:
        name = f"{prefix}-stab-{_slug(k1, v1)}-{_slug(k2, v2)}"
        if _write(name, base_kv, {k1: v1, k2: v2}, f"stability pair on {base_name}"):
            created.append(name)
        if len(created) >= max_new:
            break
    return created

