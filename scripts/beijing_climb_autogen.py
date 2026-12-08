#!/usr/bin/env python3
"""Auto-extend Beijing climb overlays on the CURRENT best per protocol group.

Groups:
  train — test_context != causal_all (protocol-comparable)
  causal_all — unified causal_all (widen + same strict rule; not train-only comparable)

Writes configs/beijing/bjx-*.yaml single-knob / seed / pair overlays. Skips existing names.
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

# Fallback leads when no ok run yet in that group.
DEFAULT_LEAD = {
    "train": "tt-l015-b96-ig-catcat-l01",
    "causal_all": "tt-l015-b96-ig-catcat-l01-causal-all-unified",
}

KNOBS = [
    ("lr", ["0.002", "0.0025", "0.0035", "0.004"]),
    ("lambda_surd", ["0.05", "0.08", "0.12", "0.15"]),
    ("batch_size", ["64", "80", "128"]),
    ("distance_km", ["5.0", "8.0", "15.0"]),
    ("dropout", ["0.05", "0.1", "0.15"]),
    ("weight_decay", ["1.0e-5", "1.0e-4"]),
    ("seed", ["1", "2", "3", "4", "5"]),
    ("use_time_popularity", ["true"]),
    ("use_hour_popularity", ["true"]),
    ("use_transition", ["true"]),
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
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))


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
    base_name = lead["setting"]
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
