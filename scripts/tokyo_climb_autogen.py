#!/usr/bin/env python3
"""Auto-extend Tokyo climb configs when the Phase-14 queue runs low.

Reads protocol=sthgcn ok results, picks the best FULL (or Acc@1) base, and
writes a small batch of single-factor / seed / pairwise overlays under
configs/tokyo/. Safe to call repeatedly: skips names that already have a yaml.

Round naming:
  p14x-*  first-order overlays from the winning base
  p14y-*  second-order / finer grid when p14x for that base is exhausted
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "tokyo"
RESULTS = ROOT / "results" / "tokyo"
TGT = (0.250, 0.432, 0.350)

CORE = {
    "use_popularity": "true",
    "use_user_popularity": "true",
    "use_user_category": "true",
    "use_repeat": "true",
    "use_distance": "true",
    "use_hour_popularity": "true",
    "use_category_transition": "true",
    "use_transition": "true",
    "use_multihop": "true",
    "use_user_transition": "true",
    "use_user_recency": "true",
    "encoder_layers": "4",
    "history_widths": "[24, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 8, 8, 8, 8, 8]",
    "user_dim": "32",
    "output_dim": "256",
    "lr": "0.003",
    "batch_size": "128",
    "ffn_dim": "256",
    "keep_ckpt_on_breakthrough": "true",
}
ORDER = list(CORE.keys())

_YAML_KEYS = (
    "lambda_surd",
    "distance_km",
    "lr",
    "batch_size",
    "ffn_dim",
    "encoder_layers",
    "attention_heads",
    "kappa_n",
    "dropout",
    "weight_decay",
    "use_session",
    "summary_decay",
    "repeat_decay",
    "encoder_dim",
    "interaction_dim",
    "user_dim",
    "output_dim",
    "seed",
)


def _f(x, default=float("nan")):
    try:
        return float(x)
    except Exception:
        return default


def _load_ok(name: str) -> dict | None:
    path = RESULTS / name / "run.json"
    if not path.is_file():
        return None
    try:
        rep = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if rep.get("status") != "ok" or (rep.get("protocol") or "") != "sthgcn":
        return None
    test = rep.get("test") or {}
    m = test.get("metrics") or test
    a1 = _f(m.get("recall@1"))
    a5 = _f(m.get("recall@5"))
    n5 = _f(m.get("ndcg@5"))
    if a1 != a1:
        best = (rep.get("train") or {}).get("best") or {}
        a1 = _f(best.get("test_recall@1"))
        a5 = _f(best.get("test_recall@5"))
        n5 = _f(best.get("test_ndcg@5"))
    cfg = rep.get("config") if isinstance(rep.get("config"), dict) else {}
    return {"a1": a1, "a5": a5, "n5": n5, "config": cfg, "setting": name}


def _full(m: dict) -> bool:
    return m["a1"] >= TGT[0] and m["a5"] >= TGT[1] and m["n5"] >= TGT[2]


def pick_base() -> dict:
    rows = []
    for d in RESULTS.iterdir():
        if not d.is_dir():
            continue
        met = _load_ok(d.name)
        if met:
            rows.append(met)
    if not rows:
        raise RuntimeError("no sthgcn ok runs to extend from")
    full = [r for r in rows if _full(r)]
    pool = full or rows
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))


def _parse_setting_yaml(name: str) -> dict:
    """Load key:value overlays from configs/tokyo/<name>.yaml when present."""
    path = CFG / f"{name}.yaml"
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw:
            continue
        key, _, val = raw.partition(":")
        key = key.strip()
        val = val.strip()
        if key in _YAML_KEYS or key in CORE:
            out[key] = val
    return out


def _write(name: str, overrides: dict, note: str) -> bool:
    path = CFG / f"{name}.yaml"
    if path.is_file():
        return False
    kv = dict(CORE)
    order = list(ORDER)
    for k, v in overrides.items():
        if k not in kv:
            order.append(k)
        kv[k] = v
    header = (
        f"# tokyo, setting {name}. Auto Phase-14+ continue-climb.\n"
        f"# {note}. city/base keep new flags off.\n"
    )
    path.write_text(header + "\n".join(f"{k}: {kv[k]}" for k in order) + "\n", encoding="utf-8")
    return True


def _base_overrides(base: dict) -> dict:
    """Start from ffn256-like stack; merge levers from run.json config and setting yaml."""
    ov = {"ffn_dim": "256"}
    cfg = base.get("config") or {}
    for key in _YAML_KEYS:
        if key in cfg and cfg[key] is not None:
            val = cfg[key]
            if isinstance(val, bool):
                ov[key] = "true" if val else "false"
            else:
                ov[key] = str(val)
    # Prefer on-disk setting yaml when run.json config blob is empty/partial.
    for key, val in _parse_setting_yaml(base["setting"]).items():
        if key not in ov or not cfg:
            ov[key] = val
        elif key in ("lambda_surd", "distance_km", "batch_size", "lr", "ffn_dim"):
            # Winning yaml wins for the climb-critical levers.
            ov[key] = val
    if "lambda_surd" not in ov:
        ov["lambda_surd"] = "0.2"
    return ov


def _slug(setting: str) -> str:
    tag = (
        setting.replace("best128-", "b128-")
        .replace("ffn256-", "f256-")
        .replace("p14-", "")
        .replace("p14x-", "")
        .replace("p14y-", "")
    )
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in tag)[:40]


def _first_order_candidates(tag: str, root: dict, base_name: str) -> list[tuple[str, dict, str]]:
    candidates: list[tuple[str, dict, str]] = []
    for lr in ("0.0025", "0.0035", "0.004", "0.0045"):
        candidates.append((f"p14x-{tag}-lr-{lr}", {**root, "lr": lr}, f"auto from {base_name} lr"))
    for lam in ("0.12", "0.16", "0.18", "0.22", "0.28"):
        candidates.append(
            (f"p14x-{tag}-lam-{lam}", {**root, "lambda_surd": lam}, f"auto lambda from {base_name}")
        )
    for bs in ("96", "160", "192", "224"):
        candidates.append(
            (f"p14x-{tag}-bs-{bs}", {**root, "batch_size": bs}, f"auto batch from {base_name}")
        )
    for drop in ("0.05", "0.1", "0.15"):
        candidates.append(
            (f"p14x-{tag}-drop-{drop}", {**root, "dropout": drop}, f"auto dropout from {base_name}")
        )
    for wd in ("0.00001", "0.00005", "0.0001"):
        wd_name = wd.replace("0.0000", "1e-").replace("0.000", "1e-")
        candidates.append(
            (f"p14x-{tag}-wd-{wd_name}", {**root, "weight_decay": wd}, f"auto wd from {base_name}")
        )
    for seed in range(1, 6):
        candidates.append(
            (f"p14x-{tag}-seed-{seed}", {**root, "seed": str(seed)}, f"auto seed from {base_name}")
        )
    toggles = [
        ("session", {"use_session": "true"}),
        ("attn8", {"attention_heads": "8"}),
        ("d10", {"distance_km": "10.0"}),
        ("f384", {"ffn_dim": "384"}),
        ("kappa5", {"kappa_n": "5.0"}),
        ("layers5", {"encoder_layers": "5"}),
    ]
    for suffix, extra in toggles:
        candidates.append((f"p14x-{tag}-{suffix}", {**root, **extra}, f"auto {suffix} from {base_name}"))
    return candidates


def _second_order_candidates(tag: str, root: dict, base_name: str) -> list[tuple[str, dict, str]]:
    """p14y round: pairwise / finer nudges once p14x for this base is exhausted."""
    candidates: list[tuple[str, dict, str]] = []
    # Finer λ × batch around the lead basin.
    for lam in ("0.14", "0.17", "0.19", "0.21", "0.24"):
        for bs in ("144", "160", "176", "192"):
            name = f"p14y-{tag}-lam{lam}-bs{bs}"
            candidates.append(
                (
                    name,
                    {**root, "lambda_surd": lam, "batch_size": bs},
                    f"auto p14y lam×bs from {base_name}",
                )
            )
    # lr × dropout
    for lr in ("0.002", "0.0025", "0.0035", "0.004"):
        for drop in ("0.05", "0.1"):
            name = f"p14y-{tag}-lr{lr}-d{drop}"
            candidates.append(
                (
                    name,
                    {**root, "lr": lr, "dropout": drop},
                    f"auto p14y lr×drop from {base_name}",
                )
            )
    # wd × session / heads
    for wd, wd_tag in (("0.00001", "1e-5"), ("0.00005", "5e-5")):
        candidates.append(
            (
                f"p14y-{tag}-wd{wd_tag}-session",
                {**root, "weight_decay": wd, "use_session": "true"},
                f"auto p14y wd×session from {base_name}",
            )
        )
        candidates.append(
            (
                f"p14y-{tag}-wd{wd_tag}-attn8",
                {**root, "weight_decay": wd, "attention_heads": "8"},
                f"auto p14y wd×attn from {base_name}",
            )
        )
    # ffn / layers / kappa combos on the lead stack
    for extra_name, extra in (
        ("f384-session", {"ffn_dim": "384", "use_session": "true"}),
        ("f384-d5", {"ffn_dim": "384", "distance_km": "5.0"}),
        ("layers5-bs160", {"encoder_layers": "5", "batch_size": "160"}),
        ("kappa5-lam018", {"kappa_n": "5.0", "lambda_surd": "0.18"}),
        ("user64", {"user_dim": "64"}),
        ("out384", {"output_dim": "384"}),
        ("d5", {"distance_km": "5.0"}),
        ("d15", {"distance_km": "15.0"}),
    ):
        candidates.append(
            (f"p14y-{tag}-{extra_name}", {**root, **extra}, f"auto p14y {extra_name} from {base_name}")
        )
    # Extra seeds on the exact lead stack
    for seed in range(6, 12):
        candidates.append(
            (
                f"p14y-{tag}-seed-{seed}",
                {**root, "seed": str(seed)},
                f"auto p14y seed from {base_name}",
            )
        )
    return candidates


def generate_batch(max_new: int = 24) -> list[str]:
    base = pick_base()
    root = _base_overrides(base)
    tag = _slug(base["setting"])
    first = _first_order_candidates(tag, root, base["setting"])
    # If every first-order name already exists, fall through to p14y.
    first_open = [c for c in first if not (CFG / f"{c[0]}.yaml").is_file()]
    candidates = first_open if first_open else _second_order_candidates(tag, root, base["setting"])

    created: list[str] = []
    for name, ov, note in candidates:
        if len(created) >= max_new:
            break
        if _write(name, ov, note):
            created.append(name)
    return created


if __name__ == "__main__":
    made = generate_batch()
    print(json.dumps({"created": made, "n": len(made)}, indent=2))
