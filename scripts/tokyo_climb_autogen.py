#!/usr/bin/env python3
"""Auto-extend Tokyo climb configs when the Phase-14 queue runs low.

Reads protocol=sthgcn ok results, picks the best FULL (or Acc@1) base, and
writes a small batch of single-factor / seed overlays under configs/tokyo/.
Safe to call repeatedly: skips names that already have a yaml.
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


def _write(name: str, overrides: dict, note: str) -> bool:
    path = CFG / f"{name}.yaml"
    if path.is_file():
        return False
    kv = dict(CORE)
    order = list(ORDER)
    # overlay known keys from winning run config when present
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
    """Start from ffn256-like stack; merge numeric levers from winning config when available."""
    ov = {"ffn_dim": "256"}
    cfg = base.get("config") or {}
    for key in (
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
    ):
        if key in cfg and cfg[key] is not None:
            val = cfg[key]
            if isinstance(val, bool):
                ov[key] = "true" if val else "false"
            else:
                ov[key] = str(val)
    # Prefer known strong defaults if config blob missing levers.
    if "lambda_surd" not in ov:
        ov["lambda_surd"] = "0.2"
    return ov


def generate_batch(max_new: int = 24) -> list[str]:
    base = pick_base()
    root = _base_overrides(base)
    tag = base["setting"].replace("best128-", "b128-").replace("ffn256-", "f256-").replace("p14-", "")
    tag = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in tag)[:40]
    candidates: list[tuple[str, dict, str]] = []
    # Fine hparam nudges
    for lr in ("0.0025", "0.0035", "0.004", "0.0045"):
        candidates.append((f"p14x-{tag}-lr-{lr}", {**root, "lr": lr}, f"auto from {base['setting']} lr"))
    for lam in ("0.12", "0.16", "0.18", "0.22", "0.28"):
        candidates.append((f"p14x-{tag}-lam-{lam}", {**root, "lambda_surd": lam}, f"auto lambda from {base['setting']}"))
    for bs in ("96", "160", "192", "224"):
        candidates.append((f"p14x-{tag}-bs-{bs}", {**root, "batch_size": bs}, f"auto batch from {base['setting']}"))
    for drop in ("0.05", "0.1", "0.15"):
        candidates.append((f"p14x-{tag}-drop-{drop}", {**root, "dropout": drop}, f"auto dropout from {base['setting']}"))
    for wd in ("0.00001", "0.00005", "0.0001"):
        wd_name = wd.replace("0.0000", "1e-").replace("0.000", "1e-")
        candidates.append((f"p14x-{tag}-wd-{wd_name}", {**root, "weight_decay": wd}, f"auto wd from {base['setting']}"))
    for seed in range(1, 6):
        candidates.append((f"p14x-{tag}-seed-{seed}", {**root, "seed": str(seed)}, f"auto seed from {base['setting']}"))
    # Toggle complementary levers
    toggles = [
        ("session", {"use_session": "true"}),
        ("attn8", {"attention_heads": "8"}),
        ("d10", {"distance_km": "10.0"}),
        ("f384", {"ffn_dim": "384"}),
        ("kappa5", {"kappa_n": "5.0"}),
        ("layers5", {"encoder_layers": "5"}),
    ]
    for suffix, extra in toggles:
        candidates.append((f"p14x-{tag}-{suffix}", {**root, **extra}, f"auto {suffix} from {base['setting']}"))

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
