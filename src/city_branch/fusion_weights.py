"""Unified fusion weights: s = w_z z + w_D D + w_F F + w_M M.

See SURD_POI_Unified.md §1. Weights are relative scales (not normalized).
`mix: t` interpolates Tokyo↔Beijing formulas when `weights` is absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

WEIGHT_KEYS = ("ppt", "depart", "tree", "pref")


def validate(weights: Mapping[str, float]) -> dict[str, float]:
    """Reject negatives, all-zero, non-finite, or missing keys."""
    out: dict[str, float] = {}
    for key in WEIGHT_KEYS:
        if key not in weights:
            raise ValueError(f"fusion weights missing key {key!r}")
        val = float(weights[key])
        if not np.isfinite(val):
            raise ValueError(f"fusion weight {key}={val} is not finite")
        if val < 0.0:
            raise ValueError(f"fusion weight {key}={val} must be >= 0")
        out[key] = val
    if sum(out.values()) <= 0.0:
        raise ValueError("fusion weights must not be all zero")
    return out


def interpolate(t: float) -> dict[str, float]:
    """Single-parameter mix t∈[0,1]: t=1 Tokyo (D+0.5z), t=0 Beijing (z+F+M).

    s = t(D + 0.5 z) + (1-t)(z + F + M)
      = (1 - 0.5 t) z + t D + (1-t) F + (1-t) M
    """
    t = float(t)
    if not np.isfinite(t) or t < 0.0 or t > 1.0:
        raise ValueError(f"mix t must be in [0,1], got {t}")
    return validate(
        {
            "ppt": 1.0 - 0.5 * t,
            "depart": t,
            "tree": 1.0 - t,
            "pref": 1.0 - t,
        }
    )


def combine(parts: Mapping[str, np.ndarray], weights: Mapping[str, float]) -> np.ndarray:
    """Weighted sum of aligned [B,V] (or [V]) score matrices."""
    w = validate(weights)
    scores = None
    shape = None
    for key in WEIGHT_KEYS:
        if w[key] == 0.0:
            continue
        if key not in parts or parts[key] is None:
            raise ValueError(f"weight for {key} is {w[key]} but parts[{key}] is missing")
        arr = np.asarray(parts[key], dtype=np.float64)
        if shape is None:
            shape = arr.shape
            scores = np.zeros(shape, dtype=np.float64)
        elif arr.shape != shape:
            raise ValueError(f"parts[{key}] shape {arr.shape} != {shape}")
        scores = scores + float(w[key]) * arr
    if scores is None:
        raise ValueError("no active fusion parts")
    return scores.astype(np.float32, copy=False)


def read_weights(path_or_mapping: str | Path | Mapping[str, Any]) -> dict[str, float]:
    """Load weights from YAML path or mapping. `mix` and `weights` are mutually exclusive."""
    if isinstance(path_or_mapping, Mapping):
        payload = dict(path_or_mapping)
    else:
        path = Path(path_or_mapping)
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"fusion weights file must be a mapping: {path}")
    if "mix" in payload and "weights" in payload:
        raise ValueError("fusion YAML must not set both mix and weights")
    if "mix" in payload:
        return interpolate(payload["mix"])
    if "weights" in payload:
        return validate(payload["weights"])
    # bare {ppt:..., ...}
    if any(k in payload for k in WEIGHT_KEYS):
        return validate(payload)
    raise ValueError("fusion YAML needs weights: {...} or mix: t")


def _axes_product(axes: Mapping[str, Any]) -> list[dict[str, float]]:
    """Cartesian product over ppt/depart/tree/pref axis lists."""
    from itertools import product

    missing = [key for key in WEIGHT_KEYS if key not in axes]
    if missing:
        raise ValueError(f"fusion axes missing keys {missing}")
    values = []
    for key in WEIGHT_KEYS:
        raw = axes[key]
        if not isinstance(raw, (list, tuple)) or not raw:
            raise ValueError(f"fusion axes[{key!r}] must be a non-empty list")
        values.append([float(v) for v in raw])
    return [validate(dict(zip(WEIGHT_KEYS, combo))) for combo in product(*values)]


def read_grid(path: str | Path) -> list[dict[str, float]]:
    """Load a list of weight configs (for tune grids).

    Supported YAML shapes:
      - bare list of weight mappings / mix entries
      - ``grid: [...]`` explicit list
      - ``mix_values: [...]`` → interpolate each t
      - ``axes: {ppt:[...], depart:[...], tree:[...], pref:[...]}`` cartesian product
      - optional ``presets: [{name, weights|mix}, ...]`` prepended before axes/grid
    """
    path = Path(path)
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if isinstance(payload, list):
        return [read_weights(item) for item in payload]
    if not isinstance(payload, dict):
        raise ValueError(f"unsupported grid format in {path}")

    out: list[dict[str, float]] = []
    seen: set[tuple[float, float, float, float]] = set()

    def _add(weights: Mapping[str, float]) -> None:
        w = validate(weights)
        key = tuple(w[k] for k in WEIGHT_KEYS)
        if key in seen:
            return
        seen.add(key)
        out.append(w)

    for item in payload.get("presets") or []:
        if not isinstance(item, Mapping):
            raise ValueError("presets entries must be mappings")
        if "weights" in item or "mix" in item:
            _add(read_weights(item))
        elif any(k in item for k in WEIGHT_KEYS):
            _add(read_weights({k: item[k] for k in WEIGHT_KEYS}))
        else:
            raise ValueError("preset needs weights or mix")

    if "grid" in payload:
        for item in payload["grid"]:
            _add(read_weights(item))
    if "mix_values" in payload:
        for t in payload["mix_values"]:
            _add(interpolate(float(t)))
    if "axes" in payload:
        for item in _axes_product(payload["axes"]):
            _add(item)

    if out:
        return out
    raise ValueError(f"unsupported grid format in {path}")


def active_branches(weights: Mapping[str, float]) -> dict[str, bool]:
    w = validate(weights)
    return {
        "ppt": w["ppt"] > 0.0,
        "depart": w["depart"] > 0.0,
        "tree": w["tree"] > 0.0,
        "pref": w["pref"] > 0.0,
    }


# Presets matching Unified §1 tables (also used as legacy flag fallbacks).
PRESET_TOKYO = validate({"ppt": 0.5, "depart": 1.0, "tree": 0.0, "pref": 0.0})
PRESET_BEIJING = validate({"ppt": 1.0, "depart": 0.0, "tree": 1.0, "pref": 1.0})
PRESET_SHARED = validate({"ppt": 1.0, "depart": 2.0, "tree": 1.0, "pref": 1.0})
