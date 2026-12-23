"""Paired test of the same full S_PPT scores with and without a saved retrieval pool."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_route_attention import resolve_device
from scripts.train_ppt import FullRows, FullPPT, build_city, metrics, predict
import numpy as np
import torch


def compare(checkpoint, ledger, raw, cache, device, batch_size):
    ck = torch.load(checkpoint, map_location=device, weights_only=True)
    if ck.get("model") not in ("ppt_full", "surd_ppt_lgbm"):
        raise ValueError("expected a full-vocabulary PPT checkpoint")
    city, cfg = ck["city"], ck["profile"]
    path = build_city(city, raw, cache)
    data = FullRows(path, city, device, cfg["max_history"])
    if ck["cache"] != path.name or not torch.equal(ck["output_ids"], data.output_ids):
        raise ValueError("data mismatch")
    model = FullPPT(cfg, data.sizes).to(device)
    model.load_state_dict(ck["state"])
    with np.load(ledger) as f:
        if str(f["key_hash"]) != data.keys["test"] or not np.array_equal(
            f["y"], data.y[torch.as_tensor(data.test, device=device)].cpu().numpy()
        ):
            raise ValueError("the two test ledgers do not match")
        pool = f["ids"]
    full, pred = predict(model, data, data.test, batch_size, pool=pool)
    y = pred["y"]
    hit = (pool == y[:, None]).any(1)
    restricted = metrics(y, pred["restricted_top"])
    result = dict(
        branch="ppt_neural_only",
        city=city,
        epoch=ck["epoch"],
        covered=int(hit.sum()),
        n=len(y),
        full=full,
        restricted=restricted,
    )
    for k in [1, 5]:
        before = (pred["restricted_top"][:, :k] == y[:, None]).any(1)
        after = (pred["top"][:, :k] == y[:, None]).any(1)
        result[f"at{k}"] = dict(
            gained=int((~before & after).sum()),
            lost=int((before & ~after).sum()),
            recovered_outside=int((~hit & after).sum()),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--pool", type=Path, required=True, help="joint predictions.npz for the same city"
    )
    p.add_argument("--raw", type=Path, default=ROOT / "replay_data")
    p.add_argument("--cache", type=Path, default=ROOT / "artifacts/ppt_cache")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.checkpoint, a.pool, a.raw, a.cache, resolve_device(a.device), a.batch_size),
            indent=2,
        )
    )
