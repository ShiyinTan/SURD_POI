"""Change only P in real singleton examples. Measure each P-containing interaction block."""

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from src.data.ppt_full import FullRows, build_city, read_events
from src.model.ppt_full import FullPPT


@torch.inference_mode()
def probe(checkpoint, raw, cache):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck.get("model") != "surd_ppt_lgbm":
        raise ValueError("this probe needs a gated hybrid checkpoint")
    city = ck["city"]
    cfg = ck["profile"]
    path = build_city(city, raw, cache)
    if path.name != ck["cache"]:
        raise ValueError("different input files")
    d = FullRows(path, city, "cpu", cfg["max_history"])
    a = read_events(path)
    model = FullPPT(cfg, d.sizes)
    model.load_state_dict(ck["state"])
    net = model.net.eval()
    rows = d.test[d.length[d.test] == 1]
    first = np.full(d.sizes["n_poi_in"] - 2, np.iinfo(np.int64).max, np.int64)
    ok = a["p"] < len(first)
    np.minimum.at(first, a["p"][ok], a["t"][ok])
    earliest = sorted(d.output_ids.tolist(), key=lambda p: (first[p], p))[:2]
    stats = []
    indices = [i for i, n in enumerate(net.blocks.names) if "P" in n and len(n) >= 2]
    assert len(indices) == 7
    # Each query gets the earliest different, eligible POI observed before its cutoff.
    for loc, ix, b, _, _ in d.batches(rows, 256):
        alt = copy.copy(b)
        val = np.array(
            [
                next(
                    (p + 2 for p in earliest if p + 2 != int(venue) and first[p] < time), int(venue)
                )
                for venue, time in zip(b.poi[:, 0], d.time[rows[loc]])
            ]
        )
        alt.poi = torch.as_tensor(val)[:, None]
        used = alt.poi[:, 0] != b.poi[:, 0]
        states = [net.encoder(z, states_only=True) for z in [b, alt]]
        changes = []
        for flag in [False, True]:
            net.blocks.seq_xattn.query_residual = flag
            vecs = [torch.stack(net.blocks.forward_sequence(x, b.valid)[0], 1) for x in states]
            delta = (vecs[0] - vecs[1]).norm(dim=-1)
            assert (
                delta[
                    :,
                    [
                        i
                        for i, n in enumerate(net.blocks.names)
                        if len(n) >= 2 and "P" not in n and n != "base"
                    ],
                ].max()
                < 1e-6
            )
            changes.append(delta[:, indices].cpu().numpy())
        if used.any():
            stats.append(np.stack(changes, axis=1)[used.numpy()])
    if not stats:
        raise ValueError("no eligible singleton pairs")
    diff = np.concatenate(stats)
    return dict(
        city=city,
        order=["gate_and_residual_off", "gate_and_residual_on"],
        singleton_count=len(rows),
        n=len(diff),
        all_changed=[int((m.min(1) > 1e-6).sum()) for m in diff.transpose(1, 0, 2)],
        max=[float(d.max()) for d in diff.transpose(1, 0, 2)],
        median=[float(np.median(d)) for d in diff.transpose(1, 0, 2)],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="one city best.pt")
    parser.add_argument("--raw", type=Path, default=ROOT / "replay_data")
    parser.add_argument("--cache", type=Path, default=ROOT / "artifacts/ppt_cache")
    args = parser.parse_args()
    print(json.dumps(probe(args.checkpoint, args.raw, args.cache), indent=2))
