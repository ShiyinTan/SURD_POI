"""Compare neural cores on the same real train batch. No retrieval, IO or optimizer timing."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.global_history import build
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from src.config import set_seed
from src.city_branch.global_device import resolve_device


def benchmark(city, cfg, batch_size, repeats):
    from src.data.attention_cache import build_city, CityRows
    from src.model.route_attention import RouteAttention, make_config, combine

    set_seed(cfg["seed"])
    device = cfg["device"]
    path = build_city(
        city,
        cfg["raw"],
        cfg["tree"],
        cfg["cache"],
        cfg["train_limit"],
        cfg["seed"],
        cfg["candidates"],
    )
    model_cfg = make_config(city)
    data = CityRows(path, city, device, model_cfg["max_history"])
    joint = RouteAttention(model_cfg, data.sizes).to(device)
    net = joint.net
    # One snapshot for the dense comparator. Reuse exactly the same rows in all cases.
    ids = data.sid.cpu().numpy()
    sid = int(np.bincount(ids[data.train] + 1).argmax() - 1)
    rows = data.train[ids[data.train] == sid][:batch_size]
    _, ix, b = next(data.batches(rows, len(rows), True))
    table = data.atoms[sid + 1]
    net.attach_surd_prior(
        SimpleNamespace(teacher=table / table.sum(1, keepdim=True).clamp_min(1e-12))
    )
    cand, context, sids, z = data.ids[ix], data.context[ix], data.sid[ix], data.z[ix]
    labels = data.y[ix]
    target = (cand == labels[:, None]).long().argmax(1)

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    def dense():
        return net(b)

    def sparse():
        return combine(z, joint(b, cand, context, sids, data.atoms), cand, 1.0)

    def step(fn):
        joint.zero_grad(set_to_none=True)
        F.cross_entropy(fn(), target if fn is sparse else labels).backward()

    def measure(fn, backward):
        joint.train(backward)

        def run():
            if backward:
                step(fn)
            else:
                with torch.inference_mode():
                    fn()

        for _ in range(3):
            run()
        sync()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(repeats):
            t = perf_counter()
            run()
            sync()
            times.append((perf_counter() - t) * 1000)
        result = dict(median_ms=median(times))
        if device.startswith("cuda"):
            result["peak_allocated_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
        if backward:
            # Storage retained by autograd, excluding model parameters and resident buffers.
            excluded = {
                t.untyped_storage().data_ptr()
                for t in list(joint.parameters()) + list(joint.buffers()) + [data.atoms]
            }
            storages = {}

            def pack(x):
                s = x.untyped_storage()
                if s.data_ptr() not in excluded:
                    storages[s.data_ptr()] = s.nbytes()
                return x

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                step(fn)
            result["saved_MiB"] = sum(storages.values()) / 2**20
        joint.zero_grad(set_to_none=True)
        return result

    out = dict(
        city=city,
        device=device,
        batch=len(rows),
        width=b.poi.shape[1],
        vocab=data.sizes["n_poi"],
        k=cand.shape[1],
        repeats=repeats,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
    )
    with torch.no_grad():
        net.set_fast_xattn(False)
        baseline = dense()
        net.set_fast_xattn(True)
        test = dense()
        out["max_abs_error"] = (test - baseline).abs().max().item()
        torch.testing.assert_close(baseline, test, rtol=1e-4, atol=1e-5)
        del baseline, test
    for tag, fast, fn in [
        ("legacy_dense", False, dense),
        ("fast_dense", True, dense),
        ("joint_sparse", True, sparse),
    ]:
        net.set_fast_xattn(fast)
        out[tag] = dict(inference=measure(fn, False), forward_backward=measure(fn, True))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/global/attention.yaml")
    p.add_argument("--cities", nargs="+", default=["beijing", "bandung"])
    p.add_argument("--raw")
    p.add_argument("--cache")
    p.add_argument("--device")
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key in ["device", "raw", "cache"]:
        if getattr(args, key):
            config[key] = getattr(args, key)
    config["device"] = resolve_device(config["device"])
    build()
    results = [benchmark(c, config, args.batch_size, args.repeats) for c in args.cities]
    report = json.dumps(results, indent=2)
    print(report)
    if args.output:
        args.output.write_text(report + "\n")
