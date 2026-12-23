"""Single-device PPT-17, full PPT and optional LightGBM experiments."""

import argparse
import csv
from datetime import datetime
import hashlib
from tempfile import TemporaryDirectory
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.global_history import build

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.config import set_seed
from src.city_branch.global_device import resolve_device
from src.data.global_replay import REVISIONS, PARTS

DEFAULT_CONFIG = ROOT / "configs/global/attention.yaml"
PPT_CONFIG = ROOT / "configs/global/ppt.yaml"
HYBRID_CONFIG = ROOT / "configs/global/ppt_lgbm.yaml"
DYNAMIC_CONFIG = ROOT / "configs/global/ppt17.yaml"
PPT17_MODES = (
    "ppt17_dynamic",
    "ppt17_static",
    "ppt17_warm",
    "ppt17_original",
    "ppt17_gated",
    "ppt17_fusion",
    "ppt17_compare",
)
TREE_MODES = ("surd_ppt_lgbm", "ppt17_compare", "ppt17_fusion")
PROFILES = {
    **dict.fromkeys(PPT17_MODES, DYNAMIC_CONFIG),
    "ppt_full": PPT_CONFIG,
    "surd_ppt_lgbm": HYBRID_CONFIG,
    "surd_xattn_lightgbm": DEFAULT_CONFIG,
}


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False) + "\n")


CITY_PPT17_LOCK_KEYS = ("rounds", "selected", "validation", "test_tuned")


def overlay_city_ppt17(city, cfg):
    """Apply configs/<city>/ppt17.yaml on top of the shared PPT-17 defaults."""
    path = ROOT / "configs" / city / "ppt17.yaml"
    if cfg.get("model") not in PPT17_MODES or not path.is_file():
        return cfg
    extra = yaml.safe_load(path.read_text()) or {}
    if not isinstance(extra, dict):
        raise ValueError(f"expected city PPT-17 config: {path}")
    train = {k: v for k, v in extra.items() if k not in CITY_PPT17_LOCK_KEYS}
    unknown = set(train) - set(cfg)
    if unknown:
        raise ValueError(f"{path} has unrecognized keys {sorted(unknown)}")
    out = {**cfg, **train}
    if "surd_route" in out:
        from src.model.ppt_full import route_name

        out["surd_route"] = route_name(out.get("surd_route", "both"))
    return out


def fit_epoch(model, data, opt, cfg):
    from src.model.route_attention import combine

    model.train()
    losses = []
    for _, ix, b in data.batches(data.train, cfg["batch_size"], training=True):
        opt.zero_grad(set_to_none=True)
        ids, sid = data.ids[ix], data.sid[ix]
        residual = model(b, ids, data.context[ix], sid, data.atoms)
        logits = combine(data.z[ix], residual, ids, 1.0)
        target = (ids == data.y[ix, None]).long().argmax(1)
        loss = F.cross_entropy(logits, target)
        loss = loss + cfg["lambda_surd"] * model.regularizer(data.y[ix], sid, data.atoms)
        loss = loss + cfg["residual_l2"] * residual.square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach())
    result = torch.stack(losses).mean().item()
    if not np.isfinite(result):
        raise ValueError("nonfinite loss")
    return result


@torch.inference_mode()
def predict(model, data, rows, size, drop_cross=False):
    model.eval()
    residual = torch.empty((len(rows), data.ids.size(1)), device=data.device)
    for local, ix, b in data.batches(rows, size):
        z = model(
            b, data.ids[ix], data.context[ix], data.sid[ix], data.atoms, drop_cross=drop_cross
        )
        residual[torch.as_tensor(local, device=data.device)] = z
    order = torch.as_tensor(rows, device=data.device)
    return tuple(x.cpu().numpy() for x in (data.ids[order], data.z[order], residual, data.y[order]))


def ranks(pred, scale):
    from src.city_branch.global_history import metrics

    ids, tree, neural, y = pred
    z = np.where(ids >= 0, tree + scale * neural, -np.inf)
    top = np.take_along_axis(ids, np.argsort(-z, axis=1, kind="stable")[:, :5], axis=1)
    return metrics(y, top), top


def select(pred, scales):
    best = None
    for scale in scales:
        m, _ = ranks(pred, scale)
        key = (m["acc1"] + m["acc5"] + m["ndcg5"], m["acc1"], -scale)
        if best is None or key > best[0]:
            best = key, scale, m
    return best


def resolved_profile(city, cfg):
    from src.model.route_attention import make_config

    profile = make_config(city, cfg["fast_xattn"])
    # The city YAML supplies the architecture. The route trainer owns training and time policy.
    profile.update(
        {
            key: cfg[key]
            for key in (
                "seed",
                "batch_size",
                "lr",
                "epochs",
                "lambda_surd",
                "protocol",
                "remove_unseen_user_poi",
            )
        }
    )
    profile.update(
        test_context="causal_all",
        train_targets="eligible_terminals",
        select_by="val",
        select_metric="composite",
        select_w_a1=1.0,
        select_w_a5=1.0,
        select_w_n5=1.0,
        early_stop_patience=0,
    )
    return profile


def run_city(city, cfg, out, checkpoint=None, ablate=False):
    from src.data.attention_cache import build_city, CityRows
    from src.model.route_attention import RouteAttention

    set_seed(cfg["seed"])
    started = perf_counter()
    path = build_city(
        city,
        cfg["raw"],
        cfg["tree"],
        cfg["cache"],
        cfg["train_limit"],
        cfg["seed"],
        cfg["candidates"],
    )
    model_cfg = resolved_profile(city, cfg)
    data = CityRows(path, city, cfg["device"], model_cfg["max_history"])
    print(city, "STHGCN", data.audit, "usable train", len(data.train), flush=True)
    model = RouteAttention(model_cfg, data.sizes).to(cfg["device"])
    print(
        city,
        "model",
        cfg["model"],
        "history",
        cfg["history"],
        "device",
        cfg["device"],
        "packed_xattn",
        model.net.blocks.packed_xattn,
        "K",
        cfg["candidates"],
        flush=True,
    )
    if cfg["fast_xattn"] and not model.net.blocks.packed_xattn:
        raise ValueError("incompatible XAttn profile")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "filter.json", data.audit)
    save_json(out / "model_config.json", model_cfg)
    log = []
    prepared = perf_counter()
    if checkpoint is None:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        best = None
        for epoch in range(1, cfg["epochs"] + 1):
            t = perf_counter()
            loss = fit_epoch(model, data, opt, cfg)
            validation = predict(model, data, data.val, cfg["eval_batch_size"])
            key, scale, val = select(validation, cfg["scales"])
            log.append(
                dict(
                    epoch=epoch, loss=loss, scale=scale, validation=val, seconds=perf_counter() - t
                )
            )
            print(
                city,
                epoch,
                "loss",
                round(loss, 5),
                "scale",
                scale,
                "val",
                val["hits1"],
                val["hits5"],
                flush=True,
            )
            if best is None or key > best:
                best = key
                torch.save(
                    dict(
                        weights=model.state_dict(),
                        city=city,
                        cache_id=path.name,
                        model_config=model_cfg,
                        epoch=epoch,
                        scale=scale,
                        val=val,
                    ),
                    out / "best.pt",
                )
        checkpoint = out / "best.pt"
        del opt
    trained = perf_counter()
    state = torch.load(checkpoint, map_location=cfg["device"], weights_only=True)
    if state["city"] != city or state["cache_id"] != path.name:
        raise ValueError("checkpoint/data mismatch")
    runtime_keys = {
        "fast_xattn",
        "train_targets",
        "test_context",
        "seed",
        "batch_size",
        "lr",
        "epochs",
        "lambda_surd",
        "select_by",
        "select_metric",
        "select_w_a1",
        "select_w_a5",
        "select_w_n5",
        "early_stop_patience",
    }
    if any(
        state["model_config"].get(k) != v for k, v in model_cfg.items() if k not in runtime_keys
    ):
        raise ValueError("checkpoint has a different model configuration")
    model.load_state_dict(state["weights"])
    scale = state["scale"]
    del state["weights"]
    test = predict(model, data, data.test, cfg["eval_batch_size"])
    base, p0 = ranks(test, 0.0)
    joint, p1 = ranks(test, scale)
    ids, tree, neural, y = test
    np.savez_compressed(
        out / "predictions.npz",
        ids=ids,
        tree=tree,
        residual=neural,
        y=y,
        top=p1,
        scale=scale,
        key_hash=data.keys["test"],
    )
    report = dict(
        city=city,
        filter=data.audit,
        model=cfg["model"],
        history=cfg["history"],
        device=cfg["device"],
        fast_xattn=model.net.blocks.packed_xattn,
        candidates=cfg["candidates"],
        train_limit=cfg["train_limit"],
        cache=path.name,
        keys=data.keys,
        sizes=data.sizes,
        selected_epoch=state["epoch"],
        scale=scale,
        validation=state["val"],
        training=log,
        train_drawn=int((data.part == 0).sum()),
        train_used=len(data.train),
        coverage=float(data.hit[data.test].mean()),
        changed1=int((p0[:, 0] != p1[:, 0]).sum()),
        gained=int(((p0[:, 0] != y) & (p1[:, 0] == y)).sum()),
        lost=int(((p0[:, 0] == y) & (p1[:, 0] != y)).sum()),
        tree=base,
        joint=joint,
        prep_s=prepared - started,
        train_val_s=trained - prepared,
        test_export_s=perf_counter() - trained,
    )
    if ablate:
        masked = predict(model, data, data.test, cfg["eval_batch_size"], drop_cross=True)
        m, p2 = ranks(masked, scale)
        report["no_cross"] = m
        report["cross_changed1"] = int((p1[:, 0] != p2[:, 0]).sum())
        report["cross_changed5"] = int((p1 != p2).any(1).sum())
        report["cross_max_delta"] = float(np.abs(scale * (test[2] - masked[2])).max())
    # Label-dependent diagnostics only after inference, with every eligible query retained.
    retrieved = int((ids == y[:, None]).any(1).sum())
    report["retrieval"] = dict(
        max_candidates=cfg["candidates"],
        covered=retrieved,
        missed=len(y) - retrieved,
        n=len(y),
    )
    print(city, f"test coverage@{cfg['candidates']}: {retrieved}/{len(y)}", flush=True)
    save_json(out / "report.json", report)
    print(
        city, "TEST", base["hits1"], "->", joint["hits1"], "changed", report["changed1"], flush=True
    )
    return report


def summary(reports, out):
    rows = []
    for r in reports:
        modes = (
            dict(r["results"])
            if "results" in r
            else (
                {"ppt_full": r["ppt_full"]}
                if "ppt_full" in r
                else {"joint": r["joint"], "tree": r["tree"]}
            )
        )
        if "surd_ppt_lgbm" in r:
            modes = {
                "surd_ppt_lgbm": r["surd_ppt_lgbm"],
                "ppt_gated": r["ppt_full"],
                "tree": r["tree"],
            }
        if "no_cross" in r:
            modes["no_cross"] = r["no_cross"]
        for mode, m in modes.items():
            neural = mode != "tree"
            rows.append(
                dict(
                    city=r["city"],
                    mode=mode,
                    history=r["history"],
                    **{k: m[k] for k in ("n", "hits1", "hits5", "acc1", "acc5", "ndcg5")},
                    coverage=r["coverage"],
                    changed1=r["changed1"] if mode == "joint" else None,
                    scale=r.get("scale") if neural else 0.0,
                    beta=r.get("beta") if mode in ("surd_ppt_lgbm", "fusion", "no_cross") else None,
                    epoch=r.get("epochs", {}).get(mode, r["selected_epoch"]) if neural else None,
                )
            )
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for mode in dict.fromkeys(r["mode"] for r in rows):
        group = [r for r in rows if r["mode"] == mode]
        macro = [np.mean([r[k] for r in group]) * 100 for k in ("acc1", "acc5", "ndcg5")]
        print(mode, "macro %", *(round(m, 3) for m in macro), flush=True)


def parse_options(argv=None, evaluation=False, *, default_config=DEFAULT_CONFIG):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--config", type=Path)
    for name in ("raw", "cache", "out"):
        p.add_argument("--" + name, type=Path)
    p.add_argument(
        "--checkpoint", "--ckpt", type=Path, required=evaluation, help="best.pt or run directory"
    )
    p.add_argument(
        "--cities", "--city", nargs="+", help="space or comma separated, default all cities"
    )
    devices = p.add_mutually_exclusive_group()
    devices.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    devices.add_argument(
        "--gpu", "--gpus", dest="gpu", help="one visible CUDA device index, e.g. 0"
    )
    p.add_argument("--model", choices=tuple(PROFILES))
    p.add_argument("--history", choices=("train_isolated", "all_target"))
    p.add_argument("--epochs", type=int)
    p.add_argument("--train-limit", type=int, help="optional shortlist experiment only")
    p.add_argument(
        "--check", action="store_true", help="check local inputs without downloading or fitting"
    )
    p.add_argument(
        "--ablate", action="store_true", help="also mask the 11 cross-source blocks after training"
    )
    # The former --no-controls switch is now implicit. Accept old invocations.
    p.add_argument("--no-controls", action="store_true", help=argparse.SUPPRESS)
    p.add_argument(
        "--resume", action="store_true", help="reuse completed cities in a matching --out run"
    )
    p.add_argument("--offline", action="store_true", help="do not download missing parquet files")
    a = p.parse_args(argv)
    saved = None
    if a.checkpoint:
        if not a.checkpoint.exists():
            p.error(f"missing checkpoint: {a.checkpoint}")
        run_file = (
            a.checkpoint if a.checkpoint.is_dir() else a.checkpoint.parent.parent
        ) / "run.json"
        if run_file.is_file():
            saved = json.loads(run_file.read_text())
            if not a.config:
                default_config = PROFILES.get(saved["config"].get("model"), DEFAULT_CONFIG)
    restore_model = saved and not a.config
    if a.model and not a.config:
        default_config = PROFILES[a.model]
    a.config = a.config or default_config
    cfg = yaml.safe_load(a.config.read_text())
    if not isinstance(cfg, dict):
        p.error("expected a training config")
    model_name = a.model or (
        saved["config"].get("model", "surd_xattn_lightgbm")
        if restore_model
        else cfg.get("model", yaml.safe_load(default_config.read_text())["model"])
    )
    if model_name not in PROFILES:
        p.error("unknown model")
    full = model_name != "surd_xattn_lightgbm"
    defaults = yaml.safe_load(PROFILES[model_name].read_text())
    if set(cfg) - set(defaults):
        p.error("unrecognized training config keys")
    cfg = {**defaults, **cfg, "model": model_name}
    if saved:
        source_model = saved["config"].get("model", "surd_xattn_lightgbm")
        extract_dynamic = (
            source_model in ("ppt17_compare", "ppt17_fusion", "ppt17_warm")
            and model_name == "ppt17_dynamic"
        )
        if source_model != cfg["model"] and not extract_dynamic:
            p.error("checkpoint belongs to a different scoring model")
        for key in set(cfg) - {"device", "cities", "fetch_missing", "model"}:
            if key in saved["config"]:
                cfg[key] = saved["config"][key]
        if a.cities is None:
            cfg["cities"] = saved["cities"] if a.checkpoint.is_dir() else [a.checkpoint.parent.name]
    if full and a.train_limit is not None:
        p.error("ppt_full trains on all eligible targets. --train-limit is only for the reranker")
    if a.cities is not None:
        a.cities = [s.strip().lower() for item in a.cities for s in item.split(",")]
    cfg.update({k: v for k, v in vars(a).items() if k in cfg and v is not None})
    if a.offline or Path(cfg["raw"]).resolve() != ROOT / "replay_data":
        cfg["fetch_missing"] = False
    if cfg.get("protocol") != "sthgcn" or cfg.get("remove_unseen_user_poi") is not True:
        p.error("scoring requires protocol=sthgcn and remove_unseen_user_poi=true")
    if saved and cfg["history"] != saved["config"].get("history", "all_target"):
        p.error("checkpoint belongs to another history policy")
    if model_name in PPT17_MODES:
        if model_name == "ppt17_warm" and (
            cfg["controller_lr"] <= 0 or cfg["controller_epochs"] < 1
        ):
            p.error("invalid second-stage training options")
        if cfg["history"] not in ("train_isolated", "all_target"):
            p.error("invalid history policy")
        if (
            len(cfg["stat_init"]) != 16
            or not all(np.isfinite(cfg["stat_init"]))
            or min(cfg["controller_hidden"], cfg["stat_lr"], cfg["neural_gain"]) <= 0
        ):
            p.error("invalid PPT-17 parameters")
        from src.model.ppt_full import route_name

        try:
            cfg["surd_route"] = route_name(cfg.get("surd_route", "both"))
        except ValueError as exc:
            p.error(str(exc))
        if model_name in ("ppt17_gated", "ppt17_original") and cfg["stat_set"] != "all":
            p.error("stat_set applies to the 17-feature heads only")
        if model_name == "ppt17_warm" and cfg.get("joint_controller_lr") is not None:
            p.error("Warm freezes its backbone. Use controller_lr, not joint_controller_lr.")
        if cfg.get("stat_set", "all") not in ("all", "first7", "new"):
            p.error("stat_set must be all, first7, or new")
        if float(cfg.get("weight_decay", 0.0) or 0.0) < 0:
            p.error("weight_decay must be non-negative")
        joint_lr = cfg.get("joint_controller_lr")
        if joint_lr is not None and float(joint_lr) <= 0:
            p.error("joint_controller_lr must be positive when set")
    elif cfg["history"] != "all_target":
        p.error("expected all_target")
    if cfg["model"] in TREE_MODES:
        if not cfg["fusion_scales"] or not all(
            np.isfinite(x) and x > 0 for x in cfg["fusion_scales"]
        ):
            p.error("hybrid needs positive finite tree coefficients")
        if cfg["tree_rounds"] < 1 or cfg["tree_leaves"] < 2 or cfg["tree_lr"] <= 0:
            p.error("invalid tree parameters")
    cities = cfg["cities"] if cfg["cities"] is not None else sorted(REVISIONS)
    if (
        not isinstance(cities, list)
        or not cities
        or any(c not in REVISIONS for c in cities)
        or len(set(cities)) != len(cities)
    ):
        p.error("invalid cities")
    if a.checkpoint:
        if not a.checkpoint.is_dir() and len(cities) != 1:
            p.error("a checkpoint file requires one city")
        for city in cities:
            if not checkpoint_path(a.checkpoint, city).is_file():
                p.error(f"missing checkpoint for {city}")
    if (
        cfg.get("candidates", 5) < 5
        or cfg.get("train_limit", 0) < 0
        or min(cfg[k] for k in ("epochs", "batch_size", "eval_batch_size")) < 1
    ):
        p.error("invalid training configuration")
    if not full and (not cfg["scales"] or min(cfg["scales"]) <= 0):
        p.error("attention scales must be positive")
    if any(type(cfg[k]) is not bool for k in ("fast_xattn", "fetch_missing")):
        p.error("fast_xattn and fetch_missing must be YAML booleans")
    if a.resume and a.out is None:
        p.error("--resume needs --out pointing to the original run")
    if a.gpu is not None:
        if not a.gpu.isdecimal():
            p.error("choose one GPU, for example --device cuda:0")
        cfg["device"] = f"cuda:{int(a.gpu)}"
    cfg = json.loads(json.dumps(cfg, default=str))
    return a, cfg, cities


def checkpoint_path(path, city):
    return path / city / "best.pt" if path is not None and path.is_dir() else path


def prepare_inputs(cfg, cities, check):
    from scripts.fetch_replay_data import fetch_missing

    raw = Path(cfg["raw"])
    if cfg["model"] in TREE_MODES:
        import lightgbm

        print("LightGBM", lightgbm.__version__, "one full-dictionary model per city", flush=True)
    if cfg["model"] != "surd_xattn_lightgbm":
        from src.data.ppt_full import fingerprint
    else:
        tree = Path(cfg["tree"])
        if not tree.is_file():
            raise FileNotFoundError(f"Missing LightGBM model {tree}")
        build()
        from src.data.attention_cache import fingerprint

    if cfg["fetch_missing"] and not check:
        fetch_missing(raw, cities)
    for city in cities:
        for split in PARTS:
            f = raw / f"tab_{city}_{split}.parquet"
            if not f.is_file():
                raise FileNotFoundError(
                    f"{f} missing. Run python scripts/fetch_replay_data.py --cities {city} --raw {raw}"
                )
    if cfg["model"] != "surd_xattn_lightgbm":
        return {c: fingerprint(c, raw) for c in cities}
    return {
        c: fingerprint(c, raw, tree, cfg["train_limit"], cfg["seed"], cfg["candidates"])
        for c in cities
    }


def run_cities(out, cities, job):
    cfg = job["config"]
    ckpt = Path(job["checkpoint"]) if job["checkpoint"] else None
    if cfg["model"] in PPT17_MODES:
        from scripts.train_ppt17 import run_city as train_city
    elif cfg["model"] != "surd_xattn_lightgbm":
        from scripts.train_ppt import run_city as train_city
    else:
        train_city = run_city
    reports = []
    for city in cities:
        city_cfg = overlay_city_ppt17(city, cfg)
        target = out / city
        if target.exists():
            report = json.loads((target / "report.json").read_text())
            if (
                report["city"] != city
                or not all(
                    (target / f).is_file()
                    for f in ["predictions.npz", "filter.json", "model_config.json"]
                )
                or (ckpt is None and not (target / "best.pt").exists())
            ):
                raise ValueError(f"incomplete previous run for {city}")
            print(city, "previous result", target, flush=True)
        else:
            # Publish only a finished city, so a failed run can be resumed safely.
            with TemporaryDirectory(dir=out) as tmp:
                staging = Path(tmp) / city
                report = train_city(
                    city, city_cfg, staging, checkpoint_path(ckpt, city), job["ablate"]
                )
                staging.rename(target)
        reports.append(report)
    return reports


def main(argv=None, *, evaluation=False, default_config=DEFAULT_CONFIG):
    a, cfg, cities = parse_options(argv, evaluation, default_config=default_config)
    cfg["device"] = resolve_device(cfg["device"])
    print(
        "Default",
        cfg["model"],
        "history",
        cfg["history"],
        "fast_xattn",
        cfg["fast_xattn"],
        "scoring",
        "all STHGCN train POIs" if cfg["model"] != "surd_xattn_lightgbm" else cfg["tree"],
        "epochs",
        cfg["epochs"],
        "device",
        cfg["device"],
        flush=True,
    )
    if a.out is not None and a.out.exists() and not a.resume:
        raise FileExistsError(f"{a.out} already exists. Use --resume or a new --out")
    inputs = prepare_inputs(cfg, cities, a.check)
    if cfg["model"] in PPT17_MODES:
        from scripts.train_ppt17 import resolved_profile as profile
    elif cfg["model"] != "surd_xattn_lightgbm":
        from scripts.train_ppt import resolved_profile as profile
    else:
        profile = resolved_profile
    profiles = {c: profile(c, overlay_city_ppt17(c, cfg)) for c in cities}
    if a.check:
        print("Inputs available:", cities, cfg["device"])
        return
    prefix = "ppt_" if cfg["model"] != "surd_xattn_lightgbm" else "joint_"
    out = a.out or Path("artifacts") / (prefix + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    job = dict(
        config=cfg,
        cities=cities,
        torch=str(torch.__version__),
        checkpoint=str(a.checkpoint) if a.checkpoint else None,
        ablate=a.ablate,
        inputs=inputs,
        profile_sha256=hashlib.sha256(json.dumps(profiles, sort_keys=True).encode()).hexdigest(),
    )
    out.mkdir(parents=True, exist_ok=a.resume)
    run_file = out / "run.json"
    if run_file.exists():
        if json.loads(run_file.read_text()) != job:
            raise ValueError("cannot resume a different run. Use a new --out")
    elif any(out.iterdir()):
        raise ValueError("refusing to resume a directory without run.json")
    else:
        save_json(run_file, job)
    print("Output", out.resolve(), flush=True)
    reports = run_cities(out, cities, job)
    summary(reports, out)


if __name__ == "__main__":
    main()
