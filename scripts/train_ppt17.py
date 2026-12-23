"""PPT-17 training, head-to-head evaluation and reload with stage-scoped history."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.train_route_attention import main, DYNAMIC_CONFIG

    main(default_config=DYNAMIC_CONFIG)
    raise SystemExit(0)

from time import perf_counter
import numpy as np
import torch
from scripts import train_ppt as old
from scripts.train_route_attention import save_json
from src.config import set_seed
from src.city_branch.global_history import metrics
from src.data.ppt17 import stage, NAMES
from src.model.ppt17 import PPT17

MODES = {
    "ppt17_dynamic": ["dynamic"],
    "ppt17_static": ["static"],
    "ppt17_warm": ["static", "dynamic"],
    "ppt17_original": ["original"],
    "ppt17_gated": ["gated"],
    "ppt17_fusion": ["dynamic", "fusion"],
    "ppt17_compare": ["original", "gated", "static", "dynamic", "fusion"],
}


def profile_for(city, cfg, kind):
    profile = old.resolved_profile(
        city, {**cfg, "model": "ppt_full" if kind == "original" else "surd_ppt_lgbm"}
    )
    profile.update(test_context=cfg["history"], variant=kind)
    if kind in ("static", "dynamic"):
        profile.update(
            {
                k: cfg[k]
                for k in (
                    "stat_lr",
                    "controller_hidden",
                    "stat_init",
                    "neural_gain",
                    "surd_route",
                    "stat_set",
                )
            }
        )
        profile["feature_order"] = list(NAMES)
    if kind in ("original", "gated") and cfg.get("surd_route", "both") != "both":
        profile["surd_route"] = cfg["surd_route"]
    return profile


def resolved_profile(city, cfg):
    return {kind: profile_for(city, cfg, kind) for kind in MODES[cfg["model"]] if kind != "fusion"}


def make_model(profile, sizes):
    if profile["variant"] in ("original", "gated"):
        return old.FullPPT(profile, sizes)
    return PPT17(profile, sizes, dynamic=profile["variant"] == "dynamic")


def optimizer(model, cfg):
    decay = float(cfg.get("weight_decay", 0.0) or 0.0)
    if not isinstance(model, PPT17):
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=decay)
    ctrl_lr = cfg.get("joint_controller_lr")
    if ctrl_lr is None:
        ctrl_lr = cfg["lr"]
    return torch.optim.Adam(
        [
            {"params": [p for p in model.net.parameters() if p.requires_grad]},
            {"params": [model.base, model.log_gain], "lr": cfg["stat_lr"]},
            {
                "params": list(model.controller.parameters()) if model.controller else [],
                "lr": float(ctrl_lr),
            },
        ],
        lr=cfg["lr"],
        weight_decay=decay,
    )


def quality(m):
    return (m["acc1"] + m["acc5"] + m["ndcg5"], m["acc1"])


def fit_neural(city, cfg, kind, profile, train, val, save):
    set_seed(cfg["seed"])
    model = make_model(profile, train.sizes).to(train.device)
    if kind in ("static", "dynamic"):
        train.prepare_sparse()
        val.prepare_sparse()
    opt = optimizer(model, cfg)
    log = []
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        t = perf_counter()
        loss = old.fit_epoch(model, train, opt, cfg)
        v, _ = old.predict(model, val, val.val, cfg["eval_batch_size"])
        log.append(dict(epoch=epoch, loss=loss, validation=v, seconds=perf_counter() - t))
        print(
            city,
            kind,
            epoch,
            "val",
            v["hits1"],
            v["hits5"],
            "loss",
            round(loss, 4),
            "s",
            round(log[-1]["seconds"], 2),
            flush=True,
        )
        if best is None or quality(v) > best:
            best = quality(v)
            torch.save(
                dict(state=model.state_dict(), profile=profile, epoch=epoch, validation=v), save
            )
    return log


def fit_controller(city, cfg, profile, train, val, save, static):
    """Alternative second stage. Keep the validation-selected Static predictor frozen."""
    set_seed(cfg["seed"])
    model = make_model(profile, train.sizes).to(train.device)
    src = model.load_state_dict(static["state"], strict=False)
    if src.unexpected_keys or set(src.missing_keys) != {
        "controller." + key for key in model.controller.state_dict()
    }:
        raise ValueError("incompatible static checkpoint")
    model.requires_grad_(False)
    model.controller.requires_grad_(True)
    opt = torch.optim.Adam(
        model.controller.parameters(),
        lr=cfg["controller_lr"],
        weight_decay=float(cfg.get("weight_decay", 0.0) or 0.0),
    )
    train.prepare_sparse()
    val.prepare_sparse()
    best = None
    log = []
    for epoch in range(1, cfg["controller_epochs"] + 1):
        t = perf_counter()
        # Gradient only for the new residual. The frozen SURD penalty is constant.
        model.train()
        model.net.eval()
        losses = []
        for _, ix, b, sid, width in train.batches(train.rows, cfg["batch_size"], training=True):
            opt.zero_grad(set_to_none=True)
            z = model(b, train, ix, sid, width)
            loss = torch.nn.functional.cross_entropy(z, train.labels[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.controller.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach() * len(ix))
        loss = torch.stack(losses).sum().item() / len(train.rows)
        if not np.isfinite(loss):
            raise ValueError("nonfinite controller loss")
        v, _ = old.predict(model, val, val.rows, cfg["eval_batch_size"])
        log.append(dict(epoch=epoch, loss=loss, validation=v, seconds=perf_counter() - t))
        print(
            city,
            "controller",
            epoch,
            "val",
            v["hits1"],
            v["hits5"],
            "s",
            round(log[-1]["seconds"], 2),
            flush=True,
        )
        if best is None or quality(v) > best:
            best = quality(v)
            torch.save(
                dict(state=model.state_dict(), profile=profile, epoch=epoch, validation=v), save
            )
    return log


def restored(state, data):
    model = make_model(state["profile"], data.sizes)
    model.load_state_dict(state["state"])
    return model.to(data.device).eval()


def assemble(city, cfg, train, val, models):
    """Fit one optional tree and choose its coefficient on validation only."""
    if train.sizes != val.sizes or not torch.equal(train.output_ids, val.output_ids):
        raise ValueError("validation vocabulary differs from training")
    ck = dict(
        city=city,
        model=cfg["model"],
        history=cfg["history"],
        models=models,
        sizes=train.sizes,
        outputs=train.output_ids.cpu(),
        train_used=len(train.rows),
        train_cache=train.path.name,
        val_cache=val.path.name,
        val_key=val.keys["validation"],
    )
    if "fusion" in MODES[cfg["model"]]:
        from scripts.ppt_fusion import evaluate, fit, SURDPPTLightGBM

        t = perf_counter()
        net = restored(models["dynamic"], train)
        train.prepare_sparse()
        ck["tree"], ck["tree_histogram"] = fit(train, net, None, cfg)
        ck["tree_fit_seconds"] = perf_counter() - t
        val.prepare_sparse()
        joint = SURDPPTLightGBM(net, ck["tree"], 1.0).eval()
        grid, _ = evaluate(
            joint,
            None,
            val,
            val.rows,
            cfg["eval_batch_size"],
            cfg["fusion_scales"],
            validation=True,
        )
        ck["beta"] = max(grid, key=lambda k: (*quality(grid[k]), -k))
        ck["validation_grid"] = grid
    return ck


def validate_checkpoint(city, cfg, ck, profiles):
    if (ck["city"], ck["history"], ck["model"]) != (city, cfg["history"], cfg["model"]):
        raise ValueError("checkpoint for another experiment")
    if {k: v["profile"] for k, v in ck["models"].items()} != profiles:
        raise ValueError("checkpoint profile mismatch")


def evaluate_city(city, cfg, ck, ablate=False):
    profile = next(iter(ck["models"].values()))["profile"]
    data = stage(city, cfg, profile, 2)
    if (
        ck["sizes"] != data.sizes
        or not torch.equal(ck["outputs"], data.output_ids.cpu())
        or ("test_cache" in ck and ck["test_cache"] != data.path.name)
    ):
        raise ValueError("test data or output vocabulary mismatch")
    ck["test_cache"] = data.path.name
    results = {}
    epochs = {k: v["epoch"] for k, v in ck["models"].items()}
    validation = {k: v["validation"] for k, v in ck["models"].items()}
    main = next(reversed(ck["models"]))
    export = dict(
        y=data.y.cpu().numpy(),
        length=data.true_length.cpu().numpy(),
        key_hash=data.keys["test"],
        output_ids=ck["outputs"].numpy(),
    )
    size = cfg["eval_batch_size"]
    for kind, state in ck["models"].items():
        model = restored(state, data)
        if kind in ("dynamic", "static"):
            data.prepare_sparse()
        if kind == "dynamic":
            weights = torch.empty(len(data.rows), len(NAMES), device=data.device)

            def record(module, args, output):
                batch, _, ix = args[:3]
                weights[ix] = batch.stat_weights

            handle = model.register_forward_hook(record)
        if kind == "dynamic" and "tree" in ck:
            from scripts.ppt_fusion import evaluate, SURDPPTLightGBM

            beta = ck["beta"]
            joint = SURDPPTLightGBM(model, ck["tree"], beta).eval()
            scores, pred = evaluate(joint, None, data, data.rows, size, [beta])
            results.update(dynamic=scores["ppt"], tree=scores["tree"], fusion=scores[beta])
            validation["fusion"] = ck["validation_grid"][beta]
            for name, pre in (("fusion", ""), ("dynamic", "ppt_"), ("tree", "tree_")):
                for key in ("top", "rank"):
                    export[name + "_" + key] = pred[pre + key]
        else:
            results[kind], pred = old.predict(model, data, data.rows, size, chronological=True)
            for key in ("top", "rank"):
                export[kind + "_" + key] = pred[key]
        if kind == "dynamic":
            handle.remove()
            export.update(weights=weights.cpu().numpy(), feature_order=np.asarray(NAMES))
        if ablate and kind == main:
            # Cross-block diagnostic always refers to the primary neural branch alone.
            results["no_cross"], pred = old.predict(
                model, data, data.rows, size, drop_cross=True, chronological=True
            )
            for key in ("top", "rank"):
                export["no_cross_" + key] = pred[key]
    for name, m in results.items():
        for bucket, mask in (("singleton", export["length"] == 1), ("multi", export["length"] > 1)):
            if mask.any():
                m[bucket] = metrics(export["y"][mask], export[name + "_top"][mask])
    primary = "fusion" if "tree" in ck else main
    export.update(top=export[primary + "_top"], rank=export[primary + "_rank"])
    report = dict(
        city=city,
        filter=data.audit,
        model=cfg["model"],
        history=cfg["history"],
        device=cfg["device"],
        sizes=data.sizes,
        train_used=ck["train_used"],
        cache=[ck[k + "_cache"] for k in ("train", "val", "test")],
        keys=dict(validation=ck["val_key"], test=data.keys["test"]),
        epochs=epochs,
        selected_epoch=epochs[main],
        validation=validation,
        results=results,
        coverage=1.0,
        primary=primary,
    )
    if "tree" in ck:
        for k in ("beta", "tree_histogram", "tree_fit_seconds", "validation_grid"):
            report[k] = ck[k]
    if "weights" in export:
        w = export["weights"]
        report["controller"] = dict(
            order=list(NAMES), mean=w.mean(0).tolist(), std=w.std(0).tolist()
        )
    return report, export


def run_city(city, cfg, out, checkpoint=None, ablate=False):
    started = perf_counter()
    profiles = resolved_profile(city, cfg)
    first = next(iter(profiles.values()))
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "model_config.json", profiles)
    log = {}
    if checkpoint is None:
        train = stage(city, cfg, first, 0)
        val = stage(city, cfg, first, 1)
        print(
            city,
            "full vocab",
            train.sizes["n_poi"],
            "train",
            len(train.rows),
            "validation",
            len(val.rows),
            flush=True,
        )
        states = {}
        for kind, profile in profiles.items():
            path = out / "epoch.pt"
            if cfg["model"] == "ppt17_warm" and kind == "dynamic":
                log[kind] = fit_controller(city, cfg, profile, train, val, path, states["static"])
            else:
                log[kind] = fit_neural(city, cfg, kind, profile, train, val, path)
            states[kind] = torch.load(path, map_location="cpu", weights_only=True)
            path.unlink()
        ck = assemble(city, cfg, train, val, states)
        del train, val
    else:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cfg["model"] == "ppt17_dynamic" and ck["model"] in (
            "ppt17_compare",
            "ppt17_fusion",
            "ppt17_warm",
        ):
            ck["models"] = {"dynamic": ck["models"]["dynamic"]}
            ck["model"] = "ppt17_dynamic"
            ck.pop("tree", None)
    validate_checkpoint(city, cfg, ck, profiles)
    trained = perf_counter()
    report, pred = evaluate_city(city, cfg, ck, ablate)
    if checkpoint is None:
        torch.save(ck, out / "best.pt")
    np.savez_compressed(out / "predictions.npz", **pred)
    report.update(
        training=log, train_val_s=trained - started, test_export_s=perf_counter() - trained
    )
    save_json(out / "filter.json", report["filter"])
    save_json(out / "report.json", report)
    print(city, "test hits1", {k: m["hits1"] for k, m in report["results"].items()}, flush=True)
    return report
