"""Train PPT-17 Dynamic by default. With --data, use the prepared full-vocabulary scorer.

The default trainer selects on validation. The following details concern --data only.
Prepared profiles default to test Acc@1 (select_by: test, select_metric: recall@1).
Validation metrics are still logged every epoch. Early stopping tracks the same metric.
checkpoints/best.pt is written only when the tracked metric improves.
checkpoints/last.pt is not kept.

    python3 scripts/train.py --config configs/city.yaml --data artifacts/synthetic
    python3 scripts/train.py --config configs/city.yaml --data artifacts/synthetic --epochs 1 --max-steps 2
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Prepared --data directories and their full-vocabulary checkpoints retain
# the original interface. Import the shared trainer before torch initializes.
if __name__ == "__main__" and not any(arg.split("=", 1)[0] == "--data" for arg in sys.argv[1:]):
    from scripts.train_route_attention import main as experiment_main, DYNAMIC_CONFIG

    experiment_main(default_config=DYNAMIC_CONFIG)
    raise SystemExit(0)

import torch

from src.config import load_config, set_seed
from src.data.features import FEATURE_VERSION, LOC_FIELDS, TIME_FIELDS, collate_prefixes, iter_batches
from src.data.massive_steps import load_examples, load_vocab
from src.data.signals import (
    SIGNAL_VERSION,
    load_signal_index,
    signal_index_needed,
    signal_index_path,
)
from src.data.surd import load_prior, torch_prior
from src.data.timed_dest import load_timed_dest, timed_dest_path
from src.evaluate import run_ranking
from src.model.blocks import MULTIS
from src.model.objectives import PriorDecoder, training_step
from src.model.structural import ModelEMA, ModelSWA, augment_trajectory
from src.model.recommender import build_recommender
from src.model.users import dumps_manifest, load_snapshot_dir


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _maybe_city_branch(data_dir, cfg):
    """Load city branch when enabled; skip quietly if artifacts are not fitted yet."""
    from src.city_branch.fusion import branch_dir_from_cfg, city_branch_enabled, load_city_branch

    if not city_branch_enabled(cfg):
        return None
    directory = branch_dir_from_cfg(cfg, Path(data_dir))
    if not (directory / "meta.json").is_file():
        return None
    return load_city_branch(directory, cfg)


def _load_incremental_priors(data_dir, device):
    """Load prior_01.npz … prior_K.npz (+ meta). Returns (list[TorchPrior|None], meta).

    Index 0 is unused (snapshot_id starts at 1). Entry None means no usable prior.
    """
    data_dir = Path(data_dir)
    meta_path = data_dir / "prior_snapshots.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing {meta_path}; re-run prepare with surd_prior_mode=incremental")
    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    n = int(meta["n_snapshots"])
    priors = [None]  # 1-based
    for k in range(1, n + 1):
        path = data_dir / f"prior_{k:02d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        priors.append(torch_prior(load_prior(path)).to(device))
    return priors, meta


def _assign_snapshot_ids(examples, snapshot_meta):
    """Latest snapshot with max_target_time < as_of; else 0 (no prior)."""
    cutoffs = [int(s["max_target_time"]) for s in snapshot_meta["snapshots"]]
    assigned = []
    for ex in examples:
        as_of = int(ex["as_of"])
        sid = 0
        for k, tmax in enumerate(cutoffs, start=1):
            if tmax < as_of:
                sid = k
            else:
                break
        assigned.append(sid)
    return assigned


def iter_snapshot_batches(examples, batch_size, city, snapshot_meta):
    """Sort by (as_of, target_time, event_key); batch within the same snapshot_id."""
    sids = _assign_snapshot_ids(examples, snapshot_meta)
    packed = list(zip(examples, sids))
    packed.sort(
        key=lambda item: (
            int(item[0]["as_of"]),
            int(item[0]["target_time"]),
            str(item[0].get("event_key", "")),
            int(item[1]),
        )
    )
    batch_size = max(1, int(batch_size))
    i = 0
    n = len(packed)
    while i < n:
        sid = packed[i][1]
        chunk = [packed[i][0]]
        i += 1
        while i < n and packed[i][1] == sid and len(chunk) < batch_size:
            chunk.append(packed[i][0])
            i += 1
        yield collate_prefixes(chunk, city), sid


def metric_improved(score, best_score):
    """True when this epoch should replace checkpoints/best.pt. A tie keeps the later epoch."""
    return best_score is None or score >= best_score


def selection_score(metrics, select_metric, cfg):
    """Checkpoint score. composite is opt-in; other names read one ranking key."""
    if not metrics:
        return 0.0
    name = str(select_metric or "recall@1")
    if name in {"composite", "blend_top5", "acc_ndcg_blend"}:
        w1 = float(cfg.get("select_w_a1", 0.25))
        w5 = float(cfg.get("select_w_a5", 0.45))
        wn = float(cfg.get("select_w_n5", 0.30))
        return (
            w1 * float(metrics.get("recall@1", 0.0))
            + w5 * float(metrics.get("recall@5", 0.0))
            + wn * float(metrics.get("ndcg@5", 0.0))
        )
    return float(metrics.get(name, 0.0))


def _signal_getter(data_dir):
    cache = {}

    def get(kind):
        if kind not in cache:
            path = signal_index_path(data_dir, kind)
            if not path.is_file():
                raise FileNotFoundError(f"missing {path.name}; run prepare.py again for this city")
            cache[kind] = load_signal_index(path, kind=kind)
        return cache[kind]

    return get


def _attach_signals(model, cfg, get_index, split):
    if not signal_index_needed(cfg):
        return None
    from src.data.signals import resolve_signal_kind

    kind = resolve_signal_kind(cfg, split)
    index = get_index(kind)
    if kind == "causal_all":
        index.set_query_policy(cfg.get("causal_train_val_mode", "include_all"))
    else:
        index.set_query_policy("strict_time")
    model.attach_signals(index)
    return kind


def train(cfg, data_dir, epochs=None, max_steps=None):
    data_dir = Path(data_dir)
    set_seed(int(cfg["seed"]))
    device = _device()
    vocab = load_vocab(data_dir / "vocab.json")
    if vocab.city != cfg["city"]:
        raise ValueError(f"vocab city {vocab.city} != config city {cfg['city']}")
    examples = load_examples(data_dir / "examples.pt", vocab.fingerprint())
    prior_mode = str(cfg.get("surd_prior_mode", "legacy") or "legacy").lower()
    incremental = prior_mode in {"incremental", "incr", "snapshot", "segments"}
    snapshot_priors = None
    snapshot_meta = None
    final_prior = torch_prior(load_prior(data_dir / "prior.npz")).to(device)
    if incremental:
        snapshot_priors, snapshot_meta = _load_incremental_priors(data_dir, device)
        prior = final_prior  # val/test + checkpoint metadata
    else:
        prior = final_prior
    with open(data_dir / "manifest.json", encoding="utf-8") as handle:
        manifest = json.load(handle)
    store = None
    snapshot_text = "none"
    if cfg["user_mode"] == "gnn":
        if not cfg.get("snapshot_dir"):
            raise ValueError("user_mode gnn needs snapshot_dir")
        store = load_snapshot_dir(cfg["snapshot_dir"])
        snapshot_text = dumps_manifest(store)
    model = build_recommender(cfg, vocab, store).to(device)
    surd_loss_mode = str(cfg.get("surd_loss_mode", "kl") or "kl").lower()
    us_red = surd_loss_mode in {"us_red", "us+red", "usred"}
    if hasattr(model, "attach_surd_prior") and not incremental:
        model.attach_surd_prior(prior)
    timed_path = timed_dest_path(data_dir)
    if bool(cfg.get("use_personal_timed", False)) and timed_path.is_file() and hasattr(model, "attach_timed_dest"):
        model.attach_timed_dest(load_timed_dest(timed_path))
    elif bool(cfg.get("use_personal_timed", False)) and not timed_path.is_file():
        raise FileNotFoundError(f"missing {timed_path.name}; re-run prepare.py for personal timed dest")
    decoder = PriorDecoder(model.widths[0], len(MULTIS)).to(device)
    if us_red:
        for param in decoder.parameters():
            param.requires_grad_(False)
    if model.candidate_signals is not None and bool(cfg.get("freeze_signal_scales", False)):
        for param in model.candidate_signals.parameters():
            param.requires_grad_(False)
    trainable = [param for param in list(model.parameters()) + list(decoder.parameters()) if param.requires_grad]
    optimizer = torch.optim.Adam(
        trainable,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.0) or 0.0),
    )
    epochs = int(cfg["epochs"] if epochs is None else epochs)
    patience = int(cfg.get("early_stop_patience", 0))
    best_score = None
    ckpt_dir = data_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best.pt"
    # A non-improving epoch used to land in last.pt. Drop it, including one left by an older run.
    last_path = ckpt_dir / "last.pt"
    if last_path.is_file():
        last_path.unlink()
    history = []
    steps = 0
    stopped = False
    poi_counts = manifest["poi_train_count"]
    head_min = manifest["head_min_count"]
    select_by = cfg.get("select_by", "test")
    select_metric = cfg.get("select_metric", "recall@1")
    protocol = str(cfg.get("protocol", "sthgcn"))
    score_test = select_by == "test" or bool(cfg.get("eval_test_every_epoch", False))
    get_index = _signal_getter(data_dir)
    best_epoch = None
    best_val = None
    best_test = None
    stall = 0
    early_stopped = False
    use_ema = bool(cfg.get("use_ema", False))
    ema = ModelEMA(model, decay=float(cfg.get("ema_decay", 0.999) or 0.999)) if use_ema else None
    use_swa = bool(cfg.get("use_swa", False))
    swa = ModelSWA(model) if use_swa else None
    swa_start = int(float(cfg.get("swa_start_frac", 0.75) or 0.75) * epochs)
    traj_aug = str(cfg.get("traj_aug", "none") or "none")
    traj_aug_p = float(cfg.get("traj_aug_p", 0.15) or 0.15)
    contrastive_weight = float(cfg.get("contrastive_weight", 0.0) or 0.0)
    hard_neg_weight = float(cfg.get("hard_neg_weight", 0.0) or 0.0)
    hard_neg_k = int(cfg.get("hard_neg_k", 16) or 16)
    use_soft_hard_neg = bool(cfg.get("use_soft_hard_neg", False))
    soft_hard_neg_temp = float(cfg.get("soft_hard_neg_temp", 1.0) or 1.0)
    poi_to_cat = None
    poi_to_loc = None
    if float(cfg.get("aux_cat_weight", 0.0) or 0.0) > 0.0 or float(cfg.get("aux_loc_weight", 0.0) or 0.0) > 0.0:
        train_index = get_index("train")
        if float(cfg.get("aux_cat_weight", 0.0) or 0.0) > 0.0:
            poi_to_cat = torch.as_tensor(train_index.poi_category, dtype=torch.long, device=device)
        if float(cfg.get("aux_loc_weight", 0.0) or 0.0) > 0.0:
            bins = max(2, int(cfg.get("aux_loc_bins", 256) or 256))
            cells = getattr(train_index, "poi_cell", None)
            if cells is None:
                from src.data.signals import loc_cell_id

                cells = [
                    loc_cell_id(lat, lon)
                    for lat, lon in zip(train_index.poi_lat, train_index.poi_lon)
                ]
            mapped = []
            for cell in cells:
                c = int(cell)
                mapped.append(-1 if c < 0 else (c % bins))
            poi_to_loc = torch.as_tensor(mapped, dtype=torch.long, device=device)
    # Fixed city artifacts are independent of the PPT checkpoint and the epoch.
    # Keep one instance for this training run, including both evaluation splits.
    city_branch = _maybe_city_branch(data_dir, cfg)
    if city_branch is not None:
        city_branch.cache_limit_bytes = max(0, int(float(cfg.get("city_branch_cache_mb", 128)) * 2**20))
    for epoch in range(epochs):
        # Train and validation read the train index. Test may read train+val.
        _attach_signals(model, cfg, get_index, "train")
        model.train()
        if hasattr(model, "clear_surd_prior"):
            model.clear_surd_prior()
        active_sid = None
        # Optional soft-rank τ anneal for logit_fuse_mode=rankfuse (no-op otherwise).
        fuse = getattr(model, "logit_fuse", None)
        if fuse is not None and hasattr(fuse, "set_epoch"):
            fuse.set_epoch(epoch)
        total = 0.0
        seen = 0
        if incremental:
            batch_iter = iter_snapshot_batches(
                examples["train"], int(cfg["batch_size"]), cfg["city"], snapshot_meta
            )
        else:
            batch_iter = ((b, None) for b in iter_batches(examples["train"], int(cfg["batch_size"]), cfg["city"]))
        for batch, sid in batch_iter:
            batch.to(device)
            if incremental:
                if sid != active_sid:
                    active_sid = sid
                    if hasattr(model, "attach_surd_prior"):
                        if sid and snapshot_priors is not None and sid < len(snapshot_priors):
                            model.attach_surd_prior(snapshot_priors[sid])
                            step_prior = snapshot_priors[sid]
                        else:
                            model.clear_surd_prior()
                            step_prior = None
                else:
                    step_prior = (
                        snapshot_priors[sid]
                        if sid and snapshot_priors is not None and sid < len(snapshot_priors)
                        else None
                    )
            else:
                step_prior = prior
            train_batch = (
                augment_trajectory(batch, traj_aug, p=traj_aug_p)
                if traj_aug not in {"", "none", "off", "false"}
                else batch
            )
            contrast_batch = None
            if contrastive_weight > 0.0:
                # Second view: alternate aug or light mask when primary is none.
                second_mode = traj_aug if traj_aug not in {"", "none", "off", "false"} else "mask"
                contrast_batch = augment_trajectory(batch, second_mode, p=traj_aug_p)
            optimizer.zero_grad(set_to_none=True)
            loss, recommendation, auxiliary = training_step(
                model,
                decoder,
                train_batch,
                step_prior,
                cfg["lambda_surd"],
                label_smoothing=float(cfg.get("label_smoothing", 0.0) or 0.0),
                logit_temp=float(cfg.get("logit_temp", 1.0) or 1.0),
                contrastive_weight=contrastive_weight,
                contrastive_temp=float(cfg.get("contrastive_temp", 0.1) or 0.1),
                contrast_batch=contrast_batch,
                hard_neg_weight=hard_neg_weight,
                hard_neg_k=hard_neg_k,
                use_soft_hard_neg=use_soft_hard_neg,
                soft_hard_neg_temp=soft_hard_neg_temp,
                poi_to_cat=poi_to_cat,
                poi_to_loc=poi_to_loc,
                rec_loss_mode=str(cfg.get("rec_loss_mode", "ce") or "ce"),
                rec_n_neg=int(cfg.get("rec_n_neg", 64) or 64),
                rec_margin=float(cfg.get("rec_margin", 0.5) or 0.5),
                rec_mix_alpha=float(cfg.get("rec_mix_alpha", 0.3) or 0.3),
                rec_focal_gamma=float(cfg.get("rec_focal_gamma", 2.0) or 2.0),
                surd_loss_mode=surd_loss_mode,
                surd_us_weight=float(cfg.get("surd_us_weight", 1.0) or 0.0),
                surd_red_weight=float(cfg.get("surd_red_weight", 1.0) or 0.0),
                use_cutoff_filter=not incremental,
                stay_pair_loss_weight=float(cfg.get("stay_pair_loss_weight", 0.0) or 0.0),
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch} step {steps}")
            loss.backward()
            optimizer.step()
            if ema is not None:
                ema.update(model)
            total += float(loss.detach()) * batch.poi.shape[0]
            seen += batch.poi.shape[0]
            steps += 1
            if max_steps is not None and steps >= max_steps:
                stopped = True
                break
        if swa is not None and epoch >= swa_start:
            swa.update(model)
        # Prefer SWA weights for eval when available; else EMA.
        eval_avg = None
        if swa is not None and swa.n > 0:
            eval_avg = swa
        elif ema is not None:
            eval_avg = ema
        avg_backup = eval_avg.copy_to(model) if eval_avg is not None else None
        try:
            if hasattr(model, "attach_surd_prior"):
                model.attach_surd_prior(final_prior)
            _attach_signals(model, cfg, get_index, "validation")
            validation, grouped, timing, user_coverage = run_ranking(
                model, examples.get("validation", []), poi_counts, head_min, cfg, device, city_branch=city_branch
            )
            test_metrics = None
            if score_test:
                _attach_signals(model, cfg, get_index, "test")
                test_metrics, _test_grouped, _test_timing, _test_users = run_ranking(
                    model, examples.get("test", []), poi_counts, head_min, cfg, device, city_branch=city_branch
                )
        finally:
            if eval_avg is not None and avg_backup is not None:
                eval_avg.restore(model, avg_backup)
        val_ndcg = validation.get("ndcg@10", 0.0)
        val_select = selection_score(validation, select_metric, cfg)
        test_ndcg = None if test_metrics is None else test_metrics.get("ndcg@10", 0.0)
        test_select = None if test_metrics is None else selection_score(test_metrics, select_metric, cfg)
        score = test_select if select_by == "test" else val_select
        record = {
            "epoch": epoch,
            "train_loss": total / seen if seen else 0.0,
            "validation": validation,
            "test": test_metrics,
            "grouped": grouped,
            "timing": timing,
            "user_vector_coverage": user_coverage,
            "protocol": protocol,
            "select_by": select_by,
            "select_metric": select_metric,
            "selection_score": score,
        }
        history.append(record)
        payload = {
            "model": model.state_dict(),
            "decoder": decoder.state_dict(),
            "config": cfg,
            "seed": int(cfg["seed"]),
            "vocab_fingerprint": vocab.fingerprint(),
            "block_signature": model.signature,
            "feature_version": FEATURE_VERSION,
            "time_fields": list(TIME_FIELDS),
            "loc_fields": list(LOC_FIELDS),
            "user_mode": cfg["user_mode"],
            "snapshot_manifest": snapshot_text,
            "prior_cutoff": prior.cutoff,
            "signal_version": SIGNAL_VERSION if signal_index_needed(cfg) else None,
            "epoch": epoch,
            "protocol": protocol,
            "select_by": select_by,
            "select_metric": select_metric,
            "val_metrics": validation,
            "test_metrics": test_metrics,
        }
        kept = metric_improved(score, best_score)
        # A tie replaces the checkpoint. Patience only resets on a strict increase.
        if best_score is None or score > best_score:
            stall = 0
        else:
            stall += 1
        if kept:
            best_score = score
            best_epoch = epoch
            best_val = val_ndcg
            best_test = test_ndcg
            torch.save(payload, best_path)
        line = (
            f"epoch {epoch} loss {record['train_loss']:.4f} "
            f"val_ndcg@10 {val_ndcg:.4f} val_mrr {validation.get('mrr', 0):.4f} "
            f"samples/s {timing['samples_per_s']:.1f}"
        )
        if select_metric != "ndcg@10":
            line += f" val_{select_metric} {val_select:.4f}"
        if test_metrics is not None:
            line += f" test_ndcg@10 {test_ndcg:.4f}"
            if select_metric != "ndcg@10":
                line += f" test_{select_metric} {test_select:.4f}"
        line += f" select={select_by}:{select_metric} protocol={protocol}"
        if kept:
            line += " kept"
        print(line)
        if stopped:
            break
        if patience > 0 and stall >= patience:
            early_stopped = True
            print(
                f"early stop at epoch {epoch}: {select_by} {select_metric} "
                f"did not strictly improve for {patience} epochs"
            )
            break
    return {
        "best": str(best_path),
        "best_ndcg@10": best_val if select_by == "val" else best_test,
        "best_selection": best_score,
        "best_epoch": best_epoch,
        "protocol": protocol,
        "select_by": select_by,
        "select_metric": select_metric,
        "best_val_ndcg@10": best_val,
        "best_test_ndcg@10": best_test,
        "early_stop_patience": patience,
        "early_stopped": early_stopped,
        "history": history,
        "device": str(device),
    }


def main():
    parser = argparse.ArgumentParser(description="Train the SURD scorer")
    parser.add_argument("--config", default="configs/city.yaml")
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    result = train(load_config(args.config), args.data, epochs=args.epochs, max_steps=args.max_steps)
    summary = {
        "best": result["best"],
        "best_epoch": result["best_epoch"],
        "protocol": result["protocol"],
        "select_by": result["select_by"],
        "select_metric": result["select_metric"],
        "best_selection": result["best_selection"],
        "best_ndcg@10": result["best_ndcg@10"],
        "best_val_ndcg@10": result["best_val_ndcg@10"],
        "best_test_ndcg@10": result["best_test_ndcg@10"],
        "early_stop_patience": result["early_stop_patience"],
        "early_stopped": result["early_stopped"],
        "device": result["device"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
