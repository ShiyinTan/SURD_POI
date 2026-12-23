"""Train or reload S_PPT with full softmax, no candidate retrieval."""

from time import perf_counter

if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.train_route_attention import main, PPT_CONFIG

    main(default_config=PPT_CONFIG)
    raise SystemExit(0)

import numpy as np
import torch
import torch.nn.functional as F

from src.config import load_config, set_seed
from src.data.global_replay import ROOT
from src.data.ppt_full import FullRows, build_city
from src.model.ppt_full import FullPPT
from src.city_branch.global_history import metrics
from scripts.train_route_attention import save_json


def resolved_profile(city, cfg):
    c = load_config(ROOT / "configs" / city / f"{city}-xattn-ppt.yaml")
    for k in (
        "seed",
        "epochs",
        "lr",
        "batch_size",
        "lambda_surd",
        "fast_xattn",
        "protocol",
        "remove_unseen_user_poi",
    ):
        c[k] = cfg[k]
    c.update(
        train_targets="last_only",
        surd_num_segments=None,
        surd_snapshot_schedule="256_then_x1.5",
        test_context="causal_all",
        select_by="val",
        eval_test_every_epoch=False,
        select_metric="acc1+acc5+ndcg5",
        encoder_valid_positions=True,
        rec_loss_mode="full_ce",
        rec_n_neg=0,
        surd_history_index="output_id",
        surd_prior_mode="incremental",
        surd_route_time="after_cutoff",
    )
    if cfg["model"] == "surd_ppt_lgbm":
        c.update(synergy_query_residual=True, synergy_seq_q_mode="prefer_p")
    return c


def fit_epoch(model, data, opt, cfg):
    model.train()
    losses = []
    for _, ix, b, sid, width in data.batches(data.train, cfg["batch_size"], training=True):
        opt.zero_grad(set_to_none=True)
        scores = model(b, data, ix, sid, width)
        loss = F.cross_entropy(scores, data.labels[ix])
        loss = loss + cfg["lambda_surd"] * model.regularizer(
            data.labels[ix], data.sid[ix], data.atoms, data.y[ix]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.detach() * len(ix))
    value = torch.stack(losses).sum().item() / len(data.train)
    if not np.isfinite(value):
        raise ValueError("nonfinite training loss")
    return value


def full_ranking(scores, labels):
    """Exact rank and top five without sorting V columns. Equal scores prefer lower IDs."""
    y = scores.gather(1, labels[:, None])
    cols = torch.arange(scores.shape[1], device=scores.device)
    ranks = (scores > y).sum(1) + ((scores == y) & (cols < labels[:, None])).sum(1) + 1
    remaining = scores.clone()
    top = []
    for _ in range(5):
        best = remaining.argmax(1, keepdim=True)
        top.append(best)
        remaining.scatter_(1, best, -torch.inf)
    return torch.cat(top, 1), ranks


@torch.inference_mode()
def predict(model, data, rows, size, drop_cross=False, pool=None, *, chronological=False):
    model.eval()
    top = torch.empty((len(rows), 5), dtype=torch.long, device=data.device)
    ranks = torch.empty(len(rows), dtype=torch.long, device=data.device)
    finite = []
    if pool is not None:
        masked = torch.empty_like(top)
        restricted = torch.as_tensor(pool, dtype=torch.long, device=data.device)
        if restricted.ndim != 2 or len(restricted) != len(rows) or restricted.size(1) < 5:
            raise ValueError("invalid comparison pool")
        compact = data.signals.column[restricted.clamp_min(0)]
        if (compact[restricted >= 0] >= len(data.output_ids)).any():
            raise ValueError("comparison pool contains ineligible POIs")
    for local, ix, b, sid, width in data.batches(rows, size, training=chronological):
        scores = model(b, data, ix, sid, width, drop_cross=drop_cross)
        finite.append(torch.isfinite(scores).all())
        # Stable ties in ascending raw POI order, including the rank-five boundary.
        best, rank = full_ranking(scores, data.labels[ix])
        idx = torch.as_tensor(local, device=data.device)
        top[idx] = data.output_ids[best]
        if pool is not None:
            # Diagnostic only. Do not recompute the full-vocabulary normalization.
            ids = restricted[idx].sort(1).values
            cols = data.signals.column[ids.clamp_min(0)].masked_fill(ids < 0, 0)
            z = scores.gather(1, cols).masked_fill(ids < 0, -torch.inf)
            keep = torch.argsort(z, dim=1, descending=True, stable=True)[:, :5]
            masked[idx] = ids.gather(1, keep)
        ranks[idx] = rank
    if not torch.stack(finite).all():
        raise ValueError("nonfinite full-vocabulary score")
    y = data.y[torch.as_tensor(rows, device=data.device)].cpu().numpy()
    top, ranks = top.cpu().numpy(), ranks.cpu().numpy()
    pred = dict(y=y, top=top, rank=ranks)
    if pool is not None:
        pred["restricted_top"] = masked.cpu().numpy()
    return (
        dict(**metrics(y, top), mean_rank=float(ranks.mean()), mrr=float((1 / ranks).mean())),
        pred,
    )


def run_city(city, cfg, out, checkpoint=None, ablate=False):
    set_seed(cfg["seed"])
    start = perf_counter()
    path = build_city(city, cfg["raw"], cfg["cache"])
    profile = resolved_profile(city, cfg)
    data = FullRows(path, city, cfg["device"], profile["max_history"])
    model = FullPPT(profile, data.sizes).to(cfg["device"])
    if cfg["fast_xattn"] and not model.net.blocks.packed_xattn:
        raise ValueError("incompatible XAttn profile")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "filter.json", data.audit)
    save_json(out / "model_config.json", profile)
    print(
        city,
        "S_PPT full",
        data.sizes["n_poi"],
        "POIs | Train/Val/Test",
        len(data.train),
        len(data.val),
        len(data.test),
        flush=True,
    )
    history = []
    prepared = perf_counter()
    training = checkpoint is None
    if training:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        best = None
        checkpoint = out / "best.pt"
        for epoch in range(1, cfg["epochs"] + 1):
            t = perf_counter()
            loss = fit_epoch(model, data, opt, cfg)
            val, _ = predict(model, data, data.val, cfg["eval_batch_size"])
            log = dict(epoch=epoch, loss=loss, validation=val, seconds=perf_counter() - t)
            history.append(log)
            key = (val["acc1"] + val["acc5"] + val["ndcg5"], val["acc1"])
            print(
                city,
                epoch,
                "loss",
                round(loss, 5),
                "val",
                val["hits1"],
                val["hits5"],
                "s",
                round(log["seconds"], 2),
                flush=True,
            )
            if best is None or key > best:
                best = key
                torch.save(
                    dict(
                        city=city,
                        model=cfg["model"],
                        cache=path.name,
                        epoch=epoch,
                        profile=profile,
                        state=model.state_dict(),
                        output_ids=data.output_ids,
                    ),
                    checkpoint,
                )
    if training:
        del opt
    ck = torch.load(checkpoint, map_location=cfg["device"], weights_only=True)
    if (
        ck["city"] != city
        or ck["model"] != cfg["model"]
        or ck["cache"] != path.name
        or ck["profile"] != profile
        or not torch.equal(ck["output_ids"], data.output_ids)
    ):
        raise ValueError("PPT checkpoint, profile or data mismatch")
    model.load_state_dict(ck["state"])
    if cfg["model"] == "surd_ppt_lgbm":
        from scripts.ppt_fusion import complete

        details, pred = complete(model, data, path, cfg, ck, checkpoint, training, ablate)
    else:
        val, _ = predict(model, data, data.val, cfg["eval_batch_size"])
        t = perf_counter()
        test, pred = predict(model, data, data.test, cfg["eval_batch_size"])
        details = dict(validation=val, ppt_full=test, test_seconds=perf_counter() - t)
        if ablate:
            details["no_cross"], _ = predict(model, data, data.test, cfg["eval_batch_size"], True)
    report = dict(
        city=city,
        model=cfg["model"],
        history=cfg["history"],
        device=cfg["device"],
        filter=data.audit,
        sizes=data.sizes,
        keys=data.keys,
        cache=path.name,
        train_used=len(data.train),
        training=history,
        selected_epoch=ck["epoch"],
        **details,
        coverage=1.0,
        no_earlier_visit=int(data.cold[data.test].sum()),
        prepare_seconds=prepared - start,
        alpha=model.net.logit_fuse.w_logits.detach().softmax(0).cpu().tolist(),
    )
    np.savez(
        out / "predictions.npz",
        **pred,
        q=data.q_np[data.test],
        cold=data.cold[data.test],
        output_ids=data.output_ids.cpu().numpy(),
        key_hash=data.keys["test"],
    )
    save_json(out / "report.json", report)
    print(city, "S_PPT test", report["ppt_full"], flush=True)
    return report
