"""Validation-only late fusion of the gated PPT network and one full-dictionary LightGBM."""

from time import perf_counter

import numpy as np
import torch

from src.city_branch.global_history import metrics, read_events
from src.model.full_tree import fit
from src.model.ppt_lgbm import SURDPPTLightGBM
from scripts.train_ppt import full_ranking


@torch.inference_mode()
def evaluate(model, events, data, rows, size, scales, *, validation=False, drop_cross=False):
    # Relative fusion scales share exactly the same logits. Neither branch gets a veto.
    model.eval()
    links = model.stream(events, data)
    modes = list(scales) if validation else [scales[0], "ppt", "tree"]
    index = torch.as_tensor(rows, device=data.device)
    top = {k: torch.empty((len(rows), 5), device=data.device, dtype=torch.long) for k in modes}
    ranks = {k: torch.empty(len(rows), device=data.device, dtype=torch.long) for k in modes}
    finite = []
    for local, ix, b, sid, width in data.batches(rows, size, training=True):
        dst = torch.as_tensor(local, device=data.device)
        neural, lgb = model(
            b,
            data,
            ix,
            sid,
            width,
            links,
            data.q_np[rows[local]],
            drop_cross=drop_cross,
            return_parts=True,
        )
        finite.append(torch.isfinite(neural).all() & torch.isfinite(lgb).all())
        for mode in modes:
            if mode == "ppt":
                z = neural
            elif mode == "tree":
                z = lgb
            else:
                z = model.fuse(neural, lgb, mode)
            if validation:
                # Only the target rank is needed for selection.
                label = data.labels[ix, None]
                target = z.gather(1, label)
                cols = torch.arange(z.shape[1], device=z.device)
                ranks[mode][dst] = 1 + (z > target).sum(1) + ((z == target) & (cols < label)).sum(1)
            else:
                best, rank = full_ranking(z, data.labels[ix])
                top[mode][dst] = data.output_ids[best]
                ranks[mode][dst] = rank
    if not torch.stack(finite).all():
        raise ValueError("nonfinite score in fusion")
    results = {}
    pred = dict(y=data.y[index].cpu().numpy(), length=data.length[rows])
    for mode in modes:
        rank = ranks[mode].cpu().numpy()
        hit = rank <= 5
        results[mode] = dict(
            n=len(rank),
            hits1=int((rank == 1).sum()),
            hits5=int(hit.sum()),
            acc1=float((rank == 1).mean()),
            acc5=float(hit.mean()),
            ndcg5=float((hit / np.log2(1 + rank)).mean()),
            mrr=float((1 / rank).mean()),
            mean_rank=float(rank.mean()),
        )
        if not validation:
            prefix = (mode + "_") if isinstance(mode, str) else ""
            pred[prefix + "rank"] = rank
            pred[prefix + "top"] = top[mode].cpu().numpy()
            mask = pred["length"] == 1
            if mask.any():
                results[mode]["singleton"] = metrics(pred["y"][mask], pred[prefix + "top"][mask])
    return results, pred


def complete(model, data, path, cfg, ck, checkpoint, training, ablate):
    events = read_events(path)
    size = cfg["eval_batch_size"]
    start = perf_counter()
    if training:
        ck["tree"], ck["tree_histogram"] = fit(data, model, events, cfg)
    joint = SURDPPTLightGBM(model, ck["tree"], ck.get("beta", 1.0)).eval()
    fitted = perf_counter()
    scales = cfg["fusion_scales"] if training else [ck["beta"]]
    val, _ = evaluate(joint, events, data, data.val, size, scales, validation=True)

    def quality(beta):
        m = val[beta]
        return m["acc1"] + m["acc5"] + m["ndcg5"], m["acc1"], -beta

    best = max(scales, key=quality)
    joint.beta = best
    if training:
        ck["beta"] = best
        torch.save(ck, checkpoint)
    t = perf_counter()
    test, pred = evaluate(joint, events, data, data.test, size, [best])
    info = dict(
        validation=val[best],
        validation_grid=val,
        beta=best,
        tree_histogram=ck["tree_histogram"],
        tree_fit_seconds=fitted - start,
        test_seconds=perf_counter() - t,
        ppt_full=test["ppt"],
        tree=test["tree"],
        surd_ppt_lgbm=test[best],
    )
    if ablate:
        cross, _ = evaluate(joint, events, data, data.test, size, [best], drop_cross=True)
        info["no_cross"] = cross[best]
    print(data.city, "tree beta", best, "hybrid", test[best], flush=True)
    return info, pred
