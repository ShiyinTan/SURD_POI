"""Exact full-vocabulary ranks and top-k.

Ties keep the smaller output row. Block top-k uses the same rule, so it matches a full sort
when the scores are exact. Rank is 1-based. With one relevant POI, Recall@K is a hit,
NDCG@K is 1/log2(rank+1) on a hit, and MRR is 1/rank.
"""

import time
from copy import copy

import numpy as np
import torch

from src.data.features import iter_batches
from src.model.blocks import resolve_history_widths


def _order_scores(scores, indices, k):
    # Sort by index first, then by score. Stable score order keeps the smaller index on a tie.
    by_index = torch.argsort(indices, dim=-1, descending=False, stable=True)
    scores = scores.gather(1, by_index)
    indices = indices.gather(1, by_index)
    by_score = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :k]
    return scores.gather(1, by_score), indices.gather(1, by_score)


def exact_blockwise_topk(query, weight, bias, k, chunk=4096, extra=None):
    rows = weight.shape[0]
    if k < 1 or k > rows:
        raise ValueError(f"k must be in 1..{rows}, got {k}")
    best_scores = None
    best_index = None
    for start in range(0, rows, chunk):
        end = min(start + chunk, rows)
        scores = query @ weight[start:end].T + bias[start:end]
        if extra is not None:
            scores = scores + extra[:, start:end]
        local = torch.arange(end - start, device=query.device).view(1, -1).expand(query.shape[0], -1)
        take = min(k, end - start)
        picked_scores, picked_local = _order_scores(scores, local, take)
        picked_index = picked_local + start
        if best_scores is None:
            best_scores, best_index = picked_scores, picked_index
            continue
        merged_scores = torch.cat([best_scores, picked_scores], dim=1)
        merged_index = torch.cat([best_index, picked_index], dim=1)
        best_scores, best_index = _order_scores(merged_scores, merged_index, k)
    return best_scores, best_index


def true_ranks(query, weight, bias, labels, chunk=4096, extra=None):
    true = (query * weight.index_select(0, labels)).sum(-1) + bias.index_select(0, labels)
    if extra is not None:
        true = true + extra.gather(1, labels.view(-1, 1)).squeeze(1)
    ranks = torch.ones(labels.shape[0], dtype=torch.long, device=query.device)
    span = torch.arange(weight.shape[0], device=query.device)
    for start in range(0, weight.shape[0], chunk):
        end = min(start + chunk, weight.shape[0])
        scores = query @ weight[start:end].T + bias[start:end]
        if extra is not None:
            scores = scores + extra[:, start:end]
        index = span[start:end].view(1, -1)
        not_self = index != labels[:, None]
        ahead = (scores > true[:, None]) & not_self
        tie_ahead = (scores == true[:, None]) & (index < labels[:, None])
        ranks = ranks + (ahead | tie_ahead).sum(dim=1)
    return ranks


def _topk_rerank(scores, content, k, mix):
    """Rescore the current top-k pool with a content blend; leave the tail unchanged.

    Monotonic transforms of the fused score cannot change order, so the second
    score is the raw content logit. Membership of the pool stays the fused top-k;
    only the order inside that pool can change, which is what Acc@5 / NDCG@5 see
    when k >= 5.
    """
    k = max(1, min(int(k), scores.shape[-1]))
    mix = min(max(float(mix), 0.0), 1.0)
    topv, topi = scores.topk(k, dim=-1)
    sec = content.gather(1, topi)

    def _z(x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (x - mean) / std

    blended = (1.0 - mix) * _z(topv) + mix * _z(sec)
    masked = scores.clone()
    masked.scatter_(1, topi, float("-inf"))
    floor = masked.max(dim=-1, keepdim=True).values
    placed = floor + 1.0 + (blended - blended.min(dim=-1, keepdim=True).values)
    out = scores.clone()
    out.scatter_(1, topi, placed)
    return out


def _ranks_from_scores(scores, labels):
    true = scores.gather(1, labels.view(-1, 1)).squeeze(1)
    index = torch.arange(scores.shape[1], device=scores.device).view(1, -1)
    not_self = index != labels.view(-1, 1)
    ahead = (scores > true.unsqueeze(1)) & not_self
    tie_ahead = (scores == true.unsqueeze(1)) & (index < labels.view(-1, 1))
    return 1 + (ahead | tie_ahead).sum(dim=1)


def ranking_metrics(ranks, ks):
    ranks = ranks.float()
    empty = ranks.numel() == 0
    out = {
        "n": int(ranks.numel()),
        "mrr": 0.0 if empty else (1.0 / ranks).mean().item(),
        "mean_rank": 0.0 if empty else ranks.mean().item(),
        "median_rank": 0.0 if empty else float(np.median(ranks.detach().cpu().numpy())),
    }
    for k in ks:
        hit = ranks <= k
        out[f"recall@{k}"] = 0.0 if empty else hit.float().mean().item()
        gain = torch.where(hit, 1.0 / torch.log2(ranks + 1.0), torch.zeros_like(ranks))
        out[f"ndcg@{k}"] = 0.0 if empty else gain.mean().item()
    return out


def coverage_counts(n_targets, n_closed):
    n_targets = int(n_targets)
    n_closed = int(n_closed)
    return {
        "n_targets": n_targets,
        "n_closed": n_closed,
        "n_oov": n_targets - n_closed,
        "coverage": (n_closed / n_targets) if n_targets else 0.0,
    }


def metrics_by_mask(ranks, masks, ks):
    report = {}
    for name, mask in masks.items():
        report[name] = ranking_metrics(ranks[mask], ks) if int(mask.sum()) else {"n": 0}
    return report


@torch.no_grad()
def predict_topk(model, batch, vocab, k, chunk):
    eval_mode = str(getattr(model, "surd_eval_mode", "") or "").lower()
    if not eval_mode:
        # Fall back to cfg-like attribute if set on module; else legacy.
        eval_mode = "legacy"
    if eval_mode in {"model_forward", "forward", "model"}:
        scores = model(batch)
        top = scores.topk(min(int(k), scores.shape[-1]), dim=-1)
        return vocab.decode_output(top.indices), top.values
    query = model.encode_query(batch)
    scores, index = exact_blockwise_topk(query, model.W, model.b, k, chunk, extra=model.extra_logits(batch))
    return vocab.decode_output(index), scores


def output_dim_ok(cfg):
    widths = resolve_history_widths(cfg)
    return sum(widths) + int(cfg["user_dim"]) == int(cfg["output_dim"])


@torch.no_grad()
def run_ranking(model, examples, poi_counts, head_min, cfg, device, city_branch=None):
    model.eval()
    ks = tuple(int(k) for k in cfg["topk"])
    eval_mode = str(cfg.get("surd_eval_mode", getattr(model, "surd_eval_mode", "legacy")) or "legacy").lower()
    model_forward = eval_mode in {"model_forward", "forward", "model"}
    if not examples:
        empty = ranking_metrics(torch.zeros(0), ks)
        timing = {"samples_per_s": 0.0, "latency_p50": 0.0, "latency_p95": 0.0, "n": 0}
        return empty, {}, timing, 0.0
    from src.city_branch.causal import CausalDepart
    from src.city_branch.fusion import city_branch_enabled
    from src.city_branch.runtime import apply_city_branch

    use_branch = city_branch is not None and city_branch_enabled(cfg)
    ranks = []
    head = []
    covered = []
    latencies = []
    started = time.perf_counter()
    seen = 0
    if model_forward and use_branch and isinstance(city_branch.depart, CausalDepart):
        city_branch.depart.plan(examples)
    for batch in iter_batches(examples, int(cfg["batch_size"]), cfg["city"]):
        # Batch.to replaces tensor attributes. A shallow copy retains the CPU
        # inputs for the city branches without another device synchronization.
        branch_batch = copy(batch) if model_forward and use_branch else None
        batch.to(device)
        tick = time.perf_counter()
        if model_forward:
            scores = model(batch)
            if use_branch:
                scores = apply_city_branch(scores, branch_batch, city_branch, cfg)
            if bool(cfg.get("topk_rerank", False)):
                # Optional rerank still uses content-only as the secondary view.
                content = model.encode_query(batch) @ model.W.T + model.b
                scores = _topk_rerank(
                    scores,
                    content,
                    int(cfg.get("topk_rerank_k", 20) or 20),
                    float(cfg.get("topk_rerank_mix", 0.35) or 0.0),
                )
            rank = _ranks_from_scores(scores, batch.y)
        else:
            query = model.encode_query(batch)
            if bool(cfg.get("topk_rerank", False)):
                content = query @ model.W.T + model.b
                extra = model.extra_logits(batch)
                scores = content if extra is None else content + extra
                scores = _topk_rerank(
                    scores,
                    content,
                    int(cfg.get("topk_rerank_k", 20) or 20),
                    float(cfg.get("topk_rerank_mix", 0.35) or 0.0),
                )
                rank = _ranks_from_scores(scores, batch.y)
            else:
                rank = true_ranks(
                    query, model.W, model.b, batch.y, int(cfg["score_chunk"]), extra=model.extra_logits(batch)
                )
        latencies.append(time.perf_counter() - tick)
        ranks.append(rank.detach().cpu())
        labels = batch.y.detach().cpu().tolist()
        head.append(torch.tensor([float(poi_counts[int(y)]) >= float(head_min) for y in labels], dtype=torch.bool))
        # Known user = a usable vector, for lookup, gnn, and none. uid != 0 is only the lookup id.
        _, mask = model.user_provider(batch)
        covered.append((mask.squeeze(-1) > 0).detach().cpu())
        seen += batch.poi.shape[0]
    elapsed = time.perf_counter() - started
    ranks = torch.cat(ranks)
    head = torch.cat(head)
    covered = torch.cat(covered)
    latency = np.asarray(latencies, dtype=np.float64)
    timing = {
        "samples_per_s": seen / elapsed if elapsed else 0.0,
        "latency_p50": float(np.percentile(latency, 50)),
        "latency_p95": float(np.percentile(latency, 95)),
        "n": seen,
    }
    grouped = metrics_by_mask(
        ranks,
        {
            "head_poi": head,
            "tail_poi": ~head,
            "known_user": covered,
            "unknown_user": ~covered,
        },
        ks,
    )
    coverage = float(covered.float().mean()) if covered.numel() else 0.0
    return ranking_metrics(ranks, ks), grouped, timing, coverage
