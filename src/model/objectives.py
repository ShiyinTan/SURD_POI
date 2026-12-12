"""Full-vocabulary cross-entropy plus a reliability-weighted SURD penalty on trajectory blocks.

Predicted 26-vector for one POI, using only the first 16 blocks of W (not the user block):

    pi        normalized L2 norms of the 16 blocks
    dR        softmax over a linear map of the unit base block, 11 redundant shares
    r_hat     [pi_P, pi_C, pi_T, pi_L, pi_base * dR, pi of the 11 multi blocks]

r_hat sums to 1. The 11 redundant entries sum to the base share.
KL is D_KL(teacher || r_hat) with natural logs. Teacher zeros add nothing.
The denominator is the number of distinct eligible labels, including rows with no prior.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks import EPS, MULTIS, l2_normalize


class PriorDecoder(nn.Module):
    def __init__(self, base_width, n_redundant):
        super().__init__()
        self.linear = nn.Linear(base_width, n_redundant)

    def forward(self, base_block):
        return torch.softmax(self.linear(l2_normalize(base_block)), dim=-1)


def history_shares(weight_rows, widths):
    parts = torch.split(weight_rows.float(), tuple(widths), dim=-1)
    norms = torch.stack([part.norm(dim=-1) for part in parts], dim=-1) + EPS
    shares = norms / norms.sum(dim=-1, keepdim=True)
    return shares, parts


def predicted_surd(weight_rows, widths, decoder):
    shares, parts = history_shares(weight_rows, widths)
    redundant = decoder(parts[0])
    if redundant.shape[-1] != len(MULTIS):
        raise ValueError("redundancy head width must equal the number of multi-source blocks")
    return torch.cat([shares[:, 1:5], shares[:, :1] * redundant, shares[:, 5:]], dim=-1)


def kl_rows(teacher, prediction):
    safe = prediction.clamp_min(EPS)
    log_teacher = torch.where(teacher > 0, teacher.clamp_min(EPS).log(), torch.zeros_like(teacher))
    return (teacher * (log_teacher - safe.log())).sum(dim=-1)


def prior_loss(output_weight, labels, prior, widths, decoder):
    if labels.numel() == 0:
        return output_weight.new_zeros(())
    chosen = torch.unique(labels)
    good = prior.valid[chosen] & (prior.weight[chosen] > 0)
    rows = chosen[good]
    if rows.numel() == 0:
        return output_weight.new_zeros(())
    history = output_weight.index_select(0, rows)[:, : sum(widths)]
    prediction = predicted_surd(history, widths, decoder)
    per_row = kl_rows(prior.teacher.index_select(0, rows).float(), prediction)
    weighted = prior.weight.index_select(0, rows).float() * per_row
    return weighted.sum() / chosen.numel()


def _sample_neg_indices(logits: torch.Tensor, labels: torch.Tensor, n_neg: int) -> torch.Tensor:
    """Uniform negatives ≠ label. Returns [B, n_neg] long."""
    batch, vocab = logits.shape
    k = max(1, min(int(n_neg), max(1, vocab - 1)))
    # rejection via +1 shift when colliding with label
    neg = torch.randint(0, max(vocab - 1, 1), (batch, k), device=logits.device)
    neg = neg + (neg >= labels.view(-1, 1)).long()
    return neg.clamp(0, vocab - 1)


def _hard_neg_indices(logits: torch.Tensor, labels: torch.Tensor, n_neg: int) -> torch.Tensor:
    """Top-scoring non-label indices per row. Returns [B, n_neg]."""
    batch, vocab = logits.shape
    k = max(1, min(int(n_neg), max(1, vocab - 1)))
    masked = logits.clone()
    masked.scatter_(1, labels.view(-1, 1), float("-inf"))
    return masked.topk(k, dim=1).indices


def recommendation_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    mode: str = "ce",
    label_smoothing: float = 0.0,
    logit_temp: float = 1.0,
    n_neg: int = 64,
    margin: float = 0.5,
    mix_alpha: float = 0.3,
    focal_gamma: float = 2.0,
) -> torch.Tensor:
    """Selectable ranking / classification losses over full-vocab logits [B,V].

    Default ``ce`` preserves the historical full-softmax path.
    Distinct from ``logit_fuse_mode=rankfuse`` (inference/train fusion of a⊕s).
    """
    mode = str(mode or "ce").lower()
    temp = max(float(logit_temp), 1e-6)
    scaled = logits / temp
    ls = float(label_smoothing) if float(label_smoothing) > 0 else 0.0
    if mode in {"", "ce", "softmax", "full_ce", "xent"}:
        return F.cross_entropy(scaled, labels, label_smoothing=ls)
    if labels.numel() == 0:
        return logits.new_zeros(())
    pos = scaled.gather(1, labels.view(-1, 1)).squeeze(1)
    if mode in {"bpr", "bpr_sampled"}:
        neg = scaled.gather(1, _sample_neg_indices(scaled, labels, n_neg))
        return F.softplus(-(pos.unsqueeze(1) - neg)).mean()
    if mode in {"bpr_hard", "hard_bpr"}:
        neg = scaled.gather(1, _hard_neg_indices(scaled, labels, n_neg))
        return F.softplus(-(pos.unsqueeze(1) - neg)).mean()
    if mode in {"sampled_softmax", "ss", "infonce_rec", "nce", "listnet"}:
        # ListNet with one positive + sampled negatives ≡ sampled softmax CE.
        neg_idx = _sample_neg_indices(scaled, labels, n_neg)
        neg = scaled.gather(1, neg_idx)
        scores = torch.cat([pos.unsqueeze(1), neg], dim=1)
        target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
        return F.cross_entropy(scores, target)
    if mode in {"margin", "hinge", "pairwise_margin"}:
        neg = scaled.gather(1, _sample_neg_indices(scaled, labels, n_neg))
        return F.relu(float(margin) - (pos.unsqueeze(1) - neg)).mean()
    if mode in {"ce_bpr", "listwise_mix", "hybrid"}:
        ce = F.cross_entropy(scaled, labels, label_smoothing=ls)
        neg = scaled.gather(1, _sample_neg_indices(scaled, labels, n_neg))
        bpr = F.softplus(-(pos.unsqueeze(1) - neg)).mean()
        a = min(max(float(mix_alpha), 0.0), 1.0)
        return (1.0 - a) * ce + a * bpr
    if mode in {"ce_hinge", "ce_margin", "ss_hinge"}:
        ce = F.cross_entropy(scaled, labels, label_smoothing=ls)
        neg = scaled.gather(1, _sample_neg_indices(scaled, labels, n_neg))
        hinge = F.relu(float(margin) - (pos.unsqueeze(1) - neg)).mean()
        a = min(max(float(mix_alpha), 0.0), 1.0)
        return (1.0 - a) * ce + a * hinge
    if mode in {"focal", "focal_ce"}:
        log_p = -F.cross_entropy(scaled, labels, reduction="none")
        p = log_p.exp()
        return ((1.0 - p) ** float(focal_gamma) * (-log_p)).mean()
    if mode in {"cosface", "am_softmax", "amsoftmax"}:
        # Additive margin on the target logit (CosFace/AM-Softmax style on scores).
        m = float(margin)
        adjusted = scaled.clone()
        adjusted.scatter_(1, labels.view(-1, 1), pos.unsqueeze(1) - m)
        return F.cross_entropy(adjusted, labels, label_smoothing=ls)
    if mode in {"approx_ndcg", "approxndcg", "softmax_ndcg"}:
        # Differentiable approx NDCG with a single relevant item (gain=1).
        # soft_rank_i ≈ 1 + Σ_{j≠i} σ(s_j − s_i)
        # diff[b,i,j] = s_i − s_j ⇒ σ(s_j − s_i) = σ(−diff)
        diff = scaled.unsqueeze(2) - scaled.unsqueeze(1)
        pairwise = torch.sigmoid(-diff)
        # Remove self-comparisons (σ(0)=0.5 each).
        soft_rank = pairwise.sum(dim=-1) - 0.5
        soft_rank = soft_rank.clamp_min(1.0)
        gain = torch.zeros_like(scaled).scatter_(1, labels.view(-1, 1), 1.0)
        dcg = (gain / torch.log2(1.0 + soft_rank)).sum(dim=-1)
        # Ideal DCG for one relevant at rank 1: 1 / log2(2) = 1.
        return (1.0 - dcg).mean()
    if mode in {"listnet_hard", "hard_listnet"}:
        # ListNet / sampled softmax over the current hardest negatives.
        neg = scaled.gather(1, _hard_neg_indices(scaled, labels, n_neg))
        scores = torch.cat([pos.unsqueeze(1), neg], dim=1)
        target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
        return F.cross_entropy(scores, target)
    if mode in {"ce_listnet", "ce_listwise"}:
        ce = F.cross_entropy(scaled, labels, label_smoothing=ls)
        neg_idx = _sample_neg_indices(scaled, labels, n_neg)
        neg = scaled.gather(1, neg_idx)
        scores = torch.cat([pos.unsqueeze(1), neg], dim=1)
        target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
        listwise = F.cross_entropy(scores, target)
        a = min(max(float(mix_alpha), 0.0), 1.0)
        return (1.0 - a) * ce + a * listwise
    if mode in {"ss_topk_hinge", "listnet_hinge"}:
        # Sampled softmax plus a hinge that pushes the label above hard competitors
        # (the candidates that decide Acc@5 / NDCG@5).
        neg_idx = _sample_neg_indices(scaled, labels, n_neg)
        neg = scaled.gather(1, neg_idx)
        scores = torch.cat([pos.unsqueeze(1), neg], dim=1)
        target = torch.zeros(scores.shape[0], dtype=torch.long, device=scores.device)
        listwise = F.cross_entropy(scores, target)
        hard = scaled.gather(1, _hard_neg_indices(scaled, labels, n_neg))
        hinge = F.relu(float(margin) - (pos.unsqueeze(1) - hard)).mean()
        a = min(max(float(mix_alpha), 0.0), 1.0)
        return (1.0 - a) * listwise + a * hinge
    if mode in {"approx_ndcg5", "approxndcg5"}:
        # ApproxNDCG with gain concentrated on ranks that affect NDCG@5.
        # Positions whose soft rank is past 5 keep a small tail so the loss
        # still pulls a miss toward the top-5 boundary.
        diff = scaled.unsqueeze(2) - scaled.unsqueeze(1)
        pairwise = torch.sigmoid(-diff)
        soft_rank = (pairwise.sum(dim=-1) - 0.5).clamp_min(1.0)
        pos_rank = soft_rank.gather(1, labels.view(-1, 1)).squeeze(1)
        disc = torch.log2(1.0 + pos_rank)
        in_top = torch.sigmoid((5.5 - pos_rank) / 0.75)
        dcg = in_top / disc
        # Tail: encourage ranks above 5 to move toward the cutoff.
        tail = (1.0 - in_top) * F.relu(pos_rank - 5.0) / disc
        return (1.0 - dcg + 0.15 * tail).mean()
    if mode in {"lambdarank5", "lambda_rank5"}:
        # LambdaRank weights |ΔNDCG@5| for swapping the label with each competitor.
        # Competitors currently inside the top-5 get the largest gradient.
        diff = scaled.unsqueeze(2) - scaled.unsqueeze(1)
        pairwise = torch.sigmoid(-diff)
        soft_rank = (pairwise.sum(dim=-1) - 0.5).clamp_min(1.0)
        pos_rank = soft_rank.gather(1, labels.view(-1, 1))
        disc_pos = torch.log2(1.0 + pos_rank)
        disc_neg = torch.log2(1.0 + soft_rank)
        delta = (1.0 / disc_pos - 1.0 / disc_neg).abs()
        near = torch.sigmoid((5.5 - soft_rank) / 0.75)
        near = near * torch.sigmoid((8.0 - pos_rank) / 1.0)
        pair = F.softplus(-(pos.unsqueeze(1) - scaled))
        self_mask = torch.zeros_like(pair).scatter_(1, labels.view(-1, 1), 1.0)
        weight = delta * (0.2 + 0.8 * near) * (1.0 - self_mask)
        return (weight * pair).sum() / weight.sum().clamp_min(1e-6)
    raise ValueError(
        "rec_loss_mode must be ce|bpr|bpr_hard|sampled_softmax|listnet|margin|"
        "ce_bpr|ce_hinge|focal|cosface|approx_ndcg|ce_listnet|ss_topk_hinge|"
        "approx_ndcg5|lambdarank5|listnet_hard, "
        f"got {mode!r}"
    )


def training_step(
    model,
    decoder,
    batch,
    prior,
    lambda_surd,
    label_smoothing=0.0,
    logit_temp=1.0,
    contrastive_weight=0.0,
    contrastive_temp=0.1,
    contrast_batch=None,
    hard_neg_weight=0.0,
    hard_neg_k=16,
    use_soft_hard_neg=False,
    soft_hard_neg_temp=1.0,
    poi_to_cat=None,
    poi_to_loc=None,
    rec_loss_mode="ce",
    rec_n_neg=64,
    rec_margin=0.5,
    rec_mix_alpha=0.3,
    rec_focal_gamma=2.0,
):
    logits = model(batch)
    recommendation = recommendation_loss(
        logits,
        batch.y,
        mode=rec_loss_mode,
        label_smoothing=label_smoothing,
        logit_temp=logit_temp,
        n_neg=rec_n_neg,
        margin=rec_margin,
        mix_alpha=rec_mix_alpha,
        focal_gamma=rec_focal_gamma,
    )
    eligible = batch.y[batch.as_of >= prior.cutoff]
    auxiliary = prior_loss(model.W, eligible, prior, model.widths, decoder)
    # Keep the redundancy head in the graph on steps where no POI has a prior.
    auxiliary = auxiliary + decoder.linear.weight.sum() * 0.0
    contrast = logits.new_zeros(())
    weight = float(contrastive_weight)
    query = None
    if weight > 0.0 and contrast_batch is not None:
        from src.model.structural import info_nce

        query = model.encode_query(batch)
        positive = model.encode_query(contrast_batch)
        contrast = info_nce(query, positive, temperature=float(contrastive_temp))
    from src.model.structural import hard_negative_loss, multitask_aux_loss

    hard = hard_negative_loss(
        logits,
        batch.y,
        k=int(hard_neg_k),
        weight=float(hard_neg_weight),
        soft=bool(use_soft_hard_neg),
        soft_temp=float(soft_hard_neg_temp),
    )
    needs_query = (
        getattr(model, "aux_cat_head", None) is not None
        or getattr(model, "aux_loc_head", None) is not None
        or getattr(model, "aux_time_head", None) is not None
    )
    if needs_query and query is None:
        query = model.encode_query(batch)
    multi = (
        multitask_aux_loss(model, query, batch, poi_to_cat=poi_to_cat, poi_to_loc=poi_to_loc)
        if needs_query and query is not None
        else logits.new_zeros(())
    )
    moe_aux = logits.new_zeros(())
    if hasattr(model, "surd_moe_aux_loss"):
        moe_aux = model.surd_moe_aux_loss()
    total = (
        recommendation
        + float(lambda_surd) * auxiliary
        + weight * contrast
        + hard
        + multi
        + moe_aux
    )
    return total, recommendation, auxiliary
