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

from src.model.blocks import EPS, MULTIS, PAIRS, QUADS, SOURCES, TRIPLES, l2_normalize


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


def _pi_fifteen(weight_rows, widths):
    """L2-norm shares over 15 non-shared/non-user blocks: 4 singles + 11 multi.

    widths[0] is the shared base block (excluded). User column is outside weight_rows.
    """
    parts = torch.split(weight_rows.float(), tuple(int(w) for w in widths), dim=-1)
    # parts[0]=base, parts[1:5]=PCTL, parts[5:]=MULTIS
    keep = parts[1:]
    norms = torch.stack([part.norm(dim=-1) for part in keep], dim=-1) + EPS
    return norms / norms.sum(dim=-1, keepdim=True)


def _us_loss_rows(teacher_rows, pi):
    """m * KL(t/m ‖ π) with t=[U,S] (15-d). Zero when m≤EPS."""
    u = teacher_rows[..., :4]
    s = teacher_rows[..., 4 + len(MULTIS) :]
    t = torch.cat([u, s], dim=-1)
    m = t.sum(dim=-1)
    active = m > EPS
    if not bool(active.any()):
        return teacher_rows.new_zeros(teacher_rows.shape[0])
    t_hat = t / m.clamp_min(EPS).unsqueeze(-1)
    safe = pi.clamp_min(EPS)
    log_t = torch.where(t_hat > 0, t_hat.clamp_min(EPS).log(), torch.zeros_like(t_hat))
    kl = (t_hat * (log_t - safe.log())).sum(dim=-1)
    out = m * kl
    return torch.where(active, out, torch.zeros_like(out))


def _source_pair_indices():
    """Map each MULTIS name → unordered pairs of indices into the 15 π slots (0..3 singles)."""
    source_index = {name: i for i, name in enumerate(SOURCES)}
    # π layout: 0..3 = P,C,T,L ; 4.. = MULTIS aligned but Red uses only single π_i
    out = []
    for name in MULTIS:
        idxs = [source_index[ch] for ch in name]
        pairs = []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                pairs.append((idxs[a], idxs[b]))
        order = 2 if name in PAIRS else 3 if name in TRIPLES else 4
        denom = {2: 1, 3: 3, 4: 6}[order]
        out.append((pairs, denom))
    return out


_RED_PAIR_SPEC = None


def _red_loss_rows(teacher_rows, pi):
    """Σ_A R_A * mean_{i<j in A}(π_i π_j) with pair/triple/quad ÷ 1/3/6."""
    global _RED_PAIR_SPEC
    if _RED_PAIR_SPEC is None:
        _RED_PAIR_SPEC = _source_pair_indices()
    r = teacher_rows[..., 4 : 4 + len(MULTIS)]
    acc = teacher_rows.new_zeros(teacher_rows.shape[0])
    for a, (pairs, denom) in enumerate(_RED_PAIR_SPEC):
        if not pairs:
            continue
        pair_vals = []
        for i, j in pairs:
            pair_vals.append(pi[:, i] * pi[:, j])
        mean_pair = torch.stack(pair_vals, dim=-1).mean(dim=-1)
        # Spec: divide by 1/3/6 — mean already averages; also scale by 1/denom for order.
        # "二、三、四元组分别除以 1、3、6" after averaging unordered pairs.
        # If we already take mean over C(order,2) pairs, dividing again by denom would
        # double-count. Use mean * (C(order,2)/denom) wait — C(2,2)=1/1, C(3,2)=3/3, C(4,2)=6/6 → 1.
        # So mean alone matches the ÷1/3/6 when denom=C(order,2). Keep mean.
        acc = acc + r[:, a] * mean_pair
    return acc


def us_red_loss(output_weight, labels, prior, widths, us_weight=1.0, red_weight=1.0):
    """Reliability-weighted US + Red over distinct eligible labels. Returns (total, us_raw, red_raw)."""
    zero = output_weight.new_zeros(())
    if prior is None or labels.numel() == 0:
        return zero, zero, zero
    chosen = torch.unique(labels)
    good = prior.valid[chosen] & (prior.weight[chosen] > 0)
    rows = chosen[good]
    if rows.numel() == 0:
        return zero, zero, zero
    hist = output_weight.index_select(0, rows)[:, : sum(widths)]
    pi = _pi_fifteen(hist, widths)
    teacher = prior.teacher.index_select(0, rows).float()
    us_raw = _us_loss_rows(teacher, pi)
    red_raw = _red_loss_rows(teacher, pi)
    w = prior.weight.index_select(0, rows).float()
    us_sum = (w * us_raw).sum() / chosen.numel()
    red_sum = (w * red_raw).sum() / chosen.numel()
    total = float(us_weight) * us_sum + float(red_weight) * red_sum
    return total, us_sum, red_sum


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
    surd_loss_mode="kl",
    surd_us_weight=1.0,
    surd_red_weight=1.0,
    use_cutoff_filter=True,
    stay_pair_loss_weight=0.0,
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
    loss_mode = str(surd_loss_mode or "kl").lower()
    us_raw = logits.new_zeros(())
    red_raw = logits.new_zeros(())
    if prior is None:
        auxiliary = logits.new_zeros(())
        # Keep decoder in the graph when present (legacy KL path).
        if decoder is not None and loss_mode not in {"us_red", "us+red", "usred"}:
            auxiliary = auxiliary + decoder.linear.weight.sum() * 0.0
    elif loss_mode in {"us_red", "us+red", "usred"}:
        if use_cutoff_filter:
            eligible = batch.y[batch.as_of >= prior.cutoff]
        else:
            eligible = batch.y
        auxiliary, us_raw, red_raw = us_red_loss(
            model.W,
            eligible,
            prior,
            model.widths,
            us_weight=float(surd_us_weight),
            red_weight=float(surd_red_weight),
        )
        # Freeze legacy redundancy decoder out of the graph on ppt path.
        if decoder is not None:
            for param in decoder.parameters():
                param.requires_grad_(False)
    else:
        if use_cutoff_filter:
            eligible = batch.y[batch.as_of >= prior.cutoff]
        else:
            eligible = batch.y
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
    from src.model.score_residual import stay_pair_loss

    stay_pair = stay_pair_loss(logits, batch, weight=float(stay_pair_loss_weight))
    total = (
        recommendation
        + float(lambda_surd) * auxiliary
        + weight * contrast
        + hard
        + multi
        + moe_aux
        + stay_pair
    )
    # Stash raw US/Red for logging (weighted forms are us_weight*us_raw inside auxiliary).
    model._last_surd_us_raw = us_raw.detach() if torch.is_tensor(us_raw) else us_raw
    model._last_surd_red_raw = red_raw.detach() if torch.is_tensor(red_raw) else red_raw
    model._last_surd_us_weighted = (float(surd_us_weight) * us_raw).detach() if torch.is_tensor(us_raw) else us_raw
    model._last_surd_red_weighted = (float(surd_red_weight) * red_raw).detach() if torch.is_tensor(red_raw) else red_raw
    return total, recommendation, auxiliary
