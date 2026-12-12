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
):
    logits = model(batch)
    temp = max(float(logit_temp), 1e-6)
    recommendation = F.cross_entropy(
        logits / temp,
        batch.y,
        label_smoothing=float(label_smoothing) if float(label_smoothing) > 0 else 0.0,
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
    total = recommendation + float(lambda_surd) * auxiliary + weight * contrast + hard + multi
    return total, recommendation, auxiliary
