"""SURD-XAttn residual reranking of time-causal all_target retrieval."""

from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from src.config import load_config
from src.data.global_replay import ROOT
from src.data.attention_cache import FEATURES
from src.data.signals import SIGNAL_FLAGS, EMBED_FUSION_FLAGS
from src.model.recommender import build_recommender
from src.model.fast_xattn import gate_vectors
from src.model.objectives import _source_pair_indices


def make_config(city, fast=True):
    cfg = load_config(ROOT / "configs" / city / (city + "-xattn-ppt.yaml"))
    # The stream supplies as-of features. Never add a second static signal index.
    cfg.update({k: False for k in (*SIGNAL_FLAGS, *EMBED_FUSION_FLAGS)})
    cfg.update(
        fast_xattn=fast,
        logit_fuse_mode="sum",
        logit_expr_mode="dot",
        encoder_valid_positions=True,
        surd_history_index="output_id",
        surd_moe_mode="both",
        surd_moe_pool="mean",
        surd_block_gate_mode="none",
        select_by="val",
        eval_test_every_epoch=False,
    )
    return cfg


def teacher_lookup(atoms, sid, ids):
    # atoms[0] is a zero sentinel. No clamping of an unknown ID to a real teacher.
    ok = (ids >= 0) & (ids < atoms.shape[1]) & (sid[:, None] >= 0)
    data = atoms[sid[:, None] + 1, ids.masked_fill(~ok, 0)] * ok[..., None]
    reliability = data.sum(-1, keepdim=True)
    return data / reliability.clamp_min(1e-12), reliability


class SURDBase(nn.Module):
    """Shared XAttn backbone and SURD objective."""

    def __init__(self, cfg, sizes):
        super().__init__()
        self.net = build_recommender(cfg, SimpleNamespace(**sizes))
        if not self.net._seq_synergy or self.net.surd_moe is None or len(set(self.net.widths)) != 1:
            raise ValueError("Requires uniform XAttn-PPT blocks and SURD MoE")
        # Vectorize the same six pair products and 11 subset means as _red_loss_rows.
        pairs = torch.triu_indices(4, 4, offset=1)
        weights = torch.zeros(6, 11)
        for i, (edges, denom) in enumerate(_source_pair_indices()):
            for edge in edges:
                weights[pairs.T.tolist().index(list(edge)), i] = 1 / denom
        self.register_buffer("pairs", pairs)
        self.register_buffer("red_weights", weights)

    def regularizer(self, labels, sid, atoms, raw_labels=None):
        # Same U/S KL and Red penalty, averaged per example because sid can differ by row.
        ids = labels if raw_labels is None else raw_labels
        teacher, weight = teacher_lookup(atoms, sid, ids[:, None])
        t = teacher.squeeze(1)
        w = self.net.W[labels, : self.net.history_dim].reshape(len(labels), 16, -1)
        norms = w[:, 1:].norm(dim=2) + 1e-8
        pi = norms / norms.sum(-1, keepdim=True)
        us = torch.cat([t[:, :4], t[:, 15:]], 1)
        target = us / us.sum(-1, keepdim=True).clamp_min(1e-8)
        kl = (us * (target.clamp_min(1e-8).log() - pi.clamp_min(1e-8).log())).sum(1)
        pairs = pi[:, self.pairs[0]] * pi[:, self.pairs[1]]
        red = ((pairs @ self.red_weights) * t[:, 4:15]).sum(1)
        return ((kl + red) * weight.flatten()).mean()


class RouteAttention(SURDBase):
    """Residual head for the optional LightGBM shortlist."""

    def __init__(self, cfg, sizes):
        super().__init__(cfg, sizes)
        self.context = nn.Linear(len(FEATURES), self.net.history_dim, bias=False)
        nn.init.normal_(self.context.weight, std=0.005)

    def forward(self, batch, ids, context, sid, atoms, *, drop_cross=False):
        net = self.net
        query = net.encode_query(batch)
        h, hw = teacher_lookup(atoms, sid, batch.poi - 2)
        seen = batch.valid & (hw.squeeze(-1) > 0)
        mean = (h * seen[..., None]).sum(1) / seen.sum(1, keepdim=True).clamp_min(1)
        s, _ = net.surd_moe.route(mean)
        s = torch.where(seen.any(1, keepdim=True), s, 1.0)
        if drop_cross:
            # Inference-only intervention: remove exactly the 11 multi-source blocks.
            if self.training:
                raise ValueError("drop_cross is an evaluation diagnostic")
            s = torch.cat((s[:, :5], torch.zeros_like(s[:, 5:])), 1)
        query = gate_vectors(query, s, net.widths, net.user_dim)
        c, cw = teacher_lookup(atoms, sid, ids)
        router = net.surd_moe_cand if net.surd_moe_cand is not None else net.surd_moe
        omega, _ = router.route(c)
        omega = torch.where(cw > 0, omega, 1.0)
        # One gathered row per candidate. Never construct the full B x V logits.
        ix = ids.clamp_min(0)
        w = F.embedding(ix, net.W)
        hist, user = w.split([net.history_dim, net.user_dim], dim=-1)
        hist = hist + self.context(context)
        w = gate_vectors(torch.cat([hist, user], -1), omega, net.widths, net.user_dim)
        value = torch.bmm(w, query.unsqueeze(2)).squeeze(2) + net.b[ix]
        return value.masked_fill(ids < 0, 0.0)


def combine(tree, residual, ids, scale):
    return (tree + scale * residual).masked_fill(ids < 0, -torch.inf)
