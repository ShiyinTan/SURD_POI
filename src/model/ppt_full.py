"""Full PPT neural and statistical logits over a compact STHGCN dictionary."""

import torch

from src.model.fast_xattn import gate_vectors
from src.model.route_attention import SURDBase


def route_name(value):
    # PyYAML 1.1 parses unquoted off as False. Never silently turn it back on.
    if value is False:
        return "off"
    if not isinstance(value, str) or value.lower() not in {"both", "sample", "candidate", "off"}:
        raise ValueError("surd_route must be both, sample, candidate, or off")
    return value.lower()


class FullPPT(SURDBase):
    def __init__(self, cfg, sizes):
        super().__init__(cfg, sizes)
        required = {
            "use_popularity",
            "use_user_popularity",
            "use_user_category",
            "use_repeat",
            "use_distance",
            "use_knn",
            "use_cat_cat_transition",
        }
        signals = self.net.candidate_signals
        if signals is None or {k for k, v in signals.use.items() if v} != required:
            raise ValueError("full PPT needs the seven xattn-ppt signals")
        if (
            self.net.surd_moe_mode != "both"
            or self.net.logit_fuse.mode != "norm_sum"
            or self.net.logit_fuse.norm_mode != "zscore"
        ):
            raise ValueError("full PPT requires bilateral routing and z-score fusion")
        self.surd_route = route_name(cfg.get("surd_route", "both"))

    def neural_logits(self, batch, data, sid, drop_cross=False):
        net = self.net
        q = net.encode_query(batch)
        sample = None
        weights = net.W
        route = self.surd_route
        if sid >= 0 and route != "off":
            # At inference neither the dictionary nor its router changes within a release.
            # During fitting recompute both for every optimizer step.
            cache = (
                getattr(batch, "inference_cache", {})
                if not self.training and torch.is_inference_mode_enabled()
                else {}
            )
            key = (self, sid)
            if key in cache:
                teacher, weights = cache[key]
            else:
                weighted = data.atoms[sid + 1]
                rho = weighted.sum(1, keepdim=True)
                teacher = torch.where(rho > 0, weighted / rho.clamp_min(1e-12), data.fallback[sid])
            if route in {"both", "sample"}:
                mean = net.surd_moe.pool_history(
                    teacher, batch.poi, batch.valid, index_mode="output_id"
                )
                sample, _ = net.surd_moe.route(mean)
            if key not in cache:
                if route in {"both", "candidate"}:
                    router = net.surd_moe_cand if net.surd_moe_cand is not None else net.surd_moe
                    candidate, _ = router.route(teacher.index_select(0, data.output_ids))
                    weights = gate_vectors(net.W, candidate, net.widths, net.user_dim)
                cache[key] = teacher, weights
        if drop_cross:
            if self.training:
                raise ValueError("drop_cross is an evaluation diagnostic")
            q = q.clone()
            q[:, sum(net.widths[:5]) : net.history_dim] = 0
        query = gate_vectors(q, sample, net.widths, net.user_dim)
        return torch.nn.functional.linear(query, weights, net.b), query

    def forward(self, batch, data, ix, sid, width, *, drop_cross=False, features=None):
        net = self.net
        a, _ = self.neural_logits(batch, data, sid, drop_cross)
        signals = net.candidate_signals
        g = 0
        if features is None:
            features = data.signals.features(ix, batch, width, signals)
        for name, values in features:
            g = g + getattr(signals, "scale_" + name) * values
        return net.logit_fuse(a, g)
