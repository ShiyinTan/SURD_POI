"""Stronger logit expressions beyond qWᵀ+b+Σαf (all default-off via logit_expr_mode=dot)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _glu_mlp(in_dim: int, hidden: int, out_dim: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden * 2),
        nn.GLU(dim=-1),
        nn.Linear(hidden, out_dim),
    )


def _plain_mlp(in_dim: int, hidden: int, out_dim: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class LogitExpression(nn.Module):
    """Optional nonlinear / multi-head / pathway / cross-attn scoring heads."""

    PATH_PERSONAL = (
        "use_user_popularity",
        "use_user_category",
        "use_repeat",
        "use_user_recency",
        "use_user_transition",
        "use_user_category_transition",
        "use_user_shrink",
        "use_user_multihop",
        "use_user_cf_multihop",
        "use_collab",
        "use_how",
        "use_session",
        "use_pair",
        "use_tfidf",
    )
    PATH_SPATIAL = ("use_distance", "use_knn", "use_loc_multihop_norm")
    PATH_TRANSITION = (
        "use_cat_cat_transition",
        "use_category_transition",
        "use_transition",
        "use_transition_decay",
        "use_multihop",
        "use_multihop_norm",
        "use_cat_multihop_norm",
        "use_cat_walk",
        "use_ppr",
    )
    PATH_CONTENT_PRIOR = ("use_popularity", "use_time_popularity", "use_hour_popularity")

    def __init__(self, cfg, n_poi: int, output_dim: int, encoder_dim: int):
        super().__init__()
        self.mode = str(cfg.get("logit_expr_mode", "dot") or "dot").lower()
        self.n_poi = int(n_poi)
        self.output_dim = int(output_dim)
        self.encoder_dim = int(encoder_dim)
        hidden = int(cfg.get("logit_mlp_hidden", 64) or 64)
        use_glu = bool(cfg.get("logit_mlp_glu", False))
        build = _glu_mlp if use_glu else _plain_mlp
        self.n_heads = max(1, int(cfg.get("logit_n_heads", 1) or 1))
        self.use_logit_head_gate = bool(cfg.get("use_logit_head_gate", False))
        self.use_logit_pathways = bool(cfg.get("use_logit_pathways", False))
        self.pathway_fuse = str(cfg.get("logit_pathway_fuse", "sum") or "sum").lower()
        self.moe_experts = max(0, int(cfg.get("logit_moe_experts", 0) or 0))
        self.cross_attn_heads = max(1, int(cfg.get("logit_cross_attn_heads", 4) or 4))
        self.use_residual_scale = bool(cfg.get("use_logit_residual_scale", False))

        # Extra content heads beyond the primary W/b on Recommender.
        if self.n_heads > 1:
            self.extra_W = nn.Parameter(torch.empty(self.n_heads - 1, n_poi, output_dim))
            self.extra_b = nn.Parameter(torch.zeros(self.n_heads - 1, n_poi))
            nn.init.normal_(self.extra_W, std=0.02)
        else:
            self.extra_W = None
            self.extra_b = None
        if self.n_heads > 1 and self.use_logit_head_gate:
            self.head_gate = nn.Linear(output_dim, self.n_heads)
            nn.init.zeros_(self.head_gate.weight)
            nn.init.zeros_(self.head_gate.bias)
        else:
            self.head_gate = None

        # Max signal channels we may feed MLPs (active set decided at forward).
        self.max_signals = max(8, int(cfg.get("logit_max_signals", 32) or 32))
        if self.mode == "candidate_mlp":
            self.cand_mlp = build(1 + self.max_signals, hidden, 1)
        else:
            self.cand_mlp = None
        if self.mode == "ncf":
            # [q, w, q⊙w] (+ optional signals later truncated/padded)
            self.ncf_mlp = build(output_dim * 3 + self.max_signals, hidden, 1)
        else:
            self.ncf_mlp = None
        if self.use_logit_pathways and self.pathway_fuse == "mlp":
            self.pathway_mlp = build(4, hidden, 1)
        else:
            self.pathway_mlp = None
        if self.moe_experts > 0:
            self.moe_gate = nn.Linear(output_dim, self.moe_experts)
            nn.init.zeros_(self.moe_gate.weight)
            nn.init.zeros_(self.moe_gate.bias)
            self.moe_W = nn.Parameter(torch.empty(self.moe_experts, n_poi, output_dim))
            self.moe_b = nn.Parameter(torch.zeros(self.moe_experts, n_poi))
            nn.init.normal_(self.moe_W, std=0.02)
        else:
            self.moe_gate = None
            self.moe_W = None
            self.moe_b = None
        if self.mode == "cross_attn":
            if encoder_dim % self.cross_attn_heads != 0:
                # fall back to 1 head if dims disagree
                self.cross_attn_heads = 1
            self.hist_proj = nn.Linear(encoder_dim * 4, output_dim)
            self.cross_attn = nn.MultiheadAttention(
                output_dim, self.cross_attn_heads, batch_first=True
            )
            self.cross_mlp = build(output_dim * 3, hidden, 1)
        else:
            self.hist_proj = None
            self.cross_attn = None
            self.cross_mlp = None
        if self.use_residual_scale:
            self.residual_scale = nn.Parameter(torch.tensor(1.0))
        else:
            self.residual_scale = None

    def content_logits(self, query: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Primary + optional multi-head gated content scores."""
        primary = query @ W.T + b
        if self.extra_W is None:
            return primary
        heads = [primary]
        for h in range(self.extra_W.shape[0]):
            heads.append(query @ self.extra_W[h].T + self.extra_b[h])
        stacked = torch.stack(heads, dim=1)  # [B, H, N]
        if self.head_gate is not None:
            w = torch.softmax(self.head_gate(query), dim=-1).unsqueeze(-1)
            return (w * stacked).sum(dim=1)
        return stacked.mean(dim=1)

    def _pad_signals(self, signal_stack: torch.Tensor | None, n_poi: int, batch: int, device, dtype):
        if signal_stack is None:
            return torch.zeros(batch, n_poi, self.max_signals, device=device, dtype=dtype)
        # signal_stack: [B, K, N] -> [B, N, K] padded/truncated to max_signals
        feat = signal_stack.transpose(1, 2)
        k = feat.shape[-1]
        if k == self.max_signals:
            return feat
        if k > self.max_signals:
            return feat[..., : self.max_signals]
        pad = torch.zeros(batch, n_poi, self.max_signals - k, device=device, dtype=dtype)
        return torch.cat([feat, pad], dim=-1)

    def _pathway_scores(self, flags: list[str], scaled: list[torch.Tensor], content: torch.Tensor):
        device, dtype = content.device, content.dtype
        bsz, n_poi = content.shape
        buckets = {
            "content": content,
            "personal": torch.zeros_like(content),
            "spatial": torch.zeros_like(content),
            "transition": torch.zeros_like(content),
        }
        for flag, value in zip(flags, scaled):
            if flag in self.PATH_PERSONAL:
                buckets["personal"] = buckets["personal"] + value
            elif flag in self.PATH_SPATIAL:
                buckets["spatial"] = buckets["spatial"] + value
            elif flag in self.PATH_TRANSITION:
                buckets["transition"] = buckets["transition"] + value
            else:
                # popularity etc. stay with content pathway as prior
                buckets["content"] = buckets["content"] + value
        stacked = torch.stack(
            [buckets["content"], buckets["personal"], buckets["spatial"], buckets["transition"]],
            dim=-1,
        )  # [B, N, 4]
        if self.pathway_fuse == "mlp" and self.pathway_mlp is not None:
            return self.pathway_mlp(stacked).squeeze(-1)
        return stacked.sum(dim=-1)

    def forward(
        self,
        query: torch.Tensor,
        W: torch.Tensor,
        b: torch.Tensor,
        flags: list[str] | None = None,
        signal_stack: torch.Tensor | None = None,
        history_states: torch.Tensor | None = None,
        history_valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        query: [B, D]
        W: [N, D], b: [N]
        signal_stack: optional [B, K, N] already scaled signal features
        history_states: optional [B, T, D_hist] for cross-attn
        """
        content = self.content_logits(query, W, b)
        flags = flags or []
        scaled_list = []
        if signal_stack is not None:
            scaled_list = [signal_stack[:, i] for i in range(signal_stack.shape[1])]

        # MoE experts over full-vocab content logits (added residual).
        moe_term = 0.0
        if self.moe_experts > 0 and self.moe_gate is not None:
            gate = torch.softmax(self.moe_gate(query), dim=-1)  # [B, E]
            expert = torch.einsum("be,enc,bc->bn", gate, self.moe_W, query) + torch.einsum(
                "be,en->bn", gate, self.moe_b
            )
            moe_term = expert

        if self.mode in {"", "dot", "none", "off"}:
            extra = signal_stack.sum(dim=1) if signal_stack is not None else 0.0
            if self.use_logit_pathways and signal_stack is not None:
                out = self._pathway_scores(flags, scaled_list, content)
            else:
                out = content + extra
            out = out + moe_term
            if self.residual_scale is not None and signal_stack is not None:
                # Re-scale only the signal residual relative to content.
                out = content + self.residual_scale * (out - content)
            return out

        if self.mode == "candidate_mlp":
            assert self.cand_mlp is not None
            sig = self._pad_signals(signal_stack, content.shape[1], content.shape[0], content.device, content.dtype)
            # Chunk over POIs to keep peak activation memory bounded.
            outs = []
            chunk = 64
            for start in range(0, content.shape[1], chunk):
                end = min(start + chunk, content.shape[1])
                feats = torch.cat(
                    [content[:, start:end].unsqueeze(-1), sig[:, start:end]], dim=-1
                )
                outs.append(self.cand_mlp(feats).squeeze(-1))
            return torch.cat(outs, dim=-1) + moe_term

        if self.mode == "ncf":
            assert self.ncf_mlp is not None
            bsz, dim = query.shape
            n_poi = W.shape[0]
            sig = self._pad_signals(signal_stack, n_poi, bsz, query.device, query.dtype)
            outs = []
            chunk = 32
            for start in range(0, n_poi, chunk):
                end = min(start + chunk, n_poi)
                q = query.unsqueeze(1).expand(bsz, end - start, dim)
                w = W[start:end].unsqueeze(0).expand(bsz, end - start, dim)
                feats = torch.cat([q, w, q * w, sig[:, start:end]], dim=-1)
                outs.append(self.ncf_mlp(feats).squeeze(-1))
            return torch.cat(outs, dim=-1) + moe_term

        if self.mode == "pathway_mlp" or (self.mode == "dot" and self.use_logit_pathways):
            return self._pathway_scores(flags, scaled_list, content) + moe_term

        if self.mode == "cross_attn":
            assert self.cross_attn is not None and self.hist_proj is not None
            if history_states is None:
                # Fall back to NCF-like if history unavailable.
                bsz, dim = query.shape
                n_poi = W.shape[0]
                q = query.unsqueeze(1).expand(bsz, n_poi, dim)
                w = W.unsqueeze(0).expand(bsz, n_poi, dim)
                feats = torch.cat([q, w, q * w], dim=-1)
                out = self.cross_mlp(feats).squeeze(-1)
                return out + moe_term
            # history_states: [B, T, 4*enc] or [B, T, enc]; project to output_dim
            hist = self.hist_proj(history_states)
            if history_valid is not None:
                # True=keep; MHA key_padding_True means ignore
                key_padding = ~history_valid
            else:
                key_padding = None
            bsz, n_poi, dim = query.shape[0], W.shape[0], query.shape[1]
            # Attend in POI chunks: queries = candidate rows W, KV = history.
            outs = []
            chunk = 64
            q_exp = query.unsqueeze(1)
            for start in range(0, n_poi, chunk):
                end = min(start + chunk, n_poi)
                cand = W[start:end].unsqueeze(0).expand(bsz, end - start, dim)
                attn_out, _ = self.cross_attn(
                    query=cand,
                    key=hist,
                    value=hist,
                    key_padding_mask=key_padding,
                    need_weights=False,
                )
                q = q_exp.expand(bsz, end - start, dim)
                feats = torch.cat([attn_out, q, cand], dim=-1)
                outs.append(self.cross_mlp(feats).squeeze(-1))
            out = torch.cat(outs, dim=-1)
            if signal_stack is not None:
                out = out + signal_stack.sum(dim=1)
            return out + moe_term

        # Unknown mode → safe default
        extra = signal_stack.sum(dim=1) if signal_stack is not None else 0.0
        return content + extra + moe_term
