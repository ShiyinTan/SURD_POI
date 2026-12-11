"""Query q [B, D], full-vocabulary logits, and one-POI contributions.

q = [16 gated trajectory blocks ; masked user block].
logit_y = q · W[y] + b[y], plus optional candidate-signal terms when a flag is on.
explain_one is the 17 dots and the bias. It does not include those extra terms.
"""

import torch
import torch.nn as nn

from src.model.blocks import (
    SOURCES,
    InteractionBlocks,
    SourceEncoder,
    block_signature,
    history_widths,
    l2_normalize,
)
from src.data.signals import signals_enabled, user_graph_embed_enabled
from src.model.embed_fusion import build_embed_fusion
from src.model.logit_expr import LogitExpression
from src.model.signals import CandidateSignals
from src.model.user_graph_embed import UserGraphEmbed
from src.model.users import LookupUserProvider, NullUserProvider, SnapshotUserProvider


class Recommender(nn.Module):
    def __init__(self, n_poi_in, n_category_in, n_poi_out, cfg, user_provider):
        super().__init__()
        widths = history_widths(cfg.get("history_widths"))
        user_dim = int(cfg["user_dim"])
        output_dim = int(cfg["output_dim"])
        if sum(widths) + user_dim != output_dim:
            raise ValueError(
                f"sum(history_widths)+user_dim = {sum(widths) + user_dim}, output_dim = {output_dim}"
            )
        self.widths = widths
        self.user_dim = user_dim
        self.history_dim = sum(widths)
        self.signature = block_signature(widths, user_dim)
        self.encoder = SourceEncoder(
            n_poi_in,
            n_category_in,
            int(cfg["encoder_dim"]),
            int(cfg["encoder_layers"]),
            int(cfg["attention_heads"]),
            int(cfg["ffn_dim"]),
            int(cfg["max_history"]),
            dropout=float(cfg.get("dropout", 0.0) or 0.0),
        )
        self.blocks = InteractionBlocks(int(cfg["encoder_dim"]), int(cfg["interaction_dim"]), widths)
        self.user_provider = user_provider
        self.user_gate = nn.Linear(int(cfg["encoder_dim"]) * len(SOURCES) + user_dim, 1)
        nn.init.zeros_(self.user_gate.weight)
        nn.init.zeros_(self.user_gate.bias)
        self.fusion_mode = str(cfg.get("fusion_mode", "none") or "none").lower()
        hist_dim = int(cfg["encoder_dim"]) * len(SOURCES)
        if self.fusion_mode == "film":
            self.user_film_gamma = nn.Linear(user_dim, hist_dim)
            self.user_film_beta = nn.Linear(user_dim, hist_dim)
            nn.init.zeros_(self.user_film_gamma.weight)
            nn.init.zeros_(self.user_film_gamma.bias)
            nn.init.zeros_(self.user_film_beta.weight)
            nn.init.zeros_(self.user_film_beta.bias)
        self.W = nn.Parameter(torch.empty(n_poi_out, output_dim))
        self.b = nn.Parameter(torch.zeros(n_poi_out))
        nn.init.normal_(self.W, std=0.02)
        # None keeps the logit equal to q · W + b. Scales exist only for flags that are on.
        self.candidate_signals = CandidateSignals(cfg) if signals_enabled(cfg) else None
        self.logit_expr = LogitExpression(
            cfg, n_poi_out, output_dim, int(cfg["encoder_dim"])
        )
        self.embed_fusion = build_embed_fusion(
            cfg,
            n_poi_in,
            n_category_in,
            int(cfg["encoder_dim"]),
            int(cfg["interaction_dim"]),
        )
        if user_graph_embed_enabled(cfg):
            if not isinstance(user_provider, LookupUserProvider):
                raise ValueError("use_user_graph_embed requires user_mode lookup")
            self.user_graph_embed = UserGraphEmbed(cfg)
        else:
            self.user_graph_embed = None
        self._signal_index = None
        # Multitask aux heads (default off via zero weights / missing heads).
        self.aux_cat_weight = float(cfg.get("aux_cat_weight", 0.0) or 0.0)
        self.aux_loc_weight = float(cfg.get("aux_loc_weight", 0.0) or 0.0)
        self.aux_time_weight = float(cfg.get("aux_time_weight", 0.0) or 0.0)
        self.aux_loc_bins = max(2, int(cfg.get("aux_loc_bins", 256) or 256))
        if self.aux_cat_weight > 0.0:
            self.aux_cat_head = nn.Linear(output_dim, int(n_category_in))
        else:
            self.aux_cat_head = None
        if self.aux_loc_weight > 0.0:
            self.aux_loc_head = nn.Linear(output_dim, self.aux_loc_bins)
        else:
            self.aux_loc_head = None
        if self.aux_time_weight > 0.0:
            self.aux_time_head = nn.Linear(output_dim, 24)
        else:
            self.aux_time_head = None

    def encode_query(self, batch):
        token_deltas = None
        synergy = None
        if self.embed_fusion is not None:
            if self._signal_index is None:
                raise RuntimeError("embed fusion is on; attach a signal index before scoring")
            token_deltas = self.embed_fusion.token_deltas(batch, self.encoder, self._signal_index)
            synergy = self.embed_fusion.synergy_deltas(batch, self.encoder, self._signal_index)
        hidden = self.encoder(batch, token_deltas=token_deltas)
        trajectory, history = self.blocks(hidden, synergy_add=synergy)
        embedding, available = self.user_provider(batch)
        if self.user_graph_embed is not None:
            if self._signal_index is None:
                raise RuntimeError("user graph embed is on; attach a signal index before scoring")
            embedding = self.user_graph_embed(
                batch, embedding, self.user_provider.table, self._signal_index
            )
        fusion_mode = str(getattr(self, "fusion_mode", "none") or "none").lower()
        if fusion_mode in {"film"}:
            # FiLM: scale/shift history from user embedding.
            gamma = torch.tanh(self.user_film_gamma(embedding))
            beta = self.user_film_beta(embedding)
            history = history * (1.0 + gamma) + beta
        gate = 2.0 * torch.sigmoid(self.user_gate(torch.cat([history, embedding], dim=-1)))
        if fusion_mode in {"residual"}:
            gate = 0.5 + 0.5 * gate  # softer residual blend
        user = available * gate * l2_normalize(embedding)
        return torch.cat([trajectory, user], dim=-1)

    def attach_signals(self, index):
        needs_index = (
            self.candidate_signals is not None
            or self.embed_fusion is not None
            or self.user_graph_embed is not None
            or self.aux_cat_weight > 0.0
            or self.aux_loc_weight > 0.0
        )
        if not needs_index:
            raise RuntimeError(
                "this config has no candidate signals, embed fusion, user graph embed, or aux map heads"
            )
        self._signal_index = index

    def extra_logits(self, batch, query=None):
        if self.candidate_signals is None:
            return None
        if self._signal_index is None:
            raise RuntimeError("candidate signals are on; attach a signal index before scoring")
        return self.candidate_signals(batch, self._signal_index, query=query)

    def _strong_logit_expr(self) -> bool:
        expr = self.logit_expr
        mode = expr.mode
        if mode not in {"", "dot", "none", "off"}:
            return True
        if expr.n_heads > 1 or expr.moe_experts > 0:
            return True
        if expr.use_logit_pathways or expr.use_residual_scale:
            return True
        return False

    def _history_token_states(self, batch):
        """Return (states[B,T,4*enc], valid[B,T]) for cross-attn scoring."""
        token_deltas = None
        if self.embed_fusion is not None:
            if self._signal_index is None:
                raise RuntimeError("embed fusion is on; attach a signal index before scoring")
            token_deltas = self.embed_fusion.token_deltas(batch, self.encoder, self._signal_index)
        hidden, full = self.encoder(batch, return_states=True, token_deltas=token_deltas)
        del hidden
        # Concat P/C/T/L token states along feature dim → [B, T, 4*enc]
        states = torch.cat([full[name] for name in SOURCES], dim=-1)
        return states, batch.valid

    def forward(self, batch):
        query = self.encode_query(batch)
        if not self._strong_logit_expr():
            logits = query @ self.W.T + self.b
            extra = self.extra_logits(batch, query=query)
            if extra is not None:
                logits = logits + extra
            return logits
        flags: list[str] = []
        stack = None
        if self.candidate_signals is not None:
            if self._signal_index is None:
                raise RuntimeError("candidate signals are on; attach a signal index before scoring")
            flags, stack = self.candidate_signals.feature_stack(
                batch, self._signal_index, query=query
            )
        hist_states = hist_valid = None
        if self.logit_expr.mode == "cross_attn":
            hist_states, hist_valid = self._history_token_states(batch)
        return self.logit_expr(
            query,
            self.W,
            self.b,
            flags=flags,
            signal_stack=stack,
            history_states=hist_states,
            history_valid=hist_valid,
        )

    def explain_one(self, query, poi_index):
        if query.ndim != 1:
            raise ValueError("explain_one expects one query vector")
        parts_q = torch.split(query, self.widths + (self.user_dim,), dim=-1)
        parts_w = torch.split(self.W[poi_index], self.widths + (self.user_dim,), dim=-1)
        names = [spec["name"] for spec in self.signature["blocks"]]
        scores = torch.stack([torch.dot(q, w) for q, w in zip(parts_q, parts_w)])
        return scores, self.b[poi_index], names


def build_recommender(cfg, vocab, snapshot_store=None):
    mode = cfg["user_mode"]
    if mode == "lookup":
        provider = LookupUserProvider(vocab.n_users, int(cfg["user_dim"]))
    elif mode == "none":
        provider = NullUserProvider(int(cfg["user_dim"]))
    elif mode == "gnn":
        if snapshot_store is None:
            raise ValueError("user_mode gnn needs a snapshot store")
        provider = SnapshotUserProvider(snapshot_store, int(cfg["user_dim"]))
    else:
        raise ValueError(mode)
    return Recommender(
        vocab.n_poi_in,
        vocab.n_category_in,
        vocab.n_poi,
        cfg,
        provider,
    )
