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
    l2_normalize,
    resolve_history_widths,
)
from src.data.signals import signals_enabled, user_graph_embed_enabled
from src.model.embed_fusion import build_embed_fusion
from src.model.logit_expr import LogitExpression
from src.model.logit_fuse import LogitFuse
from src.model.signals import CandidateSignals
from src.model.user_graph_embed import UserGraphEmbed
from src.model.users import LookupUserProvider, NullUserProvider, SnapshotUserProvider


class Recommender(nn.Module):
    def __init__(self, n_poi_in, n_category_in, n_poi_out, cfg, user_provider):
        super().__init__()
        widths = resolve_history_widths(cfg)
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
            readout_mode=str(cfg.get("encoder_readout_mode", "last") or "last"),
            readout_k=int(cfg.get("encoder_readout_k", 8) or 8),
            time_gap_pos=bool(cfg.get("encoder_time_gap_pos", False)),
            valid_positions=bool(cfg.get("encoder_valid_positions", True)),
        )
        from src.model.seq_synergy import SurdBlockGate, seq_synergy_enabled

        self.synergy_seq_mode = str(cfg.get("synergy_seq_mode", "off") or "off").lower()
        self.blocks = InteractionBlocks(
            int(cfg["encoder_dim"]),
            int(cfg["interaction_dim"]),
            widths,
            synergy_fuse_mode=str(cfg.get("synergy_fuse_mode", "prod") or "prod"),
            synergy_attn_heads=int(cfg.get("synergy_attn_heads", 2) or 2),
            synergy_bilinear_rank=int(cfg.get("synergy_bilinear_rank", 4) or 4),
            synergy_prod_attn_gate_init=float(
                cfg.get("synergy_prod_attn_gate_init", 0.0) or 0.0
            ),
            synergy_seq_mode=self.synergy_seq_mode,
            synergy_seq_kv_mode=str(cfg.get("synergy_seq_kv_mode", "sum") or "sum"),
            synergy_seq_causal=bool(cfg.get("synergy_seq_causal", True)),
            synergy_seq_heads=int(cfg.get("synergy_seq_heads", 2) or 2),
            synergy_seq_max_len=int(cfg.get("synergy_seq_max_len", 16) or 16),
            synergy_seq_mix_prod=bool(cfg.get("synergy_seq_mix_prod", True)),
            synergy_seq_prod_gate_init=float(
                cfg.get("synergy_seq_prod_gate_init", -8.0) or -8.0
            ),
            synergy_seq_use_type_emb=bool(cfg.get("synergy_seq_use_type_emb", True)),
            synergy_seq_pure=bool(cfg.get("synergy_seq_pure", False)),
            synergy_seq_q_mode=str(cfg.get("synergy_seq_q_mode", "first") or "first"),
            synergy_seq_post_ffn=bool(cfg.get("synergy_seq_post_ffn", False)),
            synergy_seq_dropout=float(cfg.get("synergy_seq_dropout", 0.0) or 0.0),
            seq_readout_mode=str(cfg.get("encoder_readout_mode", "last") or "last"),
            seq_readout_k=int(cfg.get("encoder_readout_k", 8) or 8),
        )
        self.surd_block_gate = SurdBlockGate(
            widths,
            mode=str(cfg.get("surd_block_gate_mode", "none") or "none"),
            temperature=float(cfg.get("surd_block_gate_temp", 1.0) or 1.0),
            topk=int(cfg.get("surd_block_gate_topk", 0) or 0),
            use_sparsemax=bool(cfg.get("surd_block_gate_sparsemax", False)),
            base_width=int(widths[0]),
        )
        self._seq_synergy = seq_synergy_enabled(cfg)
        if cfg.get("synergy_query_residual", False):
            attn = self.blocks.seq_xattn
            if attn is None or not attn.pure or attn.kv_mode not in ("sum","add") or attn.post_ffn:
                raise ValueError("query residual requires pure sum XAttn without post-FFN")
            attn.query_residual = True
        self.fast_xattn = False
        self.set_fast_xattn(self._seq_synergy and bool(cfg.get("fast_xattn", False)))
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
        w_std = float(cfg.get("w_init_std", 0.02) or 0.02)
        nn.init.normal_(self.W, std=max(w_std, 1e-8))
        # Optional query / dot magnitude knobs (default off = identity).
        self.query_pre_scale = float(cfg.get("query_pre_scale", 1.0) or 1.0)
        self.signal_dot_align_mode = str(cfg.get("signal_dot_align_mode", "none") or "none").lower()
        self.use_dot_logit_scale = bool(cfg.get("use_dot_logit_scale", False))
        if self.use_dot_logit_scale:
            # softplus^{-1}(1) ≈ 0.541 so scale≈1 at init.
            self.dot_logit_scale_raw = nn.Parameter(torch.tensor(0.541324854))
        else:
            self.dot_logit_scale_raw = None
        if self.signal_dot_align_mode in {"temperature", "temp", "learnable_temp"}:
            self.signal_align_temp_raw = nn.Parameter(torch.tensor(0.541324854))
        else:
            self.signal_align_temp_raw = None
        if self.signal_dot_align_mode in {"layernorm", "ln"}:
            self.signal_align_ln = nn.LayerNorm(n_poi_out)
        else:
            self.signal_align_ln = None
        # None keeps the logit equal to q · W + b. Scales exist only for flags that are on.
        self.candidate_signals = CandidateSignals(cfg) if signals_enabled(cfg) else None
        self.logit_expr = LogitExpression(
            cfg, n_poi_out, output_dim, int(cfg["encoder_dim"])
        )
        # Rank-aware a⊕s fusion (default sum = legacy add). Opt-in via logit_fuse_mode.
        self.logit_fuse = LogitFuse(cfg)
        from src.model.score_residual import ScoreResidual

        self.score_residual = ScoreResidual(cfg)
        if not self.score_residual.enabled():
            self.score_residual = None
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
        # Optional per-POI SURD injections (default off).
        self.use_surd_cand_bias = bool(cfg.get("use_surd_cand_bias", False))
        self.use_surd_hist_token = bool(cfg.get("use_surd_hist_token", False))
        self.surd_hist_token_targets = str(cfg.get("surd_hist_token_targets", "p") or "p").lower()
        # Dense SURD MoE over 16 blocks (t458u). none|sample|candidate|both.
        self.surd_moe_mode = str(cfg.get("surd_moe_mode", "none") or "none").lower()
        # ppt: output_id (PAD/UNK drop + ID−2). Legacy climbs may set input_id.
        # Default input_id keeps old xattn runs unchanged; ppt yamls set output_id (ID−2).
        self.surd_history_index = str(cfg.get("surd_history_index", "input_id") or "input_id").lower()
        self.surd_eval_mode = str(cfg.get("surd_eval_mode", "legacy") or "legacy").lower()
        self.surd_loss_mode = str(cfg.get("surd_loss_mode", "kl") or "kl").lower()
        # Do NOT assign self._surd_teacher = None here: attach_surd_prior registers
        # it as a buffer; a plain attribute of the same name makes register_buffer raise.
        self.surd_cand_bias = None
        self.surd_hist_token = None
        self.surd_moe = None
        self._surd_moe_aux: dict = {}
        self._surd_prior_cutoff = None
        if self.use_surd_cand_bias:
            from src.model.surd_inject import SurdCandBias

            self.surd_cand_bias = SurdCandBias(
                hidden=int(cfg.get("surd_cand_bias_hidden", 32) or 32),
                scale_init=float(cfg.get("surd_cand_bias_scale", 1.0) or 1.0),
            )
        if self.use_surd_hist_token:
            from src.model.surd_inject import SurdHistTokenProj

            self.surd_hist_token = SurdHistTokenProj(
                enc_dim=int(cfg["encoder_dim"]),
                hidden=int(cfg.get("surd_hist_token_hidden", 32) or 32),
            )
        self.surd_moe_cand = None
        self.surd_moe_cand_separate = bool(cfg.get("surd_moe_cand_separate", False))
        if self.surd_moe_mode not in {"", "none", "off", "false", "0"}:
            from src.model.surd_inject import SurdMoERouter

            moe_kw = dict(
                hidden=int(cfg.get("surd_moe_hidden", 32) or 32),
                temperature=float(cfg.get("surd_moe_temp", 1.0) or 1.0),
                pool=str(cfg.get("surd_moe_pool", "mean") or "mean"),
                lb_weight=float(cfg.get("surd_moe_lb_weight", 0.0) or 0.0),
                zloss_weight=float(cfg.get("surd_moe_zloss_weight", 0.0) or 0.0),
            )
            self.surd_moe = SurdMoERouter(**moe_kw)
            if self.surd_moe_cand_separate:
                # Candidate routing gets its own gates; sample routing stays shared-init identical.
                self.surd_moe_cand = SurdMoERouter(**moe_kw)

    def set_fast_xattn(self, enabled=True):
        from src.model.fast_xattn import supports_packed
        self.fast_xattn = bool(enabled)
        self.blocks.packed_xattn = self.fast_xattn and supports_packed(self.blocks)
        for encoder in self.encoder.encoders.values():
            for layer in encoder.layers:
                layer.attn.use_sdpa = self.fast_xattn

    def clear_surd_prior(self) -> None:
        """Detach teacher buffer (epoch start / no-snapshot batches)."""
        if "_surd_teacher" in self._buffers:
            self._buffers["_surd_teacher"] = None
        self.__dict__.pop("_surd_teacher", None)
        self._surd_moe_aux = {}
        self._surd_prior_cutoff = None

    def attach_surd_prior(self, prior) -> None:
        """Attach per-POI teacher table + fill teacher_global mean when needed."""
        if prior is None:
            self.clear_surd_prior()
            return
        teacher = getattr(prior, "teacher", None)
        valid = getattr(prior, "valid", None)
        if teacher is None:
            self.clear_surd_prior()
            return
        self._surd_prior_cutoff = int(getattr(prior, "cutoff", 0) or 0)
        full = torch.as_tensor(teacher, dtype=torch.float32)
        # Keep a device-movable buffer for hist/cand injections.
        # Prefer direct _buffers writes: a stale plain attr named _surd_teacher
        # makes nn.Module.register_buffer raise KeyError.
        if "_surd_teacher" in self.__dict__ and "_surd_teacher" not in self._buffers:
            self.__dict__.pop("_surd_teacher", None)
        if "_surd_teacher" in self._buffers:
            buf = self._buffers["_surd_teacher"]
            if buf is None or tuple(buf.shape) != tuple(full.shape):
                self._buffers["_surd_teacher"] = full.clone().to(
                    device=buf.device if buf is not None else full.device
                )
            else:
                buf.copy_(full)
        else:
            try:
                self.register_buffer("_surd_teacher", full.clone(), persistent=False)
            except KeyError:
                self._buffers["_surd_teacher"] = full.clone()
        if self.surd_block_gate is None:
            return
        tensor = full
        if valid is not None:
            mask = torch.as_tensor(valid, dtype=torch.bool)
            if mask.any():
                tensor = tensor[mask]
        if tensor.numel() == 0:
            return
        self.surd_block_gate.set_teacher_mean(tensor.mean(dim=0))

    def _history_index_mode(self) -> str:
        return str(getattr(self, "surd_history_index", "output_id") or "output_id").lower()

    def _history_teacher_rows(self, batch):
        teacher = getattr(self, "_surd_teacher", None)
        if teacher is None:
            return None
        from src.model.surd_inject import mean_history_teacher

        return mean_history_teacher(
            teacher, batch.poi, batch.valid, index_mode=self._history_index_mode()
        )

    def _surd_moe_omegas(self, batch):
        """Dense MoE ω for sample and/or candidate. Returns (ω_s[B,16]|None, ω_c[V,16]|None).

        No teacher (incremental early segment): neutral ω≡1 so bilateral routing stays on.
        """
        self._surd_moe_aux = {}
        if self.surd_moe is None:
            return None, None
        teacher = getattr(self, "_surd_teacher", None)
        mode = self.surd_moe_mode
        from src.model.surd_inject import N_BLOCKS

        batch_size = int(batch.poi.shape[0])
        vocab_n = int(self.W.shape[0])
        ones_s = self.W.new_ones((batch_size, N_BLOCKS))
        ones_c = self.W.new_ones((vocab_n, N_BLOCKS))
        if teacher is None:
            omega_s = ones_s if mode in {"sample", "hist", "both", "sample_cand", "all"} else None
            omega_c = ones_c if mode in {"candidate", "cand", "both", "sample_cand", "all"} else None
            return omega_s, omega_c
        omega_s = omega_c = None
        aux_acc: dict = {}
        hist_mode = self._history_index_mode()
        if mode in {"sample", "hist", "both", "sample_cand", "all"}:
            s_bar = self.surd_moe.pool_history(
                teacher, batch.poi, batch.valid, index_mode=hist_mode
            )
            omega_s, aux_s = self.surd_moe.route(s_bar)
            aux_acc.update({f"sample_{k}": v for k, v in aux_s.items()})
        if mode in {"candidate", "cand", "both", "sample_cand", "all"}:
            router = self.surd_moe_cand if self.surd_moe_cand is not None else self.surd_moe
            omega_c, aux_c = router.route(teacher)
            aux_acc.update({f"cand_{k}": v for k, v in aux_c.items()})
        self._surd_moe_aux = aux_acc
        return omega_s, omega_c

    def surd_moe_aux_loss(self) -> torch.Tensor:
        """Optional LB / z-loss (default weights 0 → zero)."""
        if self.surd_moe is None:
            return self.W.new_zeros(())
        aux = self.surd_moe.aux_loss(self._surd_moe_aux, self.W.new_zeros(()))
        if self.surd_moe_cand is not None:
            aux = aux + self.surd_moe_cand.aux_loss(self._surd_moe_aux, self.W.new_zeros(()))
        return aux

    def _inject_hist_surd_tokens(self, full, batch):
        """Add projected history-POI SURD into encoder token states (no label)."""
        if self.surd_hist_token is None:
            return full
        teacher = getattr(self, "_surd_teacher", None)
        if teacher is None:
            return full
        from src.model.surd_inject import history_teacher_steps

        steps, step_ok = history_teacher_steps(
            teacher, batch.poi, batch.valid, index_mode=self._history_index_mode()
        )
        delta = self.surd_hist_token(steps)
        mask = step_ok.unsqueeze(-1).to(dtype=delta.dtype)
        delta = delta * mask
        targets = self.surd_hist_token_targets
        out = dict(full)
        if targets in {"p", "poi", "p_only"}:
            out["P"] = out["P"] + delta
        elif targets in {"all", "pctl"}:
            for name in SOURCES:
                out[name] = out[name] + delta
        else:
            out["P"] = out["P"] + delta
        return out

    def encode_query(self, batch):
        token_deltas = None
        synergy = None
        if self.embed_fusion is not None:
            if self._signal_index is None:
                raise RuntimeError("embed fusion is on; attach a signal index before scoring")
            token_deltas = self.embed_fusion.token_deltas(batch, self.encoder, self._signal_index)
            synergy = self.embed_fusion.synergy_deltas(batch, self.encoder, self._signal_index)
        hist_rows = None
        gate_mode = str(getattr(self.surd_block_gate, "mode", "none") or "none").lower()
        if gate_mode in {"teacher_hist", "hist_teacher", "surd_hist"}:
            hist_rows = self._history_teacher_rows(batch)
        if self._seq_synergy:
            if self.fast_xattn:
                full = self.encoder(batch, states_only=True, token_deltas=token_deltas)
            else:
                _, full = self.encoder(batch, return_states=True, token_deltas=token_deltas)
            if self.use_surd_hist_token:
                full = self._inject_hist_surd_tokens(full, batch)
            pieces, trajectory, history = self.blocks.forward_sequence(
                full, batch.valid, synergy_add=synergy
            )
            pieces = self.surd_block_gate(pieces, teacher_rows=hist_rows)
            trajectory = torch.cat(pieces, dim=-1)
        else:
            # Hist-token SURD needs sequence states; only wired on synergy_seq xattn path.
            hidden = self.encoder(batch, token_deltas=token_deltas)
            trajectory, history = self.blocks(hidden, synergy_add=synergy)
            if gate_mode not in {
                "",
                "none",
                "off",
                "false",
            }:
                # Allow SURD gating on the legacy vector path too.
                widths = self.widths
                parts = list(torch.split(trajectory, widths, dim=-1))
                parts = self.surd_block_gate(parts, teacher_rows=hist_rows)
                trajectory = torch.cat(parts, dim=-1)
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
        query = torch.cat([trajectory, user], dim=-1)
        scale = float(getattr(self, "query_pre_scale", 1.0) or 1.0)
        if scale != 1.0:
            query = query * scale
        return query

    def _align_signal_extra(self, extra, dot_logits):
        """Rescale Σαf toward qWᵀ+b magnitude. Default mode leaves extra unchanged."""
        mode = str(getattr(self, "signal_dot_align_mode", "none") or "none").lower()
        if extra is None or mode in {"", "none", "off", "false"}:
            return extra
        if mode in {"std", "std_match", "std_norm"}:
            dot_std = dot_logits.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            extra_std = extra.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            return extra * (dot_std / extra_std)
        if mode in {"layernorm", "ln"}:
            if self.signal_align_ln is not None:
                return self.signal_align_ln(extra)
            mean = extra.mean(dim=-1, keepdim=True)
            std = extra.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            return (extra - mean) / std
        if mode in {"temperature", "temp", "learnable_temp"}:
            if self.signal_align_temp_raw is None:
                return extra
            temp = torch.nn.functional.softplus(self.signal_align_temp_raw).clamp_min(1e-3)
            return extra / temp
        raise ValueError(f"unknown signal_dot_align_mode: {mode}")

    def _dot_logits(self, query):
        logits = query @ self.W.T + self.b
        if self.use_dot_logit_scale and self.dot_logit_scale_raw is not None:
            scale = torch.nn.functional.softplus(self.dot_logit_scale_raw).clamp_min(1e-3)
            logits = logits * scale
        return logits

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

    def _add_surd_cand_bias(self, logits: torch.Tensor) -> torch.Tensor:
        if self.surd_cand_bias is None:
            return logits
        teacher = getattr(self, "_surd_teacher", None)
        if teacher is None:
            return logits
        bias = self.surd_cand_bias(teacher.to(device=logits.device))
        if bias.shape[0] != logits.shape[-1]:
            # Vocab mismatch: skip rather than crash mid-climb.
            return logits
        return logits + bias.unsqueeze(0)

    def _apply_score_residual(self, logits: torch.Tensor, batch) -> torch.Tensor:
        """Post-fuse residuals (stay I_j / personal timed H_j). No-op when off."""
        if self.score_residual is None:
            return logits
        return self.score_residual(logits, batch)

    def attach_timed_dest(self, index) -> None:
        if self.score_residual is not None:
            self.score_residual.attach_timed_index(index)

    def forward(self, batch):
        query = self.encode_query(batch)
        omega_s, omega_c = self._surd_moe_omegas(batch)
        use_moe = omega_s is not None or omega_c is not None
        if use_moe and not self._strong_logit_expr():
            if self.fast_xattn:
                from src.model.fast_xattn import fused_logits as blockwise_gated_logits
            else:
                from src.model.surd_inject import blockwise_gated_logits

            logits = blockwise_gated_logits(
                query,
                self.W,
                self.b,
                self.widths,
                self.user_dim,
                omega_sample=omega_s,
                omega_cand=omega_c,
            )
            if self.use_dot_logit_scale and self.dot_logit_scale_raw is not None:
                scale = torch.nn.functional.softplus(self.dot_logit_scale_raw).clamp_min(1e-3)
                logits = logits * scale
            extra = self.extra_logits(batch, query=query)
            extra = self._align_signal_extra(extra, logits)
            if hasattr(self.logit_fuse, "bind_rank_labels"):
                self.logit_fuse.bind_rank_labels(getattr(batch, "y", None))
            logits = self.logit_fuse(logits, extra)
            return self._apply_score_residual(self._add_surd_cand_bias(logits), batch)
        if not self._strong_logit_expr():
            logits = self._dot_logits(query)
            extra = self.extra_logits(batch, query=query)
            extra = self._align_signal_extra(extra, logits)
            if hasattr(self.logit_fuse, "bind_rank_labels"):
                self.logit_fuse.bind_rank_labels(getattr(batch, "y", None))
            logits = self.logit_fuse(logits, extra)
            return self._apply_score_residual(self._add_surd_cand_bias(logits), batch)
        flags: list[str] = []
        stack = None
        if self.candidate_signals is not None:
            if self._signal_index is None:
                raise RuntimeError("candidate signals are on; attach a signal index before scoring")
            flags, stack = self.candidate_signals.feature_stack(
                batch, self._signal_index, query=query
            )
            # Align stacked channels toward current dot logits when requested.
            if stack is not None and self.signal_dot_align_mode not in {"", "none", "off", "false"}:
                dot = self._dot_logits(query)
                aligned = []
                for i in range(stack.shape[1]):
                    aligned.append(self._align_signal_extra(stack[:, i], dot))
                stack = torch.stack(aligned, dim=1)
        hist_states = hist_valid = None
        if self.logit_expr.mode == "cross_attn":
            hist_states, hist_valid = self._history_token_states(batch)
        logits = self.logit_expr(
            query,
            self.W,
            self.b,
            flags=flags,
            signal_stack=stack,
            history_states=hist_states,
            history_valid=hist_valid,
        )
        return self._apply_score_residual(self._add_surd_cand_bias(logits), batch)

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
