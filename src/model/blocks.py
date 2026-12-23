"""Column order for the 128-d query, and the four source encoders.

History blocks, in order: base, P, C, T, L, six pairs, four triples, PCTL.
That is 16 blocks and, with the default widths, 112 dimensions. The user block is appended
by the recommender and is not part of HISTORY_BLOCKS.

SURD redundancy and synergy columns use the same multi-source names, in this same order.
Edit this file to add or drop a source subset. Then keep output_dim in the yaml equal to
the new history width plus user_dim.
"""

import math
from itertools import combinations

import torch
import torch.nn as nn

from src.data.features import LOC_DIM, TIME_DIM

EPS = 1e-8
SOURCES = ("P", "C", "T", "L")


def _names(order):
    return tuple("".join(combo) for combo in combinations(SOURCES, order))


PAIRS = _names(2)
TRIPLES = _names(3)
QUADS = _names(4)
MULTIS = PAIRS + TRIPLES + QUADS
BLOCK_NAMES = ("base",) + SOURCES + MULTIS
# base 12, four singles 8, six pairs 8, five higher-order blocks 4.
DEFAULT_HISTORY_WIDTHS = (12,) + (8,) * 4 + (8,) * 6 + (4,) * 5


def history_widths(override):
    if override is None:
        return DEFAULT_HISTORY_WIDTHS
    widths = tuple(int(w) for w in override)
    if len(widths) != len(BLOCK_NAMES):
        raise ValueError(f"history_widths needs {len(BLOCK_NAMES)} ints, got {len(widths)}")
    if any(w <= 0 for w in widths):
        raise ValueError("history widths must be positive")
    return widths


# Climb SOTA (Beijing lead overlays): base 24, singles+pairs 16, triples+quad 8.
BEIJING_SOTA_HISTORY_WIDTHS = (24,) + (16,) * 10 + (8,) * 5
# Raise triples/quad from 8→16 (pairs already 16).
TRIPLES16_HISTORY_WIDTHS = (24,) + (16,) * 15
# Every block width 16 (including base).
UNIFORM16_HISTORY_WIDTHS = (16,) * 16

HISTORY_WIDTH_PROFILES = {
    "sota": BEIJING_SOTA_HISTORY_WIDTHS,
    "beijing_sota": BEIJING_SOTA_HISTORY_WIDTHS,
    "triples16": TRIPLES16_HISTORY_WIDTHS,
    "higher16": TRIPLES16_HISTORY_WIDTHS,
    "uniform16": UNIFORM16_HISTORY_WIDTHS,
    "all16": UNIFORM16_HISTORY_WIDTHS,
}


def resolve_history_widths(cfg):
    """Resolve block widths from `history_width_profile` or `history_widths`.

    Profile wins when set (and not none/off). Callers must keep
    output_dim == sum(widths) + user_dim.
    """
    profile = str((cfg or {}).get("history_width_profile") or "").lower()
    if profile in {"", "none", "null", "default", "off", "false"}:
        return history_widths((cfg or {}).get("history_widths"))
    if profile not in HISTORY_WIDTH_PROFILES:
        raise ValueError(
            "history_width_profile must be none|sota|triples16|uniform16, "
            f"got {profile!r}"
        )
    return HISTORY_WIDTH_PROFILES[profile]


def surd_column_names():
    return tuple(f"U_{name}" for name in SOURCES) + tuple(f"R_{name}" for name in MULTIS) + tuple(
        f"S_{name}" for name in MULTIS
    )


def block_signature(widths, user_dim):
    return {
        "blocks": [
            {"name": name, "width": int(width)} for name, width in zip(BLOCK_NAMES, widths)
        ]
        + [{"name": "user", "width": int(user_dim)}],
        "surd_columns": list(surd_column_names()),
    }


def l2_normalize(v, eps=EPS):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def last_valid_index(valid):
    positions = torch.arange(valid.shape[1], device=valid.device).unsqueeze(0)
    masked = torch.where(valid, positions, torch.full_like(positions, -1))
    last = masked.max(dim=1).values
    if torch.any(last < 0):
        raise ValueError("every row needs at least one observed check-in")
    return last


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must divide into n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, key_padding):
        # key_padding True marks a padded step. Causal: a step cannot see later steps.
        # Padded queries are zeroed so they do not train the shared weights.
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        if getattr(self, "use_sdpa", False):
            causal = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
            allowed = causal & ~key_padding[:, None, None, :]
            context = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            context = context.masked_fill(key_padding[:, None, :, None], 0)
            return self.out(context.transpose(1, 2).reshape(batch, length, -1))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.view(1, 1, length, length), float("-inf"))
        scores = scores.masked_fill(key_padding.view(batch, 1, 1, length), float("-inf"))
        blocked = torch.isinf(scores).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, 0.0)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(blocked, 0.0)
        weights = weights.masked_fill(key_padding.view(batch, 1, length, 1), 0.0)
        context = torch.matmul(weights, v)
        context = context.permute(0, 2, 1, 3).contiguous().view(batch, length, -1)
        return self.out(context)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if float(dropout) > 0.0 else None

    def forward(self, x, key_padding):
        attn = self.attn(x, key_padding)
        if self.drop is not None:
            attn = self.drop(attn)
        x = self.norm1(x + attn)
        ff = self.ff(x)
        if self.drop is not None:
            ff = self.drop(ff)
        x = self.norm2(x + ff)
        return x


class CausalEncoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)
        )

    def forward(self, x, key_padding):
        for layer in self.layers:
            x = layer(x, key_padding)
        return x


class SourceEncoder(nn.Module):
    """Four separate causal Transformer encoders. Position ids are shared; weights are not.

    Default readout is last-valid (B×d_enc). Optional modes (mean / attn / multi /
    last-k) still emit one vector per source so InteractionBlocks stay unchanged.
    Per-step states are discarded unless return_states=True.
    """

    def __init__(
        self,
        n_poi,
        n_category,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_history,
        dropout=0.0,
        readout_mode="last",
        readout_k=8,
        time_gap_pos=False,
        valid_positions=True,
    ):
        super().__init__()
        self.max_history = max_history
        self.readout_mode = str(readout_mode or "last").lower()
        self.readout_k = max(1, int(readout_k))
        self.time_gap_pos = bool(time_gap_pos)
        self.valid_positions = bool(valid_positions)
        self.poi = nn.Embedding(n_poi, d_model, padding_idx=0)
        self.category = nn.Embedding(n_category, d_model, padding_idx=0)
        self.time_proj = nn.Linear(TIME_DIM, d_model)
        self.loc_proj = nn.Linear(LOC_DIM, d_model)
        self.position = nn.Embedding(max_history, d_model)
        self.encoders = nn.ModuleDict(
            {
                name: CausalEncoder(d_model, n_layers, n_heads, d_ff, dropout=dropout)
                for name in SOURCES
            }
        )
        needs_attn = self.readout_mode in {
            "attn",
            "attention",
            "multi",
            "lma",
            "last_mean_attn",
            "lastk_attn",
            "recent_attn",
        }
        if needs_attn:
            self.readout_score = nn.Linear(d_model, 1)
        else:
            self.readout_score = None
        if self.readout_mode in {"multi", "lma", "last_mean_attn"}:
            # Near-identity on the last-valid slice at init so default behaviour is preserved.
            self.readout_fuse = nn.Linear(3 * d_model, d_model)
            nn.init.zeros_(self.readout_fuse.bias)
            with torch.no_grad():
                self.readout_fuse.weight.zero_()
                self.readout_fuse.weight[:, :d_model].copy_(torch.eye(d_model))
        else:
            self.readout_fuse = None
        if self.time_gap_pos:
            # Additive gap bias from (log_gap_hours, gap_valid); zero-init ≈ absolute pos only.
            self.gap_pos = nn.Linear(2, d_model)
            nn.init.zeros_(self.gap_pos.weight)
            nn.init.zeros_(self.gap_pos.bias)
        else:
            self.gap_pos = None

    def _masked_mean(self, states, mask):
        weights = mask.unsqueeze(-1).to(dtype=states.dtype)
        denom = weights.sum(dim=1).clamp_min(1.0)
        return (states * weights).sum(dim=1) / denom

    def _attn_pool(self, states, valid, score_mask=None):
        scores = self.readout_score(states).squeeze(-1)
        invalid = ~valid
        if score_mask is not None:
            invalid = invalid | (~score_mask)
        scores = scores.masked_fill(invalid, float("-inf"))
        blocked = torch.isinf(scores).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, 0.0)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(blocked, 0.0)
        return (weights.unsqueeze(-1) * states).sum(dim=1)

    def _lastk_mask(self, valid, last, k):
        length = valid.shape[1]
        positions = torch.arange(length, device=valid.device).unsqueeze(0)
        start = (last - (k - 1)).clamp_min(0).unsqueeze(1)
        end = last.unsqueeze(1)
        return valid & (positions >= start) & (positions <= end)

    def _readout(self, states, valid, last, rows):
        mode = self.readout_mode
        last_vec = states[rows, last]
        if mode in {"", "last", "last_valid", "none", "off", "false"}:
            return last_vec
        if mode in {"mean", "avg", "average"}:
            return self._masked_mean(states, valid)
        if mode in {"attn", "attention"}:
            return self._attn_pool(states, valid)
        if mode in {"lastk_mean", "recent_mean"}:
            return self._masked_mean(states, self._lastk_mask(valid, last, self.readout_k))
        if mode in {"lastk_attn", "recent_attn"}:
            window = self._lastk_mask(valid, last, self.readout_k)
            return self._attn_pool(states, valid, score_mask=window)
        if mode in {"multi", "lma", "last_mean_attn"}:
            mean_vec = self._masked_mean(states, valid)
            attn_vec = self._attn_pool(states, valid)
            return self.readout_fuse(torch.cat([last_vec, mean_vec, attn_vec], dim=-1))
        raise ValueError(
            "encoder_readout_mode must be last|mean|attn|multi|lastk_mean|lastk_attn, "
            f"got {mode!r}"
        )

    def forward(self, batch, return_states=False, token_deltas=None, states_only=False):
        length = batch.poi.shape[1]
        if length > self.max_history:
            raise ValueError(f"prefix length {length} exceeds max_history {self.max_history}")
        if self.valid_positions:
            # Left padding must not shift the position of a real check-in.
            position_ids = (batch.valid.long().cumsum(dim=1) - 1).clamp_min(0)
            pos = self.position(position_ids)
        else:
            pos = self.position(torch.arange(length, device=batch.poi.device)).unsqueeze(0)
        if self.gap_pos is not None:
            # TIME_FIELDS[4:6] = log_gap_hours, gap_valid — interval-aware additive PE.
            pos = pos + self.gap_pos(batch.time[..., 4:6])
        tokens = {
            "P": self.poi(batch.poi) + pos,
            "C": self.category(batch.category) + pos,
            "T": self.time_proj(batch.time) + pos,
            "L": self.loc_proj(batch.loc) + pos,
        }
        if token_deltas:
            for name, delta in token_deltas.items():
                if name in tokens and delta is not None:
                    tokens[name] = tokens[name] + delta
        # True = ignore. Left-padding (right-aligned). Default readout = last valid step.
        padding = ~batch.valid
        if states_only:
            return {name: self.encoders[name](tokens[name], padding) for name in SOURCES}
        last = last_valid_index(batch.valid)
        hidden = {}
        full = {}
        rows = torch.arange(batch.poi.shape[0], device=batch.poi.device)
        for name in SOURCES:
            states = self.encoders[name](tokens[name], padding)
            hidden[name] = self._readout(states, batch.valid, last, rows)
            if return_states:
                full[name] = states
        if return_states:
            return hidden, full
        return hidden


class SynergyMixer(nn.Module):
    """Optional multi-source fusion replacing ∏ low_s (default prod keeps old path)."""

    def __init__(
        self,
        mode,
        interaction_dim,
        n_sources,
        n_heads=2,
        rank=4,
        prod_attn_gate_init=0.0,
    ):
        super().__init__()
        self.mode = str(mode or "prod").lower()
        self.d = int(interaction_dim)
        self.k = int(n_sources)
        self.n_heads = max(1, int(n_heads))
        if self.d % self.n_heads != 0:
            # Fall back to 1 head when interaction_dim does not divide.
            self.n_heads = 1
        self.head_dim = self.d // self.n_heads
        self.rank = max(1, int(rank))
        if self.mode in {"attn", "selfattn", "prod_attn"}:
            self.qkv = nn.Linear(self.d, 3 * self.d)
            self.out = nn.Linear(self.d, self.d)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        else:
            self.qkv = None
            self.out = None
        if self.mode in {"xattn", "crossattn"}:
            self.xq = nn.Linear(self.d, self.d)
            self.xk = nn.Linear(self.d, self.d)
            self.xv = nn.Linear(self.d, self.d)
            self.xout = nn.Linear(self.d, self.d)
            nn.init.zeros_(self.xout.weight)
            nn.init.zeros_(self.xout.bias)
        else:
            self.xq = self.xk = self.xv = self.xout = None
        if self.mode in {"bilinear", "tucker"}:
            self.left = nn.Linear(self.d, self.rank, bias=False)
            self.right = nn.Linear(self.d, self.rank, bias=False)
            self.bilin_out = nn.Linear(self.rank, self.d)
            self.gate = nn.Linear(self.d * 2, self.d)
        else:
            self.left = self.right = self.bilin_out = self.gate = None
        if self.mode == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(self.d * self.k, self.d * 2),
                nn.ReLU(),
                nn.Linear(self.d * 2, self.d),
            )
        else:
            self.mlp = None
        if self.mode in {"softmax", "softmax_mix", "mix"}:
            self.mix_logits = nn.Parameter(torch.zeros(self.k))
        else:
            self.mix_logits = None
        if self.mode == "prod_attn":
            # Default 0 → λ=sigmoid(0)=0.5. Strongly negative (e.g. -8) → λ≈0 ≈ pure prod.
            self.res_gate = nn.Parameter(torch.tensor(float(prod_attn_gate_init)))
        else:
            self.res_gate = None

    def _self_attn(self, tokens):
        # tokens: [B, K, D]
        batch, k, _ = tokens.shape
        qkv = self.qkv(tokens).view(batch, k, 3, self.n_heads, self.head_dim)
        q, key, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        scores = torch.matmul(q, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, v).permute(0, 2, 1, 3).contiguous().view(batch, k, self.d)
        return self.out(ctx).mean(dim=1)

    def _cross_attn(self, tokens):
        # First source = query; remaining = key/value. Fallback to mean if K==1.
        batch, k, _ = tokens.shape
        if k == 1:
            return tokens[:, 0]
        q = self.xq(tokens[:, :1])  # [B,1,D]
        key = self.xk(tokens[:, 1:])
        v = self.xv(tokens[:, 1:])
        qh = q.view(batch, 1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        kh = key.view(batch, k - 1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        vh = v.view(batch, k - 1, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(weights, vh).permute(0, 2, 1, 3).contiguous().view(batch, 1, self.d)
        return self.xout(ctx[:, 0])

    def _bilinear(self, tokens):
        # Pairwise low-rank bilinear, gated residual over mean.
        mean = tokens.mean(dim=1)
        acc = torch.zeros(tokens.shape[0], self.rank, device=tokens.device, dtype=tokens.dtype)
        for i in range(self.k):
            for j in range(i + 1, self.k):
                acc = acc + self.left(tokens[:, i]) * self.right(tokens[:, j])
        fused = self.bilin_out(acc)
        gate = torch.sigmoid(self.gate(torch.cat([mean, fused], dim=-1)))
        return gate * fused + (1.0 - gate) * mean

    def forward(self, tokens, prod_fallback):
        """tokens [B,K,D]; prod_fallback [B,D] = ∏ low_s (and optional synergy_add)."""
        mode = self.mode
        if mode in {"", "prod", "product", "mul"}:
            return prod_fallback
        if mode in {"attn", "selfattn"}:
            return self._self_attn(tokens)
        if mode in {"xattn", "crossattn"}:
            return self._cross_attn(tokens)
        if mode in {"bilinear", "tucker"}:
            return self._bilinear(tokens)
        if mode == "mlp":
            return self.mlp(tokens.reshape(tokens.shape[0], -1))
        if mode in {"softmax", "softmax_mix", "mix"}:
            weights = torch.softmax(self.mix_logits, dim=0).view(1, self.k, 1)
            return (weights * tokens).sum(dim=1)
        if mode == "prod_attn":
            attn = self._self_attn(tokens)
            mix = torch.sigmoid(self.res_gate)
            return (1.0 - mix) * prod_fallback + mix * attn
        raise ValueError(f"unknown synergy_fuse_mode: {mode}")


class InteractionBlocks(nn.Module):
    """16 gated trajectory blocks. Returns their concatenation and H* = [h_P; h_C; h_T; h_L].

    Optional t434u sequence path (`synergy_seq_mode`): keep B×N×d through multi-source
    cross-attn, then pool with SequenceReadout. Default vector path is unchanged.
    """

    def __init__(
        self,
        encoder_dim,
        interaction_dim,
        widths,
        synergy_fuse_mode="prod",
        synergy_attn_heads=2,
        synergy_bilinear_rank=4,
        synergy_prod_attn_gate_init=0.0,
        synergy_seq_mode="off",
        synergy_seq_kv_mode="sum",
        synergy_seq_causal=True,
        synergy_seq_heads=2,
        synergy_seq_max_len=16,
        synergy_seq_mix_prod=True,
        synergy_seq_prod_gate_init=-8.0,
        synergy_seq_use_type_emb=True,
        synergy_seq_pure=False,
        synergy_seq_q_mode="first",
        synergy_seq_post_ffn=False,
        synergy_seq_dropout=0.0,
        seq_readout_mode="last",
        seq_readout_k=8,
    ):
        super().__init__()
        self.widths = tuple(widths)
        self.names = BLOCK_NAMES
        self.synergy_fuse_mode = str(synergy_fuse_mode or "prod").lower()
        self.synergy_seq_mode = str(synergy_seq_mode or "off").lower()
        self.synergy_seq_max_len = int(synergy_seq_max_len or 0)
        self.synergy_seq_pure = bool(synergy_seq_pure)
        if len(self.widths) != len(self.names):
            raise ValueError("width count does not match block names")
        self.to_interaction = nn.ModuleDict(
            {name: nn.Linear(encoder_dim, interaction_dim) for name in SOURCES}
        )
        self.proj = nn.ModuleList()
        self.gate = nn.ModuleList()
        self.mixers = nn.ModuleDict()
        history_dim = encoder_dim * len(SOURCES)
        for name, width in zip(self.names, self.widths):
            in_dim = history_dim if name == "base" else interaction_dim
            self.proj.append(nn.Linear(in_dim, width))
            gate = nn.Linear(width, 1)
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
            self.gate.append(gate)
            # Multi-source synergy blocks (pairs/triples/quad); singles stay passthrough.
            if name in MULTIS and self.synergy_fuse_mode not in {"", "prod", "product", "mul"}:
                self.mixers[name] = SynergyMixer(
                    self.synergy_fuse_mode,
                    interaction_dim,
                    n_sources=len(name),
                    n_heads=synergy_attn_heads,
                    rank=synergy_bilinear_rank,
                    prod_attn_gate_init=synergy_prod_attn_gate_init,
                )
        self.seq_enabled = self.synergy_seq_mode not in {"", "off", "none", "false", "0"}
        self.seq_xattn = None
        self.seq_readout = None
        self.seq_base_readout = None
        if self.seq_enabled:
            from src.model.seq_synergy import SeqSynergyCrossAttn, SequenceReadout

            # Pool fused B×N×d_int (and base B×N×4d_enc) then project to block widths.
            self.seq_xattn = SeqSynergyCrossAttn(
                interaction_dim,
                n_heads=synergy_seq_heads,
                kv_mode=synergy_seq_kv_mode,
                causal=bool(synergy_seq_causal),
                use_type_emb=bool(synergy_seq_use_type_emb),
                mix_prod=bool(synergy_seq_mix_prod) and not bool(synergy_seq_pure),
                prod_gate_init=float(synergy_seq_prod_gate_init),
                pure=bool(synergy_seq_pure),
                q_mode=str(synergy_seq_q_mode or "first"),
                post_ffn=bool(synergy_seq_post_ffn),
                dropout=float(synergy_seq_dropout or 0.0),
            )
            self.seq_readout = SequenceReadout(
                interaction_dim,
                mode=seq_readout_mode,
                readout_k=seq_readout_k,
            )
            self.seq_base_readout = SequenceReadout(
                history_dim,
                mode=seq_readout_mode,
                readout_k=seq_readout_k,
            )

    def forward(self, hidden, synergy_add=None):
        packed = torch.cat([hidden[name] for name in SOURCES], dim=-1)
        low = {name: torch.tanh(self.to_interaction[name](hidden[name])) for name in SOURCES}
        pieces = []
        for name, proj, gate in zip(self.names, self.proj, self.gate):
            if name == "base":
                raw = proj(packed)
            elif name in SOURCES:
                raw = proj(low[name])
            else:
                # Multi-source: default product; optional mixer replaces/residuals it.
                prod = low[name[0]]
                for source in name[1:]:
                    prod = prod * low[source]
                if synergy_add and name in synergy_add:
                    prod = prod + synergy_add[name]
                if name in self.mixers:
                    tokens = torch.stack([low[s] for s in name], dim=1)
                    fused = self.mixers[name](tokens, prod)
                else:
                    fused = prod
                raw = proj(fused)
            scale = 2.0 * torch.sigmoid(gate(raw))
            pieces.append(scale * l2_normalize(raw))
        return torch.cat(pieces, dim=-1), packed

    def forward_sequence(self, full_states, valid, synergy_add=None):
        """Sequence synergy path. `full_states[s]`: B×N×encoder_dim; returns (traj, packed_vec)."""
        if not self.seq_enabled or self.seq_xattn is None:
            raise RuntimeError("forward_sequence requires synergy_seq_mode on")
        from src.model.seq_synergy import truncate_last_k

        states, valid = truncate_last_k(full_states, valid, self.synergy_seq_max_len)
        # H* for user gate: last-valid concat (same as legacy packed).
        rows = torch.arange(valid.shape[0], device=valid.device)
        last = last_valid_index(valid)
        packed = torch.cat([states[name][rows, last] for name in SOURCES], dim=-1)
        if getattr(self, "packed_xattn", False):
            from src.model.fast_xattn import packed_blocks
            return packed_blocks(self, states, valid, packed)
        low = {
            name: torch.tanh(self.to_interaction[name](states[name])) for name in SOURCES
        }
        pieces = []
        for name, proj, gate in zip(self.names, self.proj, self.gate):
            if name == "base":
                seq = torch.cat([states[s] for s in SOURCES], dim=-1)
                vec = self.seq_base_readout(seq, valid)
                raw = proj(vec)
            elif name in SOURCES:
                vec = self.seq_readout(low[name], valid)
                raw = proj(vec)
            else:
                prod = low[name[0]]
                for source in name[1:]:
                    prod = prod * low[source]
                if synergy_add and name in synergy_add:
                    # synergy_add is B×d (vector); broadcast over time.
                    add = synergy_add[name]
                    if add.ndim == 2:
                        add = add.unsqueeze(1)
                    prod = prod + add
                fused = self.seq_xattn(low, name, valid, prod)
                vec = self.seq_readout(fused, valid)
                raw = proj(vec)
            scale = 2.0 * torch.sigmoid(gate(raw))
            pieces.append(scale * l2_normalize(raw))
        return pieces, torch.cat(pieces, dim=-1), packed
