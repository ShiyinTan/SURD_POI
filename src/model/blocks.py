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
    """Four separate encoders. Position ids are shared; weights are not."""

    def __init__(self, n_poi, n_category, d_model, n_layers, n_heads, d_ff, max_history, dropout=0.0):
        super().__init__()
        self.max_history = max_history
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

    def forward(self, batch, return_states=False, token_deltas=None):
        length = batch.poi.shape[1]
        if length > self.max_history:
            raise ValueError(f"prefix length {length} exceeds max_history {self.max_history}")
        pos = self.position(torch.arange(length, device=batch.poi.device)).unsqueeze(0)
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
        # True = ignore. Right-padding, so the last valid step is the readout.
        padding = ~batch.valid
        last = last_valid_index(batch.valid)
        hidden = {}
        full = {}
        rows = torch.arange(batch.poi.shape[0], device=batch.poi.device)
        for name in SOURCES:
            states = self.encoders[name](tokens[name], padding)
            hidden[name] = states[rows, last]
            if return_states:
                full[name] = states
        if return_states:
            return hidden, full
        return hidden


class InteractionBlocks(nn.Module):
    """16 gated trajectory blocks. Returns their concatenation and H* = [h_P; h_C; h_T; h_L]."""

    def __init__(self, encoder_dim, interaction_dim, widths):
        super().__init__()
        self.widths = tuple(widths)
        self.names = BLOCK_NAMES
        if len(self.widths) != len(self.names):
            raise ValueError("width count does not match block names")
        self.to_interaction = nn.ModuleDict(
            {name: nn.Linear(encoder_dim, interaction_dim) for name in SOURCES}
        )
        self.proj = nn.ModuleList()
        self.gate = nn.ModuleList()
        history_dim = encoder_dim * len(SOURCES)
        for name, width in zip(self.names, self.widths):
            in_dim = history_dim if name == "base" else interaction_dim
            self.proj.append(nn.Linear(in_dim, width))
            gate = nn.Linear(width, 1)
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
            self.gate.append(gate)

    def forward(self, hidden, synergy_add=None):
        packed = torch.cat([hidden[name] for name in SOURCES], dim=-1)
        low = {name: torch.tanh(self.to_interaction[name](hidden[name])) for name in SOURCES}
        pieces = []
        for name, proj, gate in zip(self.names, self.proj, self.gate):
            if name == "base":
                raw = proj(packed)
            else:
                raw = low[name[0]]
                for source in name[1:]:
                    raw = raw * low[source]
                if synergy_add and name in synergy_add:
                    raw = raw + synergy_add[name]
                raw = proj(raw)
            scale = 2.0 * torch.sigmoid(gate(raw))
            pieces.append(scale * l2_normalize(raw))
        return torch.cat(pieces, dim=-1), packed
