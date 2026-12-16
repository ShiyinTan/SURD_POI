"""Sequence-preserving multi-source synergy (t434u). Default path stays off.

When synergy_seq_mode is on:
  X_s = B×N×d_enc  →  low_s = B×N×d_int
  multi blocks: cross-attn (Q = first letter source; KV = others)
  residual to elementwise prod keeps init ≈ SOTA prod
  then SequenceReadout → B×width per block
  optional SURD soft gates over the 16 trajectory blocks
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks import (
    BLOCK_NAMES,
    EPS,
    MULTIS,
    SOURCES,
    l2_normalize,
    last_valid_index,
)


def truncate_last_k(states: dict[str, torch.Tensor], valid: torch.Tensor, max_len: int):
    """Keep each row's last `max_len` valid steps (most recent check-ins).

    `collate_prefixes` right-pads histories (valid is left-aligned). A shared
    `[:, -k:]` crop on that layout drops short rows to all-False when the batch
    width exceeds `max_len`, which then crashes `last_valid_index`.
    """
    if max_len is None or int(max_len) <= 0:
        return states, valid
    length = valid.shape[1]
    k = min(int(max_len), length)
    if k >= length:
        return states, valid

    batch = valid.shape[0]
    device = valid.device
    lengths = valid.sum(dim=1)
    take = lengths.clamp(max=k)
    starts = (lengths - take).clamp_min(0)
    offsets = torch.arange(k, device=device).unsqueeze(0).expand(batch, -1)
    new_valid = offsets < take.unsqueeze(1)
    idx = (starts.unsqueeze(1) + offsets).clamp(0, length - 1)

    out = {}
    for name, tensor in states.items():
        gathered = tensor.gather(1, idx.unsqueeze(-1).expand(-1, -1, tensor.size(-1)))
        out[name] = gathered * new_valid.unsqueeze(-1).to(dtype=tensor.dtype)
    return out, new_valid


class SequenceReadout(nn.Module):
    """Pool B×N×d → B×d. Mirrors SourceEncoder readout modes."""

    def __init__(self, d_model: int, mode: str = "last", readout_k: int = 8):
        super().__init__()
        self.mode = str(mode or "last").lower()
        self.readout_k = max(1, int(readout_k))
        needs_attn = self.mode in {
            "attn",
            "attention",
            "multi",
            "lma",
            "last_mean_attn",
            "lastk_attn",
            "recent_attn",
        }
        self.score = nn.Linear(d_model, 1) if needs_attn else None
        if self.mode in {"multi", "lma", "last_mean_attn"}:
            self.fuse = nn.Linear(3 * d_model, d_model)
            nn.init.zeros_(self.fuse.bias)
            with torch.no_grad():
                self.fuse.weight.zero_()
                self.fuse.weight[:, :d_model].copy_(torch.eye(d_model))
        else:
            self.fuse = None

    def _mean(self, states, mask):
        w = mask.unsqueeze(-1).to(dtype=states.dtype)
        return (states * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def _attn(self, states, valid, score_mask=None):
        scores = self.score(states).squeeze(-1)
        invalid = ~valid
        if score_mask is not None:
            invalid = invalid | (~score_mask)
        scores = scores.masked_fill(invalid, float("-inf"))
        blocked = torch.isinf(scores).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(blocked, 0.0)
        return (weights.unsqueeze(-1) * states).sum(dim=1)

    def _lastk_mask(self, valid, last, k):
        length = valid.shape[1]
        pos = torch.arange(length, device=valid.device).unsqueeze(0)
        start = (last - (k - 1)).clamp_min(0).unsqueeze(1)
        return valid & (pos >= start) & (pos <= last.unsqueeze(1))

    def forward(self, states, valid):
        rows = torch.arange(states.shape[0], device=states.device)
        last = last_valid_index(valid)
        last_vec = states[rows, last]
        mode = self.mode
        if mode in {"", "last", "last_valid", "none", "off", "false"}:
            return last_vec
        if mode in {"mean", "avg", "average"}:
            return self._mean(states, valid)
        if mode in {"attn", "attention"}:
            return self._attn(states, valid)
        if mode in {"lastk_mean", "recent_mean"}:
            return self._mean(states, self._lastk_mask(valid, last, self.readout_k))
        if mode in {"lastk_attn", "recent_attn"}:
            return self._attn(states, valid, score_mask=self._lastk_mask(valid, last, self.readout_k))
        if mode in {"multi", "lma", "last_mean_attn"}:
            return self.fuse(
                torch.cat(
                    [last_vec, self._mean(states, valid), self._attn(states, valid)],
                    dim=-1,
                )
            )
        raise ValueError(f"unknown sequence readout mode: {mode!r}")


def resolve_q_source(block_name: str, q_mode: str = "first") -> str:
    """Pick Q source letter for a multi-source block name."""
    mode = str(q_mode or "first").lower()
    if mode in {"prefer_p", "fixed_p", "p_first"}:
        if "P" in block_name:
            return "P"
        return block_name[0]
    # default: first letter of the block name
    return block_name[0]


class SeqSynergyCrossAttn(nn.Module):
    """Cross-attn over time: Q = chosen source; KV = remaining sources.

    Modes:
      - mix_prod (default): zero-init Out + residual to prod (SOTA-safe).
      - pure: return Out(attn) only; Out uses normal Linear init (t441u).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 2,
        kv_mode: str = "sum",
        causal: bool = True,
        use_type_emb: bool = True,
        mix_prod: bool = True,
        prod_gate_init: float = -8.0,
        pure: bool = False,
        q_mode: str = "first",
        post_ffn: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d = int(d_model)
        self.n_heads = max(1, int(n_heads))
        if self.d % self.n_heads != 0:
            self.n_heads = 1
        self.head_dim = self.d // self.n_heads
        self.kv_mode = str(kv_mode or "sum").lower()
        self.causal = bool(causal)
        self.pure = bool(pure)
        self.mix_prod = bool(mix_prod) and not self.pure
        self.q_mode = str(q_mode or "first").lower()
        self.xq = nn.Linear(self.d, self.d)
        self.xk = nn.Linear(self.d, self.d)
        self.xv = nn.Linear(self.d, self.d)
        self.out = nn.Linear(self.d, self.d)
        if not self.pure:
            # Legacy SOTA-safe path: zero Out so residual starts as pure prod.
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        # else: keep default Linear init for pure cross-attn.
        drop_p = float(dropout or 0.0)
        self.drop = nn.Dropout(drop_p) if drop_p > 0.0 else None
        if use_type_emb:
            self.type_emb = nn.Embedding(len(SOURCES), self.d)
            nn.init.zeros_(self.type_emb.weight)
        else:
            self.type_emb = None
        if self.mix_prod:
            self.prod_gate = nn.Parameter(torch.tensor(float(prod_gate_init)))
        else:
            self.prod_gate = None
        self.post_ffn = bool(post_ffn)
        if self.post_ffn:
            self.norm1 = nn.LayerNorm(self.d)
            self.norm2 = nn.LayerNorm(self.d)
            self.ff = nn.Sequential(
                nn.Linear(self.d, self.d * 4),
                nn.ReLU(),
                nn.Linear(self.d * 4, self.d),
            )
        else:
            self.norm1 = self.norm2 = self.ff = None

    def _add_type(self, x, source: str):
        if self.type_emb is None:
            return x
        idx = SOURCES.index(source)
        return x + self.type_emb.weight[idx].view(1, 1, -1)

    def forward(self, low: dict[str, torch.Tensor], block_name: str, valid: torch.Tensor, prod: torch.Tensor):
        # low[s], prod: B×N×d.
        q_name = resolve_q_source(block_name, self.q_mode)
        # Keep original block letter order for KV; drop the chosen Q source once.
        kv_names = [s for s in block_name if s != q_name]
        if not kv_names:
            return prod if not self.pure else low[q_name]
        batch, length, _ = prod.shape
        q = self.xq(self._add_type(low[q_name], q_name))
        if self.kv_mode in {"sum", "add"}:
            key = None
            value = None
            for name in kv_names:
                typed = self._add_type(low[name], name)
                k_i = self.xk(typed)
                v_i = self.xv(typed)
                key = k_i if key is None else key + k_i
                value = v_i if value is None else value + v_i
            key_len = length
            key_padding = ~valid
        elif self.kv_mode in {"concat", "cat"}:
            keys = [self.xk(self._add_type(low[name], name)) for name in kv_names]
            values = [self.xv(self._add_type(low[name], name)) for name in kv_names]
            key = torch.cat(keys, dim=1)
            value = torch.cat(values, dim=1)
            key_len = key.shape[1]
            key_padding = (~valid).repeat(1, len(kv_names))
        else:
            raise ValueError(f"unknown synergy_seq_kv_mode: {self.kv_mode}")

        qh = q.view(batch, length, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        kh = key.view(batch, key_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        vh = value.view(batch, key_len, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(key_padding.view(batch, 1, 1, key_len), float("-inf"))
        if self.causal and self.kv_mode in {"sum", "add"}:
            causal = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=scores.device),
                diagonal=1,
            )
            scores = scores.masked_fill(causal.view(1, 1, length, length), float("-inf"))
        elif self.causal and self.kv_mode in {"concat", "cat"}:
            pos_q = torch.arange(length, device=scores.device).view(1, 1, length, 1)
            pos_k = torch.arange(length, device=scores.device).view(1, 1, 1, length)
            future = (pos_k > pos_q).repeat(1, 1, 1, len(kv_names))
            scores = scores.masked_fill(future, float("-inf"))
        blocked = torch.isinf(scores).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(blocked, 0.0)
        weights = torch.softmax(scores, dim=-1).masked_fill(blocked, 0.0)
        ctx = torch.matmul(weights, vh).permute(0, 2, 1, 3).contiguous().view(batch, length, self.d)
        attn_out = self.out(ctx)
        if self.drop is not None:
            attn_out = self.drop(attn_out)
        if self.post_ffn:
            # Sub-Transformer: LN → attn residual is already in attn_out; add FFN residual on Q stream.
            # Use Q source as residual stream for pure; prod stream for mix path.
            stream = low[q_name] if self.pure else prod
            h = self.norm1(stream + attn_out)
            ff = self.ff(h)
            if self.drop is not None:
                ff = self.drop(ff)
            attn_out = self.norm2(h + ff)
        if self.pure:
            return attn_out
        # Legacy: residual to prod (optionally gated).
        if self.prod_gate is None:
            return prod + attn_out
        mix = torch.sigmoid(self.prod_gate)
        return (1.0 - mix) * prod + mix * (prod + attn_out)


class SurdBlockGate(nn.Module):
    """Soft gates over the 16 trajectory blocks (base+4 singles+11 multis)."""

    def __init__(
        self,
        widths,
        mode: str = "none",
        temperature: float = 1.0,
        topk: int = 0,
        use_sparsemax: bool = False,
        base_width: int = 12,
    ):
        super().__init__()
        self.widths = tuple(int(w) for w in widths)
        self.mode = str(mode or "none").lower()
        self.temperature = max(float(temperature), 1e-4)
        self.topk = max(0, int(topk))
        self.use_sparsemax = bool(use_sparsemax)
        self.n_blocks = len(self.widths)
        if self.mode in {"learnable", "learned"}:
            self.logits = nn.Parameter(torch.zeros(self.n_blocks))
        else:
            self.logits = None
        if self.mode in {"pred_surd", "predicted", "surd_pred"}:
            # Maps unit base → 11 redundant shares (same role as PriorDecoder).
            self.redundancy = nn.Linear(int(base_width), len(MULTIS))
        else:
            self.redundancy = None
        self.register_buffer("_teacher_mean", torch.zeros(4 + 2 * len(MULTIS)), persistent=False)

    def set_teacher_mean(self, row: torch.Tensor) -> None:
        if row.numel() != self._teacher_mean.numel():
            raise ValueError("teacher mean width mismatch")
        self._teacher_mean.copy_(row.detach().float().reshape(-1))

    def _normalize(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: B×16 or 16
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        logits = logits / self.temperature
        if self.use_sparsemax:
            # Euclidean projection onto simplex (Martins & Astudillo).
            z = logits
            z_sorted, _ = torch.sort(z, dim=-1, descending=True)
            cssv = torch.cumsum(z_sorted, dim=-1) - 1
            ind = torch.arange(1, z.shape[-1] + 1, device=z.device, dtype=z.dtype)
            cond = z_sorted - cssv / ind > 0
            rho = cond.sum(dim=-1, keepdim=True).clamp_min(1)
            theta = cssv.gather(1, (rho.long() - 1)).view(-1, 1) / rho
            return torch.clamp(z - theta, min=0.0)
        weights = torch.softmax(logits, dim=-1)
        if self.topk and self.topk < weights.shape[-1]:
            vals, idx = torch.topk(weights, self.topk, dim=-1)
            mask = torch.zeros_like(weights).scatter_(-1, idx, 1.0)
            weights = weights * mask
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(EPS)
        return weights

    def _pred_logits(self, pieces: list[torch.Tensor]) -> torch.Tensor:
        # Build 16 gates from trajectory shares + redundancy head (per-sample).
        norms = torch.stack([p.norm(dim=-1) for p in pieces], dim=-1) + EPS
        shares = norms / norms.sum(dim=-1, keepdim=True)
        base = l2_normalize(pieces[0])
        redundant = torch.softmax(self.redundancy(base), dim=-1)
        # columns → gates: base, U≈singles, multi≈R+S proxy from shares*redundant + multi shares
        u = shares[:, 1:5]
        multi = shares[:, 5:] + shares[:, :1] * redundant
        # Use log-prob as logits so softmax recovers soft shares.
        gates = torch.cat([shares[:, :1], u, multi], dim=-1).clamp_min(EPS)
        return gates.log()

    def forward(
        self,
        pieces: list[torch.Tensor],
        teacher_rows: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        mode = self.mode
        if mode in {"", "none", "off", "false"}:
            return pieces
        if mode in {"learnable", "learned"}:
            weights = self._normalize(self.logits)
            if weights.shape[0] == 1:
                weights = weights.expand(pieces[0].shape[0], -1)
        elif mode in {"pred_surd", "predicted", "surd_pred"}:
            weights = self._normalize(self._pred_logits(pieces))
        elif mode in {"teacher_global", "teacher", "surd_teacher"}:
            row = self._teacher_mean
            if float(row.abs().sum()) <= 0:
                # Fallback: uniform until attach_surd_prior fills the buffer.
                weights = self._normalize(torch.zeros(pieces[0].shape[0], self.n_blocks, device=pieces[0].device))
            else:
                from src.model.surd_inject import teacher_row_to_block_gates

                gates = teacher_row_to_block_gates(row).clamp_min(EPS)
                weights = self._normalize(gates.log()).expand(pieces[0].shape[0], -1)
        elif mode in {"teacher_hist", "hist_teacher", "surd_hist"}:
            # Per-sample gates from mean history-POI teacher (passed in); never uses label y.
            if teacher_rows is None or teacher_rows.numel() == 0:
                weights = self._normalize(
                    torch.zeros(pieces[0].shape[0], self.n_blocks, device=pieces[0].device)
                )
            else:
                from src.model.surd_inject import teacher_row_to_block_gates

                gates = teacher_row_to_block_gates(teacher_rows).clamp_min(EPS)
                weights = self._normalize(gates.log())
        else:
            raise ValueError(f"unknown surd_block_gate_mode: {mode}")
        # Rescale so mean gate ≈ 1 keeps logit scale comparable.
        weights = weights * float(self.n_blocks)
        return [pieces[i] * weights[:, i].unsqueeze(-1) for i in range(self.n_blocks)]


def seq_synergy_enabled(cfg) -> bool:
    mode = str((cfg or {}).get("synergy_seq_mode", "off") or "off").lower()
    return mode not in {"", "off", "none", "false", "0"}
