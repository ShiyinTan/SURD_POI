"""Equivalent packed forward pass for the existing pure/sum/mean XAttn-PPT blocks."""

import torch
import torch.nn.functional as F
from src.model.blocks import MULTIS, SOURCES, l2_normalize
from src.model.seq_synergy import resolve_q_source


def supports_packed(blocks):
    attn = blocks.seq_xattn
    return (
        attn is not None
        and attn.pure
        and attn.kv_mode in ("sum", "add")
        and attn.drop is None
        and not attn.post_ffn
        and attn.causal
        and blocks.seq_readout.mode in ("mean", "avg", "average")
        and len(set(blocks.widths)) == 1
    )


def packed_blocks(blocks, states, valid, packed):
    """11 temporal cross attentions as independent heads. No parameters are shared anew."""
    attn = blocks.seq_xattn
    b, t = valid.shape
    h, d = attn.n_heads, attn.head_dim
    seq = torch.stack([states[s] for s in SOURCES], 1)
    mask = valid[:, None, :, None].to(seq.dtype)
    weights = mask / mask.sum(2, keepdim=True).clamp_min(1)
    base = (seq * weights).sum(2).flatten(1)
    first = blocks.proj[0](base)
    proj = blocks.to_interaction
    low = torch.stack([proj[s](states[s]) for s in SOURCES], 1).tanh()
    typed = low if attn.type_emb is None else low + attn.type_emb.weight[None, :, None, :]
    # Apply each projection once per source, including bias, before summing sources.
    q_src = attn.xq(typed).unbind(1)
    kv_src = torch.cat([attn.xk(typed), attn.xv(typed)], -1).unbind(1)
    qs, kvs, sources = [], [], []
    for name in MULTIS:
        q_name = resolve_q_source(name, attn.q_mode)
        sources.append(SOURCES.index(q_name))
        qs.append(q_src[sources[-1]])
        rest = [kv_src[SOURCES.index(s)] for s in name if s != q_name]
        total = rest[0]
        for term in rest[1:]:
            total = total + term
        kvs.append(total)

    def heads(x):
        return x.reshape(b, len(MULTIS), t, h, d).transpose(2, 3).reshape(b, -1, t, d)

    q = heads(torch.stack(qs, 1))
    k, v = torch.stack(kvs, 1).chunk(2, -1)
    visible = torch.ones(t, t, dtype=torch.bool, device=q.device).tril() & valid[:, None, None, :]
    kh = heads(k)
    ctx = F.scaled_dot_product_attention(q, kh, heads(v), attn_mask=visible)
    ctx = attn.gated_context(q, kh, ctx)
    ctx = ctx.reshape(b, len(MULTIS), h, t, d).transpose(2, 3).flatten(3)
    # Mean pooling commutes with the last affine transform on nonempty rows.
    multi = attn.out((ctx * weights).sum(2))
    single = (low * weights).sum(2)
    if attn.query_residual:
        multi = multi + single[:, sources]
    combined = torch.cat([single, multi], 1)
    w = torch.stack([p.weight for p in blocks.proj[1:]])
    bias = torch.stack([p.bias for p in blocks.proj[1:]])
    raw = torch.bmm(combined.transpose(0, 1), w.transpose(1, 2)).transpose(0, 1) + bias
    raw = torch.cat([first[:, None], raw], 1)
    gate_w = torch.cat([g.weight for g in blocks.gate], 0)
    gate_b = torch.cat([g.bias for g in blocks.gate], 0)
    scale = 2 * torch.sigmoid((raw * gate_w).sum(2) + gate_b)
    pieces = l2_normalize(raw) * scale.unsqueeze(2)
    return list(pieces.unbind(1)), pieces.flatten(1), packed


def gate_vectors(x, omega, widths, user_dim):
    """Apply per-block gates to vectors, preserving the untied user coordinates."""
    if omega is None:
        return x
    hist, user = x.split((sum(widths), user_dim), dim=-1)
    if len(set(widths)) == 1:
        hist = (hist.unflatten(-1, (len(widths), widths[0])) * omega.unsqueeze(-1)).flatten(-2)
    else:
        hist = torch.cat(
            [part * omega[..., i : i + 1] for i, part in enumerate(hist.split(widths, -1))], -1
        )
    return torch.cat((hist, user), dim=-1)


def fused_logits(query, weight, bias, widths, user_dim, omega_sample=None, omega_cand=None):
    return F.linear(
        gate_vectors(query, omega_sample, widths, user_dim),
        gate_vectors(weight, omega_cand, widths, user_dim),
        bias,
    )
