#!/usr/bin/env python3
"""Beijing climb autogen: structural overlays on Top-K Acc@1 bases (seed=0).

Policy (2026-12-11 structural wave):
  - Deduplicate Top-10 seed=0 settings into distinct base configs.
  - Each candidate = one base + one structural change (defaults off globally).
  - Hyperparam probes capped at <10% of autogen budget.
  - No multi-seed / seed-scan waves.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / "beijing"
RESULTS = ROOT / "results" / "beijing"
CLIMB = RESULTS / "climb_history.csv"
CLIMB_XATTN = RESULTS / "climb_history_xattn.csv"
SCHED = ROOT / "results" / "scheduler" / "beijing"
DESIGN_INTENTS = SCHED / "design_intents.csv"
DESIGN_GAPS = SCHED / "design_gaps.md"
DESIGN_INTENT_COLUMNS = ("timestamp", "setting", "family", "intent")
STHGCN = (0.453, 0.640, 0.552)

DEFAULT_LEAD = {
    "train": "bjt-knn-distancekm-7p0",
    "causal_all": "tt-l015-b96-ig-catcat-l01-causal-all-unified",
}
FALLBACK_TRAIN_LEAD = "bjt-1p0em5-lr-0p0028"
TOP_BASES_N = 10

# Pure hyper knobs — minority budget only.
HYPER_KNOBS = [
    ("lr", ["0.0020", "0.0028", "0.0035"]),
    ("lambda_surd", ["0.06", "0.08", "0.10"]),
    ("batch_size", ["64", "96"]),
    ("dropout", ["0.05", "0.10"]),
    ("weight_decay", ["1.0e-5", "5.0e-5"]),
]

# Keys ignored when fingerprinting "same base structure".
_HYPER_FP_KEYS = {
    "lr",
    "lambda_surd",
    "batch_size",
    "dropout",
    "weight_decay",
    "early_stop_patience",
    "epochs",
    "seed",
    "notes",
}

# Structural recipes by family. Tags use -v2 so finished v1 overlays are not skipped.
STRUCTURAL_FAMILIES: dict[str, list[tuple[str, dict[str, str]]]] = {
    "对比学习": [
        ("cl-infonce-v2", {"contrastive_weight": "0.05", "traj_aug": "mask", "traj_aug_p": "0.15"}),
        ("cl-infonce-crop-v2", {"contrastive_weight": "0.08", "traj_aug": "crop", "traj_aug_p": "0.2"}),
        ("cl-infonce-reord-v2", {"contrastive_weight": "0.05", "traj_aug": "reorder"}),
        ("cl-temp05-v2", {"contrastive_weight": "0.05", "contrastive_temp": "0.05", "traj_aug": "mask"}),
        # t405u priority wave (fresh names so finished v2 do not block enqueue)
        ("cl-infonce-v3", {"contrastive_weight": "0.06", "traj_aug": "mask", "traj_aug_p": "0.12"}),
        ("cl-infonce-drop-v3", {"contrastive_weight": "0.08", "traj_aug": "dropout", "traj_aug_p": "0.15"}),
        ("cl-temp02-v3", {"contrastive_weight": "0.1", "contrastive_temp": "0.2", "traj_aug": "crop", "traj_aug_p": "0.15"}),
        ("cl-w015-v3", {"contrastive_weight": "0.15", "traj_aug": "mask", "traj_aug_p": "0.1"}),
        ("cl-crop-temp-v3", {"contrastive_weight": "0.07", "contrastive_temp": "0.07", "traj_aug": "crop", "traj_aug_p": "0.25"}),
    ],
    "数据增强": [
        ("aug-mask-v2", {"traj_aug": "mask", "traj_aug_p": "0.15"}),
        ("aug-crop-v2", {"traj_aug": "crop", "traj_aug_p": "0.2"}),
        ("aug-reorder-v2", {"traj_aug": "reorder", "traj_aug_p": "0.0"}),
        ("aug-dropout-v2", {"traj_aug": "dropout", "traj_aug_p": "0.15"}),
        ("aug-mask-v3", {"traj_aug": "mask", "traj_aug_p": "0.25"}),
        ("aug-crop-v3", {"traj_aug": "crop", "traj_aug_p": "0.3"}),
        ("aug-dropout-v3", {"traj_aug": "dropout", "traj_aug_p": "0.25"}),
        ("aug-reorder-v3", {"traj_aug": "reorder", "traj_aug_p": "0.0"}),
        ("aug-mask-light-v3", {"traj_aug": "mask", "traj_aug_p": "0.08"}),
    ],
    "蒸馏/EMA/SWA": [
        ("ema-v2", {"use_ema": "true", "ema_decay": "0.999"}),
        ("swa-v2", {"use_swa": "true", "swa_start_frac": "0.7"}),
        ("ema-swa-v2", {"use_ema": "true", "ema_decay": "0.995", "use_swa": "true", "swa_start_frac": "0.75"}),
        ("ema-decay99-v2", {"use_ema": "true", "ema_decay": "0.99"}),
        ("ema-v3", {"use_ema": "true", "ema_decay": "0.9995"}),
        ("swa-early-v3", {"use_swa": "true", "swa_start_frac": "0.5"}),
        ("ema-swa-v3", {"use_ema": "true", "ema_decay": "0.998", "use_swa": "true", "swa_start_frac": "0.6"}),
        ("ema-decay98-v3", {"use_ema": "true", "ema_decay": "0.98"}),
        ("swa-late-v3", {"use_swa": "true", "swa_start_frac": "0.85"}),
    ],
    "标签平滑/采样": [
        ("lsmooth-05-v2", {"label_smoothing": "0.05"}),
        ("lsmooth-10-v2", {"label_smoothing": "0.1"}),
        ("hardneg-16-v2", {"hard_neg_weight": "0.05", "hard_neg_k": "16"}),
        ("hardneg-32-v2", {"hard_neg_weight": "0.1", "hard_neg_k": "32"}),
        ("logit-temp08-v2", {"logit_temp": "0.8"}),
        ("logit-temp12-v2", {"logit_temp": "1.2"}),
    ],
    "多任务辅助头": [
        ("mtask-cat-v2", {"aux_cat_weight": "0.05"}),
        ("mtask-loc-v2", {"aux_loc_weight": "0.05", "aux_loc_bins": "256"}),
        ("mtask-time-v2", {"aux_time_weight": "0.05"}),
        ("mtask-cat-time-v2", {"aux_cat_weight": "0.05", "aux_time_weight": "0.03"}),
    ],
    "图结构": [
        ("graph-mh-hops3-v2", {"use_multihop_norm": "true", "multihop_norm_hops": "3", "multihop_norm_gamma": "0.4"}),
        ("graph-ugraph-v2", {"use_user_graph_embed": "true"}),
        ("graph-collab-v2", {"use_collab": "true"}),
        ("graph-ppr-v2", {"use_ppr": "true"}),
        ("graph-edgedrop-v2", {"graph_edge_dropout": "0.1", "use_embed_poi_transition": "true"}),
        ("graph-knn-v2", {"use_knn": "true"}),
        ("graph-trans-decay-v2", {"use_transition": "true", "use_transition_decay": "true"}),
    ],
    "信息注入/融合": [
        ("fuse-poitrans-v2", {"use_embed_poi_transition": "true"}),
        ("fuse-pc-syn-v2", {"use_embed_poi_cat_synergy": "true"}),
        ("fuse-pl-syn-v2", {"use_embed_poi_loc_synergy": "true"}),
        ("fuse-all-trans-v2", {
            "use_embed_poi_transition": "true",
            "use_embed_cat_transition": "true",
            "use_embed_loc_transition": "true",
        }),
        ("sig-session-v2", {"use_session": "true"}),
        ("sig-transition-v2", {"use_transition": "true"}),
        ("sig-timepop-v2", {"use_time_popularity": "true", "use_popularity": "false"}),
        ("sig-catwalk-v2", {"use_cat_walk": "true"}),
        ("fusion-gate-v2", {"fusion_mode": "gate"}),
        ("fusion-residual-v2", {"fusion_mode": "residual"}),
        ("fusion-film-v2", {"fusion_mode": "film"}),
    ],
    "编码器结构": [
        ("arch-layers3-v2", {"encoder_layers": "3"}),
        ("arch-layers4-v2", {"encoder_layers": "4"}),
        ("arch-heads8-v2", {"attention_heads": "8"}),
        ("arch-ffn192-v2", {"ffn_dim": "192"}),
        ("arch-ffn256-v2", {"ffn_dim": "256"}),
        ("arch-edim64-v2", {"encoder_dim": "64", "attention_heads": "4"}),
        ("arch-hist40-v2", {"max_history": "40"}),
        ("arch-user-gnn-v2", {"user_mode": "gnn", "user_gnn_hops": "2"}),
    ],
}

STRUCTURAL_RECIPES: list[tuple[str, dict[str, str]]] = [
    item for recipes in STRUCTURAL_FAMILIES.values() for item in recipes
]

# Back-compat alias used by older callers.
METHOD_RECIPES = STRUCTURAL_RECIPES

HYPER_BUDGET_FRAC = 0.08
_BOOL_TRUE = {"true", "True", "yes", "1"}
# t405u: contrastive / aug / EMA-SWA ahead of legacy graph/fuse/arch families.
# t411u: signal-fusion structural overlays jump the queue ahead of other families.
SIGNAL_FUSION_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("sigfuse-querygate-v1", {"signal_fusion_mode": "query_gate", "signal_gate_temp": "1.0"}),
    ("sigfuse-querymoe-v1", {"signal_fusion_mode": "query_moe", "signal_moe_top_k": "2", "signal_gate_temp": "0.7"}),
    ("sigfuse-bilinear-v1", {"use_signal_bilinear": "true"}),
    ("sigfuse-queryscale-v1", {"use_signal_query_scale": "true"}),
    ("sigfuse-featnorm-v1", {"use_signal_feature_norm": "true"}),
    ("sigfuse-gate-bilinear-v1", {
        "signal_fusion_mode": "query_gate",
        "use_signal_bilinear": "true",
        "use_signal_feature_norm": "true",
    }),
    ("sigfuse-temp08-v1", {"signal_extra_temp": "0.8"}),
    ("sigfuse-film-v1", {"use_signal_film": "true"}),
    ("sigfuse-softplus-v1", {"signal_feature_transform": "softplus"}),
    ("sigfuse-log1p-v1", {"signal_feature_transform": "log1p"}),
    ("sigfuse-pertemp-v1", {"use_signal_per_temp": "true"}),
    ("sigfuse-fullsm-bilinear-v1", {
        "signal_fusion_mode": "full_softmax",
        "use_signal_bilinear": "true",
    }),
]
# t417u: soft top-k / soft radius — queue head over other structural families.
SOFT_TOPK_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("softknn-sm-v1", {"use_soft_knn": "true", "soft_knn_mode": "softmax", "soft_knn_temp": "1.0"}),
    ("softknn-sm-t2-v1", {"use_soft_knn": "true", "soft_knn_mode": "softmax", "soft_knn_temp": "2.0"}),
    ("softknn-sig-v1", {
        "use_soft_knn": "true",
        "soft_knn_mode": "sigmoid",
        "soft_knn_tau": "7.0",
        "soft_knn_temp": "1.0",
    }),
    ("softknn-learn-v1", {
        "use_soft_knn": "true",
        "soft_knn_mode": "softmax",
        "use_learnable_soft_knn": "true",
    }),
    ("softdist-gauss-v1", {"distance_kernel_mode": "gaussian"}),
    ("softdist-sig-v1", {
        "distance_kernel_mode": "sigmoid",
        "distance_sigmoid_tau": "7.0",
        "distance_sigmoid_temp": "1.0",
    }),
    ("softdist-learn-v1", {"use_learnable_distance_temp": "true"}),
    ("softembed-v1", {"use_soft_embed_topk": "true", "soft_embed_temp": "1.0", "use_embed_poi_transition": "true"}),
    ("softugraph-v1", {
        "use_user_graph_embed": "true",
        "user_mode": "lookup",
        "use_soft_user_graph": "true",
        "soft_user_graph_temp": "1.0",
    }),
    ("softhardneg-v1", {
        "hard_neg_weight": "0.05",
        "use_soft_hard_neg": "true",
        "soft_hard_neg_temp": "1.0",
    }),
    ("softmoe-v1", {
        "signal_fusion_mode": "query_moe",
        "use_soft_signal_moe": "true",
        "signal_gate_temp": "0.7",
    }),
    ("softknn-gauss-v1", {
        "use_soft_knn": "true",
        "soft_knn_mode": "softmax",
        "soft_knn_temp": "1.5",
        "distance_kernel_mode": "gaussian",
    }),
]
# t424u-A: magnitude balance — shrink α / normalize f_k / align Σαf to qWᵀ+b / boost query share.
MAG_BALANCE_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("magbal-zscore-v1", {
        "signal_feature_norm_mode": "zscore",
        "use_signal_feature_norm": "true",
    }),
    ("magbal-rank-v1", {
        "signal_feature_norm_mode": "rank",
        "use_signal_feature_norm": "true",
    }),
    ("magbal-rms-a03-v1", {
        "use_signal_feature_norm": "true",
        "signal_feature_norm_mode": "rms",
        "signal_scale_init": "0.3",
    }),
    ("magbal-a01-v1", {"signal_scale_init": "0.1"}),
    ("magbal-a03-v1", {"signal_scale_init": "0.3"}),
    ("magbal-align-std-v1", {"signal_dot_align_mode": "std_match"}),
    ("magbal-align-ln-v1", {"signal_dot_align_mode": "layernorm"}),
    ("magbal-align-temp-v1", {"signal_dot_align_mode": "temperature"}),
    ("magbal-align-std-a03-v1", {
        "signal_dot_align_mode": "std_match",
        "signal_scale_init": "0.3",
        "use_signal_feature_norm": "true",
        "signal_feature_norm_mode": "zscore",
    }),
    ("magbal-qboost-v1", {
        "query_pre_scale": "2.0",
        "signal_scale_init": "0.3",
    }),
    ("magbal-wstd-v1", {
        "w_init_std": "0.05",
        "use_dot_logit_scale": "true",
        "signal_scale_init": "0.3",
    }),
    ("magbal-qboost-align-v1", {
        "query_pre_scale": "2.0",
        "signal_dot_align_mode": "std_match",
        "signal_scale_init": "0.1",
        "use_dot_logit_scale": "true",
    }),
]

# t424u-B / t425u follow-up: synergy fusion × width axes.
# Axes: (a) triples16 → higher-order block out w=16; (b) interaction_dim=16;
#       (c) both. Crossed with attn/xattn/bilinear/mlp/prod_attn (+ prod controls,
#       prod_attn with strongly negative res_gate ≈ pure prod at start).
def _synergy_width_ov(profile: str, user_dim: int = 32) -> dict[str, str]:
    from src.model.blocks import HISTORY_WIDTH_PROFILES

    key = {
        "triples16": "triples16",
        "uniform16": "uniform16",
        "sota": "sota",
    }.get(profile, profile)
    widths = HISTORY_WIDTH_PROFILES[key]
    return {
        "history_width_profile": key,
        "output_dim": str(int(sum(widths) + int(user_dim))),
    }


def _synergy_axis_ov(axis: str, user_dim: int = 32) -> dict[str, str]:
    """axis: base|t16|idim16|both16."""
    if axis in {"", "base", "none"}:
        return {}
    if axis == "t16":
        return _synergy_width_ov("triples16", user_dim=user_dim)
    if axis == "idim16":
        return {"interaction_dim": "16"}
    if axis == "both16":
        ov = _synergy_width_ov("triples16", user_dim=user_dim)
        ov["interaction_dim"] = "16"
        return ov
    raise ValueError(f"unknown synergy width axis: {axis}")


def _build_synergy_fuse_recipes() -> list[tuple[str, dict[str, str]]]:
    modes = ("attn", "xattn", "bilinear", "mlp", "prod_attn")
    axes = (
        ("", "base"),       # default w / interaction_dim from base
        ("t16", "t16"),     # (a) triples16
        ("idim16", "idim16"),  # (b) interaction_dim=16
        ("both16", "both16"),  # (c) both
    )
    recipes: list[tuple[str, dict[str, str]]] = []
    # Mode × axis cross.
    for mode in modes:
        for axis_key, axis_tag in axes:
            tag = f"synfuse-{mode}-{axis_tag}-v2" if axis_tag != "base" else f"synfuse-{mode}-v2"
            ov: dict[str, str] = {"synergy_fuse_mode": mode}
            ov.update(_synergy_axis_ov(axis_key))
            recipes.append((tag, ov))
    # Width-only prod controls (a/b/c) so width effects are not confounded with fuse mode.
    for axis_key, axis_tag in axes[1:]:
        recipes.append(
            (f"synfuse-prod-{axis_tag}-v2", {
                "synergy_fuse_mode": "prod",
                **_synergy_axis_ov(axis_key),
            })
        )
    # prod_attn with strongly negative res_gate (λ≈0 ≈ pure prod at start).
    for axis_key, axis_tag in axes:
        tag = (
            f"synfuse-prodattn-gateneg-{axis_tag}-v2"
            if axis_tag != "base"
            else "synfuse-prodattn-gateneg-v2"
        )
        ov = {
            "synergy_fuse_mode": "prod_attn",
            "synergy_prod_attn_gate_init": "-8.0",
        }
        ov.update(_synergy_axis_ov(axis_key))
        recipes.append((tag, ov))
    # Keep a couple of v1 aliases for continuity with the first enqueue wave.
    recipes.extend(
        [
            ("synfuse-mix-v1", {"synergy_fuse_mode": "softmax_mix"}),
            ("synfuse-attn-u16-v1", {
                "synergy_fuse_mode": "attn",
                **_synergy_width_ov("uniform16"),
            }),
        ]
    )
    return recipes


SYNERGY_FUSE_RECIPES: list[tuple[str, dict[str, str]]] = _build_synergy_fuse_recipes()

# t430u: SourceEncoder sequence-structure readout (default remains last-valid).
SEQ_READOUT_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("seqread-mean-v1", {"encoder_readout_mode": "mean"}),
    ("seqread-attn-v1", {"encoder_readout_mode": "attn"}),
    ("seqread-multi-v1", {"encoder_readout_mode": "multi"}),
    ("seqread-lastk8-attn-v1", {
        "encoder_readout_mode": "lastk_attn",
        "encoder_readout_k": "8",
    }),
    ("seqread-timegap-pos-v1", {"encoder_time_gap_pos": "true"}),
    ("seqread-attn-timegap-v1", {
        "encoder_readout_mode": "attn",
        "encoder_time_gap_pos": "true",
    }),
    ("seqread-lastk5-mean-v1", {
        "encoder_readout_mode": "lastk_mean",
        "encoder_readout_k": "5",
    }),
    ("seqread-multi-timegap-v1", {
        "encoder_readout_mode": "multi",
        "encoder_time_gap_pos": "true",
    }),
]

# t434u: sequence-preserving multi-source cross-attn + SURD soft gates.
SEQ_SYNERGY_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("seqsyn-xattn-sum-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "synergy_seq_causal": "true",
        "synergy_seq_max_len": "16",
        "encoder_readout_mode": "last",
    }),
    ("seqsyn-xattn-concat-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "concat",
        "synergy_seq_causal": "true",
        "synergy_seq_max_len": "16",
        "encoder_readout_mode": "last",
    }),
    ("seqsyn-xattn-attnread-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "encoder_readout_mode": "attn",
        "synergy_seq_max_len": "16",
    }),
    ("seqsyn-xattn-lastk8-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "encoder_readout_mode": "lastk_mean",
        "encoder_readout_k": "8",
        "synergy_seq_max_len": "16",
    }),
    ("seqsyn-xattn-predsurd-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "surd_block_gate_mode": "pred_surd",
        "surd_block_gate_temp": "1.0",
        "synergy_seq_max_len": "16",
    }),
    ("seqsyn-xattn-learnable-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "surd_block_gate_mode": "learnable",
        "synergy_seq_max_len": "16",
    }),
    ("seqsyn-xattn-n8-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "synergy_seq_max_len": "8",
        "encoder_readout_mode": "last",
    }),
    ("seqsyn-xattn-teacher-v1", {
        "synergy_seq_mode": "xattn",
        "synergy_seq_kv_mode": "sum",
        "surd_block_gate_mode": "teacher_global",
        "synergy_seq_max_len": "16",
    }),
]


# Best magbal from climb_history: magbal-a01-v1 → Acc@1 0.4432 on knn lead
# (only signal_scale_init=0.1; city.yaml default remains 1.0 / OFF for non-xattn).
XATTN_MAGBAL_OVERRIDES: dict[str, str] = {
    "signal_scale_init": "0.1",
}
# t458u: dense SURD MoE (sample+candidate), no top-k / LB / z-loss.
XATTN_SURDMOE_OVERRIDES: dict[str, str] = {
    "surd_moe_mode": "both",
    "surd_moe_temp": "1.0",
    "surd_moe_pool": "mean",
    "surd_moe_hidden": "32",
    "surd_moe_lb_weight": "0.0",
    "surd_moe_zloss_weight": "0.0",
}
# t462u: scale-invariant rank fusion of a⊕s (anti magnitude-swallow).
XATTN_RANKFUSE_OVERRIDES: dict[str, str] = {
    "logit_fuse_mode": "rankfuse",
    "logit_fuse_phi": "rrf",
    "logit_fuse_tau": "1.0",
    "logit_fuse_tau_start": "2.0",
    "logit_fuse_tau_end": "0.5",
    "logit_fuse_tau_anneal_epochs": "30",
    "logit_fuse_rrf_k": "60",
    "logit_fuse_w_a": "1.0",
    "logit_fuse_w_s": "1.0",
    "logit_fuse_w_softmax": "true",
    "logit_fuse_scale_invariant": "true",
    "logit_fuse_hard_eval": "true",
    "logit_fuse_out_temp": "1.0",
    "logit_fuse_residual": "0.0",
    "logit_fuse_chunk": "64",
}


def _pure_xattn_base(
    user_dim: int = 32,
    *,
    with_magbal: bool = True,
    with_surd_moe: bool = False,
    with_rankfuse: bool = False,
) -> dict[str, str]:
    """t441u/t458u/t462u skeleton: mean readout, N=32, pure xattn, uniform16, idim=16.

    Explicit control defaults (also the off-state for overlays):
    sum KV, causal on, heads=2, type emb on, post_ffn off, gate none, drop 0.
    t450u: with_magbal pins magbal-a01 (signal_scale_init=0.1) on xattn bases only.
    t458u: with_surd_moe pins dense sample+cand MoE (city.yaml still none).
    t462u: with_rankfuse pins scale-invariant rankfuse (city.yaml still sum).
    t489u: encoder_layers=1 + ListNet(rec_n_neg=128) pinned on xattn bases
    (city.yaml still encoder_layers=2 / rec_loss_mode=ce).
    """
    from src.model.blocks import UNIFORM16_HISTORY_WIDTHS

    ud = int(user_dim)
    out = {
        "synergy_seq_mode": "xattn",
        "synergy_seq_pure": "true",
        "synergy_seq_mix_prod": "false",
        "synergy_seq_max_len": "32",
        "encoder_layers": "1",
        "encoder_readout_mode": "mean",
        "interaction_dim": "16",
        "history_width_profile": "uniform16",
        "output_dim": str(int(sum(UNIFORM16_HISTORY_WIDTHS) + ud)),
        "synergy_seq_kv_mode": "sum",
        "synergy_seq_causal": "true",
        "synergy_seq_heads": "2",
        "synergy_seq_q_mode": "first",
        "synergy_seq_use_type_emb": "true",
        "synergy_seq_post_ffn": "false",
        "synergy_seq_dropout": "0.0",
        "surd_block_gate_mode": "none",
        "surd_moe_mode": "none",
        "logit_fuse_mode": "sum",
        "rec_loss_mode": "listnet",
        "rec_n_neg": "128",
        "seed": "0",
    }
    if with_magbal:
        out.update(XATTN_MAGBAL_OVERRIDES)
    else:
        # Explicit default (city.yaml) so overlays cannot inherit a stale 0.1.
        out["signal_scale_init"] = "1.0"
    if with_surd_moe:
        out.update(XATTN_SURDMOE_OVERRIDES)
    if with_rankfuse:
        out.update(XATTN_RANKFUSE_OVERRIDES)
    else:
        out["logit_fuse_mode"] = "sum"
    return out


# Canonical control (t489u/base-v2): magbal + SURD MoE + rankfuse + elayers1 + ListNet.
XATTN_PURE_CONTROL = "bjt-xattn-pure-magbal-surdmoe-rankfuse-v2"
# Previous control (t462u): same fusion stack but encoder_layers=2 + full-vocab CE.
XATTN_PURE_CONTROL_V1 = "bjt-xattn-pure-magbal-surdmoe-rankfuse-v1"
# Ablation: previous default without rankfuse.
XATTN_PURE_SURDMOE = "bjt-xattn-pure-magbal-surdmoe-v1"
# Ablations: magbal without SURD MoE; skeleton without magbal (and without MoE).
XATTN_PURE_MAGBAL = "bjt-xattn-pure-magbal-v1"
XATTN_PURE_NOMAGBAL = "bjt-xattn-pure-nomagbal-v1"
# Legacy name kept for history matching / climb_history_xattn filters.
XATTN_PURE_CONTROL_LEGACY = "bjt-xattn-pure-base-v1"
# Base + ablations: keep claimable after transient abort/error history rows.
XATTN_PURE_CONTRASTS = frozenset(
    {
        XATTN_PURE_CONTROL,
        XATTN_PURE_CONTROL_V1,
        XATTN_PURE_SURDMOE,
        XATTN_PURE_MAGBAL,
        XATTN_PURE_NOMAGBAL,
    }
)
# t487u promote: capacity wins that also lift val_ndcg@10 (city.yaml / XATTN_PURE_CONTROL unchanged).
XATTN_PROMOTED_ELAYERS1 = "bjt-m-xattnpuremagbalsurdmoerankfusev1-xov-t479-elayers1-v1"
XATTN_PROMOTED_SLIM = "bjt-m-xattnpuremagbalsurdmoerankfusev1-xov-t479-slim-v1"
XATTN_PROMOTED_BASES: tuple[str, ...] = (XATTN_PROMOTED_ELAYERS1, XATTN_PROMOTED_SLIM)
# Effective loss knobs to stack on promoted bases (seed=0; defaults stay OFF).
XATTN_PROMOTED_LOSS_OVERLAYS: list[tuple[str, dict[str, str], str]] = [
    (
        "loss-bprhard-v1",
        {"rec_loss_mode": "bpr_hard", "rec_n_neg": "32"},
        "t487u promote: BPR-hard on capacity base (Acc@1 tied 0.4659 on rankfuse; check val)",
    ),
    (
        "loss-amsoft-v1",
        {"rec_loss_mode": "am_softmax", "rec_margin": "0.3", "logit_temp": "0.5"},
        "t487u promote: AM-Softmax on capacity base (Acc@1=0.4545 + strong Acc@5 on rankfuse)",
    ),
    (
        "loss-cosface-v1",
        {"rec_loss_mode": "cosface", "rec_margin": "0.35", "logit_temp": "0.5"},
        "t487u promote: CosFace on capacity base",
    ),
    (
        "loss-focal-v1",
        {"rec_loss_mode": "focal", "rec_focal_gamma": "2.0"},
        "t487u promote: focal CE on capacity base",
    ),
    (
        "loss-logitt05-v1",
        {"logit_temp": "0.5"},
        "t487u promote: CE logit_temp=0.5 on capacity base",
    ),
    (
        "loss-cebpr05-v1",
        {"rec_loss_mode": "ce_bpr", "rec_mix_alpha": "0.5", "rec_n_neg": "64"},
        "t487u promote: CE+λBPR λ=0.5 (best Acc@5 among ctrl-tied losses)",
    ),
    (
        "loss-listnet-v1",
        {"rec_loss_mode": "listnet", "rec_n_neg": "128"},
        "t487u promote: ListNet/sampled-softmax on capacity base",
    ),
]


def _xattn_strategy_overlays() -> list[tuple[str, dict[str, str], str, str]]:
    """Single-variable / small-combo overlays on the pure-xattn control.

    Each item: (tag, overrides, family, design_intent).
    Prefer structure; CL / aug / EMA / magbal / softtopk / logit / multitask follow.
    """
    out: list[tuple[str, dict[str, str], str, str]] = []
    # --- t489u: structure-first climbs on base-v2 (elayers1+listnet already in control) ---
    out.append(
        (
            "xov-t489-postffn-v1",
            {"synergy_seq_post_ffn": "true"},
            "模型结构",
            "t489u: enable post-attn LN+FFN residual on base-v2 (structure > loss retune)",
        )
    )
    out.append(
        (
            "xov-t489-ffn512-v1",
            {"ffn_dim": "512"},
            "模型容量",
            "t489u: SourceEncoder FFN 256→512 on base-v2",
        )
    )
    out.append(
        (
            "xov-t489-gate-learnable-v1",
            {"surd_block_gate_mode": "learnable"},
            "模型结构",
            "t489u: learnable SURD block gate on base-v2 (candidate-side routing)",
        )
    )
    out.append(
        (
            "xov-t489-moe-attnpool-v1",
            {"surd_moe_pool": "attn"},
            "模型结构",
            "t489u: SURD MoE hist pool mean→attn on base-v2",
        )
    )
    out.append(
        (
            "xov-t489-bprhard-v1",
            {"rec_loss_mode": "bpr_hard", "rec_n_neg": "32"},
            "Logits公式",
            "t489u: swap ListNet→BPR-hard on base-v2 (val-aware; Acc@1 grain≈0.011)",
        )
    )
    out.append(
        (
            "xov-t489-amsoft-v1",
            {"rec_loss_mode": "am_softmax", "rec_margin": "0.3", "logit_temp": "0.5"},
            "Logits公式",
            "t489u: swap ListNet→AM-Softmax on base-v2",
        )
    )
    out.append(
        (
            "xov-t489-ema-v1",
            {"use_ema": "true", "ema_decay": "0.999"},
            "训练稳定",
            "t489u: EMA weights on base-v2 (default was OFF)",
        )
    )
    out.append(
        (
            "xov-t489-swa-v1",
            {"use_swa": "true", "swa_start_frac": "0.75"},
            "训练稳定",
            "t489u: SWA on base-v2 (default was OFF)",
        )
    )
    # --- t479u: speed/capacity levers (historical; base-v2 already has encoder_layers=1) ---
    # Base-v2 facts: synergy_seq_max_len=32, encoder_dim=32, encoder_layers=1,
    # interaction_dim=16, listnet, xattn = 1 cross-attn block with post_ffn=false.
    out.append(
        (
            "xov-t479-len16-v1",
            {"synergy_seq_max_len": "16"},
            "序列Synergy",
            "t479u: synergy_seq_max_len 32→16; expect ~4× cheaper xattn scores, measure Acc vs base",
        )
    )
    out.append(
        (
            "xov-t479-edim16-v1",
            {"encoder_dim": "16", "attention_heads": "4"},
            "模型容量",
            "t479u: encoder_dim 32→16 (heads=4 keeps head_dim=4); interaction_dim stays 16; speed vs Acc",
        )
    )
    out.append(
        (
            "xov-t479-idim8-v1",
            {"interaction_dim": "8", "synergy_seq_heads": "2"},
            "模型容量",
            "t479u: interaction_dim/xattn d_e 16→8 (heads=2); history widths stay uniform16; speed vs Acc",
        )
    )
    out.append(
        (
            "xov-t479-elayers1-v1",
            {"encoder_layers": "1"},
            "模型容量",
            "t479u: encoder_layers 2→1 (xattn already 1 block, post_ffn=off; cannot thin xattn further)",
        )
    )
    out.append(
        (
            "xov-t479-slim-v1",
            {
                "synergy_seq_max_len": "16",
                "encoder_dim": "16",
                "attention_heads": "4",
                "encoder_layers": "1",
            },
            "模型容量",
            "t479u combo: len16 + encoder_dim16 + encoder_layers1; stacked speed cut vs Acc retention",
        )
    )
    # --- t487u: rec / rank losses on rankfuse control (defaults stay OFF in city.yaml) ---
    # Keep λ_surd=0.1; do not confuse with logit_fuse rankfuse (fusion, not loss).
    out.append(
        (
            "xov-t487-lsmooth05-v1",
            {"label_smoothing": "0.05"},
            "Logits公式",
            "t487u: full-vocab CE + label_smoothing=0.05; softer targets may help Acc@1",
        )
    )
    out.append(
        (
            "xov-t487-lsmooth10-v1",
            {"label_smoothing": "0.1"},
            "Logits公式",
            "t487u: full-vocab CE + label_smoothing=0.1",
        )
    )
    out.append(
        (
            "xov-t487-focal-v1",
            {"rec_loss_mode": "focal", "rec_focal_gamma": "2.0"},
            "Logits公式",
            "t487u: focal CE γ=2 focuses hard examples vs flat full CE",
        )
    )
    out.append(
        (
            "xov-t487-cosface-v1",
            {"rec_loss_mode": "cosface", "rec_margin": "0.35", "logit_temp": "0.5"},
            "Logits公式",
            "t487u: CosFace-style additive margin m=0.35 on target logit (≠ rankfuse fusion)",
        )
    )
    out.append(
        (
            "xov-t487-amsoft-v1",
            {"rec_loss_mode": "am_softmax", "rec_margin": "0.3", "logit_temp": "0.5"},
            "Logits公式",
            "t487u: AM-Softmax margin m=0.3 on target logit before CE",
        )
    )
    out.append(
        (
            "xov-t487-logitt05-v1",
            {"logit_temp": "0.5"},
            "Logits公式",
            "t487u: CE with logit_temp=0.5 (sharper softmax); still full-vocab CE",
        )
    )
    out.append(
        (
            "xov-t487-bpr-v1",
            {"rec_loss_mode": "bpr", "rec_n_neg": "64"},
            "Logits公式",
            "t487u: sampled BPR (64 uniform negs); pairwise rank vs full CE Acc@1",
        )
    )
    out.append(
        (
            "xov-t487-bprhard-v1",
            {"rec_loss_mode": "bpr_hard", "rec_n_neg": "32"},
            "Logits公式",
            "t487u: BPR vs top-32 hard negatives from current logits",
        )
    )
    out.append(
        (
            "xov-t487-ss-v1",
            {"rec_loss_mode": "sampled_softmax", "rec_n_neg": "128", "logit_temp": "0.5"},
            "Logits公式",
            "t487u: sampled softmax / local CE over pos+128 negs",
        )
    )
    out.append(
        (
            "xov-t487-infonce-v1",
            {"contrastive_weight": "0.2", "contrastive_temp": "0.1"},
            "Logits公式",
            "t487u: CE + in-batch InfoNCE on query encodings (λ_c=0.2); rankfuse fusion unchanged",
        )
    )
    out.append(
        (
            "xov-t487-hinge-v1",
            {"rec_loss_mode": "margin", "rec_n_neg": "64", "rec_margin": "0.5"},
            "Logits公式",
            "t487u: pairwise hinge margin=0.5 / 64 negs",
        )
    )
    out.append(
        (
            "xov-t487-listnet-v1",
            {"rec_loss_mode": "listnet", "rec_n_neg": "128"},
            "Logits公式",
            "t487u: ListNet-style CE on pos+sampled-neg list (sampled softmax)",
        )
    )
    out.append(
        (
            "xov-t487-approxndcg-v1",
            {"rec_loss_mode": "approx_ndcg", "logit_temp": "1.0"},
            "Logits公式",
            "t487u: differentiable approx-NDCG (soft ranks); listwise vs CE Acc@1",
        )
    )
    out.append(
        (
            "xov-t487-approxndcg-v2",
            {"rec_loss_mode": "approx_ndcg", "logit_temp": "1.0"},
            "Logits公式",
            "t487u: approx-NDCG v2 after soft-rank sign fix; listwise vs CE Acc@1",
        )
    )
    out.append(
        (
            "xov-t487-ce-bpr-a02-v1",
            {"rec_loss_mode": "ce_bpr", "rec_mix_alpha": "0.2", "rec_n_neg": "64"},
            "Logits公式",
            "t487u: CE + λ·BPR with λ=0.2 (small mix; keep Acc@1 CE)",
        )
    )
    out.append(
        (
            "xov-t487-ce-bpr-a05-v1",
            {"rec_loss_mode": "ce_bpr", "rec_mix_alpha": "0.5", "rec_n_neg": "64"},
            "Logits公式",
            "t487u: CE + λ·BPR with λ=0.5",
        )
    )
    out.append(
        (
            "xov-t487-ce-hinge-a03-v1",
            {
                "rec_loss_mode": "ce_hinge",
                "rec_mix_alpha": "0.3",
                "rec_n_neg": "64",
                "rec_margin": "0.5",
            },
            "Logits公式",
            "t487u: CE + λ·hinge λ=0.3 (sampled-softmax+hinge style mix)",
        )
    )
    out.append(
        (
            "xov-t487-hardneg-aux-v1",
            {"hard_neg_weight": "0.2", "hard_neg_k": "16"},
            "Logits公式",
            "t487u: CE + hard-negative aux (k=16, w=0.2); main loss still CE",
        )
    )
    # --- structure first ---
    for kv, causal, tag, intent in (
        ("concat", "true", "kv-concat", "KV concat vs sum: richer multi-source keys may beat summed KV"),
        ("sum", "false", "nocausal", "Drop causal mask: bidirectional history context helps next-POI"),
        ("concat", "false", "concat-nocausal", "Concat KV + non-causal: max context capacity test"),
    ):
        out.append(
            (
                f"xov-{tag}-v1",
                {"synergy_seq_kv_mode": kv, "synergy_seq_causal": causal},
                "序列Synergy",
                intent,
            )
        )
    out.append(("xov-h4-v1", {"synergy_seq_heads": "4"}, "序列Synergy", "More heads (4) capture finer source/time attention patterns"))
    out.append(("xov-qpreferp-v1", {"synergy_seq_q_mode": "prefer_p"}, "序列Synergy", "Query from POI token when present: POI-centric synergy"))
    out.append(("xov-notype-v1", {"synergy_seq_use_type_emb": "false"}, "序列Synergy", "Ablate source-type emb: test if type IDs are necessary"))
    out.append(("xov-postffn-v1", {"synergy_seq_post_ffn": "true"}, "序列Synergy", "Post-attn LN+FFN residual: sub-Transformer capacity after xattn"))
    out.append(("xov-drop01-v1", {"synergy_seq_dropout": "0.1"}, "序列Synergy", "Mild seq dropout regularizes overfit on short Beijing trails"))
    for gate, tag, intent in (
        ("learnable", "gate-learn", "Learnable SURD block gate: data-driven source mix"),
        ("pred_surd", "gate-predsurd", "Pred-SURD gate: use predicted uniqueness to weight blocks"),
        ("teacher_global", "gate-teacher", "Teacher-global SURD gate: distill global uniqueness prior"),
    ):
        out.append((f"xov-{tag}-v1", {"surd_block_gate_mode": gate}, "序列Synergy", intent))
    out.append(
        (
            "xov-concat-h4-postffn-v1",
            {
                "synergy_seq_kv_mode": "concat",
                "synergy_seq_heads": "4",
                "synergy_seq_post_ffn": "true",
            },
            "序列Synergy",
            "Capacity combo: concat KV + 4 heads + post-FFN on pure xattn",
        )
    )
    out.append(
        (
            "xov-sum-predsurd-h4-v1",
            {
                "synergy_seq_heads": "4",
                "surd_block_gate_mode": "pred_surd",
            },
            "序列Synergy",
            "Pred-SURD + 4 heads: gated multi-head sum-KV pure xattn",
        )
    )
    for tag, ov, fam, intent in (
        ("xov-cl-infonce-v1", {"contrastive_weight": "0.05", "traj_aug": "mask", "traj_aug_p": "0.15"}, "对比学习", "InfoNCE + mask aug: trajectory invariance on pure xattn"),
        ("xov-cl-crop-v1", {"contrastive_weight": "0.08", "traj_aug": "crop", "traj_aug_p": "0.2"}, "对比学习", "InfoNCE + crop aug: local-window invariance"),
        ("xov-aug-mask-v1", {"traj_aug": "mask", "traj_aug_p": "0.15"}, "数据增强", "Mask aug alone: robustness without contrastive loss"),
        ("xov-aug-crop-v1", {"traj_aug": "crop", "traj_aug_p": "0.2"}, "数据增强", "Crop aug alone: short-context robustness"),
        ("xov-ema-v1", {"use_ema": "true", "ema_decay": "0.999"}, "蒸馏/EMA/SWA", "EMA weights stabilize late-epoch Acc@1"),
        ("xov-swa-v1", {"use_swa": "true", "swa_start_frac": "0.7"}, "蒸馏/EMA/SWA", "SWA averages late solutions for flatter minima"),
        ("xov-ema-swa-v1", {"use_ema": "true", "ema_decay": "0.995", "use_swa": "true", "swa_start_frac": "0.75"}, "蒸馏/EMA/SWA", "EMA+SWA combo on pure xattn base"),
        ("xov-mtask-cat-v1", {"aux_cat_weight": "0.05"}, "多任务辅助头", "Aux category head: shared encoder signal for Acc@1"),
        ("xov-mtask-time-v1", {"aux_time_weight": "0.05"}, "多任务辅助头", "Aux time head: temporal structure auxiliary"),
        ("xov-logit-candmlp-v1", {"logit_expr_mode": "candidate_mlp", "logit_mlp_hidden": "64"}, "Logits公式", "Candidate MLP logits: nonlinear score beyond qWᵀ+b"),
        ("xov-logit-ncf-v1", {"logit_expr_mode": "ncf", "logit_mlp_hidden": "64"}, "Logits公式", "NCF-style logits: factorization + MLP fusion"),
        (
            "xov-softknn-v1",
            {"use_soft_knn": "true", "soft_knn_mode": "softmax", "soft_knn_temp": "1.0"},
            "软TopK",
            "Soft KNN neighbors: differentiable graph evidence (on magbal-a01 base)",
        ),
        (
            "xov-softembed-v1",
            {
                "use_soft_embed_topk": "true",
                "soft_embed_temp": "1.0",
                "use_embed_poi_transition": "true",
            },
            "软TopK",
            "Soft embed top-k on POI transitions (on magbal-a01 base)",
        ),
        # --- t455u: optional extras (not in default base) ---
        (
            "xov-surd-candbias-v1",
            {"use_surd_cand_bias": "true", "surd_cand_bias_hidden": "32"},
            "量级平衡",
            "Extra candidate SURD MLP bias on top of dense MoE base",
        ),
        (
            "xov-surd-histtoken-v1",
            {
                "use_surd_hist_token": "true",
                "surd_hist_token_hidden": "32",
                "surd_hist_token_targets": "p",
            },
            "序列Synergy",
            "Extra history-step SURD→P token add on MoE base",
        ),
        (
            "xov-surdmoe-sample-v1",
            {"surd_moe_mode": "sample"},
            "序列Synergy",
            "ABLATION vs both: dense SURD MoE sample-side only (history pool → 16 experts)",
        ),
        (
            "xov-surdmoe-cand-v1",
            {"surd_moe_mode": "candidate"},
            "序列Synergy",
            "ABLATION vs both: dense SURD MoE candidate-side only (per-POI ω on block dots)",
        ),
        # --- t455u: optional rec losses on MoE base (not default) ---
        (
            "xov-recloss-bpr-v1",
            {"rec_loss_mode": "bpr", "rec_n_neg": "64"},
            "Logits公式",
            "Sampled BPR on MoE base: pairwise rank proxy; Acc@1 needs top-1 sharpness",
        ),
        (
            "xov-recloss-ss-v1",
            {"rec_loss_mode": "sampled_softmax", "rec_n_neg": "128", "logit_temp": "0.5"},
            "Logits公式",
            "Sampled-softmax on MoE base: local CE over pos+128 negs T=0.5",
        ),
        (
            "xov-recloss-margin-v1",
            {"rec_loss_mode": "margin", "rec_n_neg": "64", "rec_margin": "0.5"},
            "Logits公式",
            "Pairwise hinge on MoE base: margin=0.5 / 64 negs",
        ),
        (
            "xov-recloss-cebpr-v1",
            {"rec_loss_mode": "ce_bpr", "rec_mix_alpha": "0.3", "rec_n_neg": "64"},
            "Logits公式",
            "CE+BPR mix α=0.3 on MoE base: keep Acc@1 CE + pairwise push",
        ),
        # --- t460u/t462u: rank-fuse ablations on rankfuse default (NOT changing base) ---
        (
            "xov-logfuse-logrank-v1",
            {"logit_fuse_phi": "logrank"},
            "Logits公式",
            "ABLATION vs RRF-φ: φ(r)=−log r inside rankfuse (still scale-invariant)",
        ),
        (
            "xov-logfuse-noanneal-v1",
            {
                "logit_fuse_tau": "1.0",
                "logit_fuse_tau_start": "1.0",
                "logit_fuse_tau_end": "1.0",
                "logit_fuse_tau_anneal_epochs": "0",
            },
            "Logits公式",
            "ABLATION: fixed τ=1 (no soft-rank anneal) on rankfuse base",
        ),
        (
            "xov-logfuse-residual-v1",
            {"logit_fuse_residual": "0.05"},
            "Logits公式",
            "Optional z-scored score residual ε=0.05 on rankfuse (usually off)",
        ),
        (
            "xov-logfuse-twostage-v1",
            {
                "logit_fuse_mode": "twostage",
                "logit_fuse_recall_by": "signal",
                "logit_fuse_topk": "50",
                "logit_fuse_tau": "1.0",
                "logit_fuse_w_softmax": "true",
            },
            "Logits公式",
            "ALT fuse: two-stage s-recall/a-rerank instead of rankfuse RRF",
        ),
    ):
        out.append((tag, ov, fam, intent))
    return out


XATTN_STRATEGY_OVERLAYS: list[tuple[str, dict[str, str], str, str]] = _xattn_strategy_overlays()


def record_design_intent(setting: str, family: str, intent: str) -> None:
    """Append one structure-hypothesis row to results/scheduler/beijing/design_intents.csv."""
    SCHED.mkdir(parents=True, exist_ok=True)
    write_header = not DESIGN_INTENTS.is_file() or DESIGN_INTENTS.stat().st_size == 0
    with DESIGN_INTENTS.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DESIGN_INTENT_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S+09:00"),
                "setting": setting,
                "family": family,
                "intent": intent,
            }
        )


def write_design_gaps(*, missing: int, note: str) -> Path:
    """Record that seats may idle because designed candidates ran out."""
    SCHED.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Beijing design gaps",
        "",
        f"_Updated: {time.strftime('%Y-%m-%d %H:%M Asia/Tokyo')}_",
        "",
        f"- Missing designed candidates to fill seats/buffer: **{missing}**",
        f"- Note: {note}",
        "",
        "## What would help next",
        "",
        "- New structure hypotheses on the pure-xattn base (not hyper-only grids)",
        "- Clear single-variable levers with an expected Acc@1 mechanism",
        "- Avoid duplicate timed copies of the same overlay",
        "",
    ]
    DESIGN_GAPS.write_text("\n".join(lines), encoding="utf-8")
    return DESIGN_GAPS


def _build_seq_synergy_pure_recipes() -> list[tuple[str, dict[str, str]]]:
    """Structural axes on the t441u pure-xattn skeleton (no hyper knobs)."""
    recipes: list[tuple[str, dict[str, str]]] = []
    # Core KV × causal
    for kv, causal, tag in (
        ("sum", "true", "pure-sum"),
        ("concat", "true", "pure-concat"),
        ("sum", "false", "pure-sum-nocausal"),
        ("concat", "false", "pure-concat-nocausal"),
    ):
        recipes.append(
            (
                f"seqsyn-{tag}-v3",
                {
                    **_pure_xattn_base(),
                    "synergy_seq_kv_mode": kv,
                    "synergy_seq_causal": causal,
                    "synergy_seq_heads": "2",
                },
            )
        )
    # Heads
    recipes.append(
        (
            "seqsyn-pure-h4-v3",
            {**_pure_xattn_base(), "synergy_seq_kv_mode": "sum", "synergy_seq_heads": "4"},
        )
    )
    # Q source
    recipes.append(
        (
            "seqsyn-pure-qpreferp-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "sum",
                "synergy_seq_q_mode": "prefer_p",
            },
        )
    )
    # Type emb off
    recipes.append(
        (
            "seqsyn-pure-notype-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "sum",
                "synergy_seq_use_type_emb": "false",
            },
        )
    )
    # SURD gates
    for gate, tag in (
        ("learnable", "learnable"),
        ("pred_surd", "predsurd"),
        ("teacher_global", "teacher"),
    ):
        recipes.append(
            (
                f"seqsyn-pure-{tag}-v3",
                {
                    **_pure_xattn_base(),
                    "synergy_seq_kv_mode": "sum",
                    "surd_block_gate_mode": gate,
                },
            )
        )
    # Post-FFN sub-Transformer + mild dropout
    recipes.append(
        (
            "seqsyn-pure-postffn-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "sum",
                "synergy_seq_post_ffn": "true",
            },
        )
    )
    recipes.append(
        (
            "seqsyn-pure-drop01-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "sum",
                "synergy_seq_dropout": "0.1",
            },
        )
    )
    recipes.append(
        (
            "seqsyn-pure-concat-h4-postffn-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "concat",
                "synergy_seq_heads": "4",
                "synergy_seq_post_ffn": "true",
            },
        )
    )
    recipes.append(
        (
            "seqsyn-pure-sum-predsurd-h4-v3",
            {
                **_pure_xattn_base(),
                "synergy_seq_kv_mode": "sum",
                "synergy_seq_heads": "4",
                "surd_block_gate_mode": "pred_surd",
            },
        )
    )
    return recipes


SEQ_SYNERGY_PURE_RECIPES: list[tuple[str, dict[str, str]]] = _build_seq_synergy_pure_recipes()



# t414u: stronger logits beyond qWᵀ+b+Σαf — queue head over other structural families.
LOGIT_EXPR_RECIPES: list[tuple[str, dict[str, str]]] = [
    ("logit-candmlp-v1", {
        "logit_expr_mode": "candidate_mlp",
        "logit_mlp_hidden": "64",
    }),
    ("logit-candglu-v1", {
        "logit_expr_mode": "candidate_mlp",
        "logit_mlp_glu": "true",
        "logit_mlp_hidden": "64",
    }),
    ("logit-ncf-v1", {
        "logit_expr_mode": "ncf",
        "logit_mlp_hidden": "64",
    }),
    ("logit-pathmlp-v1", {
        "logit_expr_mode": "pathway_mlp",
        "use_logit_pathways": "true",
        "logit_pathway_fuse": "mlp",
        "logit_mlp_hidden": "32",
    }),
    ("logit-heads3-v1", {
        "logit_n_heads": "3",
        "use_logit_head_gate": "true",
    }),
    ("logit-moe4-v1", {
        "logit_moe_experts": "4",
    }),
    ("logit-crossattn-v1", {
        "logit_expr_mode": "cross_attn",
        "logit_cross_attn_heads": "4",
        "logit_mlp_hidden": "64",
    }),
    ("logit-film-path-v1", {
        "use_signal_film": "true",
        "use_logit_pathways": "true",
        "logit_pathway_fuse": "sum",
    }),
    ("logit-residual-v1", {
        "use_logit_residual_scale": "true",
        "use_signal_bilinear": "true",
    }),
    ("logit-candmlp-film-v1", {
        "logit_expr_mode": "candidate_mlp",
        "logit_mlp_glu": "true",
        "use_signal_film": "true",
        "signal_feature_transform": "softplus",
    }),
]

PRIORITY_FAMILIES = ("对比学习", "数据增强", "蒸馏/EMA/SWA")
FAMILY_ORDER = list(PRIORITY_FAMILIES) + [
    fam for fam in STRUCTURAL_FAMILIES.keys() if fam not in PRIORITY_FAMILIES
]
PRIORITY_BUDGET_FRAC = 0.55  # >= half of new slots go to the three priority families


def _f(x, default=float("nan")):
    try:
        return float(x)
    except Exception:
        return default


def _is_causal(cfg: dict, setting: str) -> bool:
    ctx = str(cfg.get("test_context") or "")
    if ctx == "causal_all":
        return True
    return "causal-all" in setting and "sanity" not in setting


def _looks_like_seed_scan(name: str) -> bool:
    if name.startswith(("bjt-ms-", "bjc-ms-")) or "topseed" in name:
        return True
    if "-wave" in name and "-seed-" in name:
        return True
    return re_search_seed_nonzero(name)


def re_search_seed_nonzero(name: str) -> bool:
    m = re.search(r"-seed-?(\d+)$", name)
    if not m:
        m = re.search(r"-seed(\d+)$", name)
    if not m:
        return False
    return int(m.group(1)) != 0


def _parse_setting_yaml(name: str) -> dict[str, str]:
    path = CFG / f"{name}.yaml"
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or ":" not in raw or raw.startswith("notes"):
            continue
        key, _, val = raw.partition(":")
        key = key.strip()
        val = val.strip()
        if key and not key.startswith("-"):
            out[key] = val
    return out


def _structure_fingerprint(kv: dict[str, str]) -> str:
    parts = []
    for key in sorted(kv):
        if key in _HYPER_FP_KEYS:
            continue
        parts.append(f"{key}={kv[key]}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:12]


def _load_ok_rows_from(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "ok":
                continue
            setting = row.get("setting") or ""
            if _looks_like_seed_scan(setting):
                continue
            a1 = _f(row.get("test_acc@1"))
            a5 = _f(row.get("test_acc@5"))
            n5 = _f(row.get("test_ndcg@5"))
            if a1 != a1:
                continue
            cfg = {}
            run = RESULTS / setting / "run.json"
            if run.is_file():
                try:
                    rep = json.loads(run.read_text(encoding="utf-8"))
                    if isinstance(rep.get("config"), dict):
                        cfg = rep["config"]
                except json.JSONDecodeError:
                    pass
            rows.append(
                {
                    "setting": setting,
                    "a1": a1,
                    "a5": a5,
                    "n5": n5,
                    "causal": _is_causal(cfg, setting),
                    "config": cfg,
                }
            )
    return rows


def _load_ok_rows() -> list[dict]:
    return _load_ok_rows_from(CLIMB)


def _load_ok_xattn_rows() -> list[dict]:
    """t444u: xattn-series ranking / reporting reads the small sidecar only."""
    if CLIMB_XATTN.is_file() and CLIMB_XATTN.stat().st_size > 0:
        return _load_ok_rows_from(CLIMB_XATTN)
    # Fallback before first migration: filter main table.
    try:
        from scripts.run_all import is_xattn_series_setting
    except Exception:
        return []
    return [
        r
        for r in _load_ok_rows_from(CLIMB)
        if is_xattn_series_setting(r.get("setting") or "", r.get("config"))
    ]


def pick_xattn_lead() -> dict:
    """Best Acc@1 among xattn-series ok rows (reads climb_history_xattn.csv)."""
    rows = _load_ok_xattn_rows()
    if not rows:
        return {
            "setting": XATTN_PURE_CONTROL,
            "a1": float("nan"),
            "a5": float("nan"),
            "n5": float("nan"),
            "config": {},
        }
    return max(rows, key=lambda r: (r["a1"], r["n5"], r["a5"]))


def pick_lead(group: str) -> dict:
    rows = _load_ok_rows()
    if group == "causal_all":
        pool = [r for r in rows if r["causal"] and "unified" in r["setting"]]
        if not pool:
            pool = [r for r in rows if r["causal"] and "sanity" not in r["setting"]]
    else:
        pool = [r for r in rows if not r["causal"]]
    if not pool:
        name = DEFAULT_LEAD[group]
        if group == "train" and not (CFG / f"{name}.yaml").is_file():
            name = FALLBACK_TRAIN_LEAD
        return {"setting": name, "a1": float("nan"), "a5": float("nan"), "n5": float("nan"), "config": {}}
    return max(pool, key=lambda r: (r["a1"], r["n5"], r["a5"]))


def pick_top_bases(group: str = "train", n: int = TOP_BASES_N) -> list[dict]:
    """Distinct structural bases from top Acc@1 seed=0 settings."""
    rows = _load_ok_rows()
    pool = [r for r in rows if (r["causal"] if group == "causal_all" else not r["causal"])]
    pool.sort(key=lambda r: (r["a1"], r["n5"], r["a5"]), reverse=True)
    out: list[dict] = []
    seen_fp: set[str] = set()
    preferred = [
        "bjt-knn-distancekm-7p0",
        "bjt-1p0em5-lr-0p0028",
        "bjt-m-fuse-pc-syn",
        "bjt-m-fuse-loctrans",
    ]
    for name in preferred:
        kv = _parse_setting_yaml(name)
        if not kv:
            continue
        fp = _structure_fingerprint(kv)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        hit = next((r for r in pool if r["setting"] == name), None)
        out.append(
            {
                "setting": name,
                "a1": hit["a1"] if hit else float("nan"),
                "a5": hit["a5"] if hit else float("nan"),
                "n5": hit["n5"] if hit else float("nan"),
                "kv": kv,
                "fp": fp,
            }
        )
    for r in pool:
        if len(out) >= n:
            break
        kv = _parse_setting_yaml(r["setting"])
        if not kv:
            continue
        fp = _structure_fingerprint(kv)
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        out.append({**r, "kv": kv, "fp": fp})
    if not out:
        lead = pick_lead(group)
        kv = _parse_setting_yaml(lead["setting"]) or _parse_setting_yaml(FALLBACK_TRAIN_LEAD)
        name = lead["setting"] if kv else FALLBACK_TRAIN_LEAD
        if not kv:
            kv = _parse_setting_yaml(FALLBACK_TRAIN_LEAD)
        out.append({"setting": name, "a1": lead.get("a1"), "kv": kv, "fp": _structure_fingerprint(kv)})
    return out[:n]


def _write(name: str, base_kv: dict[str, str], overrides: dict[str, str], note: str) -> bool:
    path = CFG / f"{name}.yaml"
    if path.is_file():
        return False
    kv = dict(base_kv)
    kv.update(overrides)
    kv["seed"] = "0"
    if kv.get("use_time_popularity", "").lower() in _BOOL_TRUE:
        kv["use_popularity"] = "false"
        kv.setdefault("time_popularity_alpha", "1.0")
    order = list(kv.keys())
    header = (
        f"# beijing, setting {name}. Structural climb overlay.\n"
        f"# {note}\n"
        f"# seed fixed to 0.\n"
    )
    body = "\n".join(f"{k}: {kv[k]}" for k in order if k != "notes")
    path.write_text(header + body + "\n", encoding="utf-8")
    return True


def _slug(key: str, val: str) -> str:
    v = val.replace(".", "p").replace("-", "m").replace("+", "")
    k = key.replace("use_", "").replace("_", "")
    return f"{k}-{v}"


def _base_tag(base_name: str) -> str:
    # short stable tag from base name (32 chars: distinguish surdmoe vs rankfuse).
    raw = re.sub(r"^bj[tc]-", "", base_name)
    raw = re.sub(r"[^a-zA-Z0-9]+", "", raw)
    return raw[:32] or "base"


def _family_of_tag(tag: str) -> str:
    for fam, recipes in STRUCTURAL_FAMILIES.items():
        if any(t == tag for t, _ in recipes):
            return fam
    return "其他"


def _try_write_overlay(
    prefix: str,
    base: dict,
    tag: str,
    overrides: dict[str, str],
    fam: str,
    intent: str = "",
) -> str | None:
    base_name = base["setting"]
    base_kv = base.get("kv") or _parse_setting_yaml(base_name)
    if not base_kv:
        return None
    if all(str(base_kv.get(k, "")).lower() == str(v).lower() for k, v in overrides.items()):
        return None
    name = f"{prefix}-m-{_base_tag(base_name)}-{tag}"
    if len(name) > 80:
        name = f"{prefix}-m-{_base_tag(base_name)[:10]}-{tag}-{abs(hash(base_name + tag)) % 10000}"
    intent_line = intent or f"structural '{tag}' ({fam}) on base {base_name}"
    note = (
        f"INTENT: {intent_line}; "
        f"structural '{tag}' ({fam}) on base {base_name}; "
        f"base Acc@1={base.get('a1')}; seed=0"
    )
    if _write(name, base_kv, overrides, note):
        try:
            record_design_intent(name, fam, intent_line)
        except OSError:
            pass
        return name
    return None


def generate_structural_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """Overlay structural recipes onto Top-K bases; priority families get most slots."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    priority = [f for f in PRIORITY_FAMILIES if f in STRUCTURAL_FAMILIES]
    rest = [f for f in FAMILY_ORDER if f not in priority]
    pri_n = max(len(priority), 1)
    rest_n = max(len(rest), 1)
    pri_total = max(pri_n, int(round(max_new * float(PRIORITY_BUDGET_FRAC))))
    rest_total = max(0, max_new - pri_total)
    fam_budget: dict[str, int] = {}
    for i, fam in enumerate(priority):
        base_n = pri_total // pri_n
        fam_budget[fam] = base_n + (1 if i < (pri_total - base_n * pri_n) else 0)
    for i, fam in enumerate(rest):
        base_n = rest_total // rest_n if rest_total else 0
        fam_budget[fam] = base_n + (1 if i < (rest_total - base_n * rest_n) else 0)
    fam_counts = {fam: 0 for fam in FAMILY_ORDER}

    def emit_for_family(fam: str, budget: int) -> None:
        for tag, overrides in STRUCTURAL_FAMILIES[fam]:
            for base in bases:
                if len(created) >= max_new or fam_counts[fam] >= budget:
                    return
                name = _try_write_overlay(prefix, base, tag, overrides, fam)
                if name:
                    created.append(name)
                    fam_counts[fam] += 1

    # Priority families first, then the rest.
    for fam in priority + rest:
        if len(created) >= max_new:
            break
        emit_for_family(fam, fam_budget.get(fam, 0))
    # Spill leftover into priority families first so CL/aug/EMA stay ahead.
    if len(created) < max_new:
        for fam in priority + rest:
            if len(created) >= max_new:
                break
            emit_for_family(fam, max_new)
    return created


def _base_has_signals(base: dict) -> bool:
    base_kv = base.get("kv") or _parse_setting_yaml(base["setting"])
    return any(
        str(base_kv.get(k, "")).lower() in _BOOL_TRUE
        for k in (
            "use_popularity",
            "use_knn",
            "use_distance",
            "use_repeat",
            "use_cat_cat_transition",
        )
    )


def generate_signal_fusion_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t411u: structural overlays that change how candidate signals enter logits."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, overrides in SIGNAL_FUSION_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            if not _base_has_signals(base):
                continue
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "信号融合")
            if name:
                created.append(name)
    return created


def generate_logit_expr_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t414u: stronger logit-expression overlays on top-N signal-bearing bases."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, overrides in LOGIT_EXPR_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            if not _base_has_signals(base):
                continue
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "更强Logits")
            if name:
                created.append(name)
    return created


def generate_soft_topk_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t417u: soft top-k / soft-radius overlays on top-N bases (prefer knn/distance on)."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, base_overrides in SOFT_TOPK_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            overrides = dict(base_overrides)
            base_kv = base.get("kv") or _parse_setting_yaml(base["setting"])
            # Soft knn/distance recipes need those signals; others can ride any top base.
            if tag.startswith("softknn") and str(base_kv.get("use_knn", "")).lower() not in _BOOL_TRUE:
                overrides["use_knn"] = "true"
            if tag.startswith("softdist") and str(base_kv.get("use_distance", "")).lower() not in _BOOL_TRUE:
                overrides["use_distance"] = "true"
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "软TopK")
            if name:
                created.append(name)
    return created


def generate_mag_balance_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t424u-A: signal / dot magnitude balance overlays on top-N signal-bearing bases."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, overrides in MAG_BALANCE_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            if not _base_has_signals(base):
                continue
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "量级平衡")
            if name:
                created.append(name)
    return created


def generate_seq_readout_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t430u: SourceEncoder readout / time-gap-pos overlays on top-N bases (seed=0)."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, overrides in SEQ_READOUT_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "序列读出")
            if name:
                created.append(name)
    return created


def generate_seq_synergy_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t434u: sequence cross-attn synergy + SURD gates on top-N bases (seed=0)."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, overrides in SEQ_SYNERGY_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "序列Synergy")
            if name:
                created.append(name)
    return created


def _parent_kv_for_xattn(group: str = "train") -> tuple[dict[str, str], str]:
    lead = pick_lead(group)
    bases = pick_top_bases(group=group, n=1)
    base_kv = None
    parent = lead.get("setting") or ""
    if bases:
        base_kv = bases[0].get("kv") or _parse_setting_yaml(bases[0]["setting"])
        parent = bases[0]["setting"]
    if not base_kv:
        base_kv = _parse_setting_yaml(lead["setting"])
        parent = lead.get("setting") or ""
    if not base_kv:
        return {}, parent
    return {str(k): str(v) for k, v in base_kv.items()}, parent


def ensure_xattn_pure_control(group: str = "train") -> str | None:
    """Write magbal + SURD MoE + rankfuse + elayers1 + ListNet control (t489u)."""
    name = (
        XATTN_PURE_CONTROL
        if group == "train"
        else "bjc-xattn-pure-magbal-surdmoe-rankfuse-v2"
    )
    if (CFG / f"{name}.yaml").is_file():
        return name
    base_kv, parent = _parent_kv_for_xattn(group)
    if not base_kv:
        return None
    ud = int(float(base_kv.get("user_dim") or 32))
    note = (
        f"t489u pure-xattn control v2 (magbal+surdmoe+rankfuse+elayers1+listnet) "
        f"on parent {parent}; seed=0"
    )
    intent = (
        "DEFAULT xattn v2 (t489u): magbal-a01 + dense SURD MoE both + "
        "rankfuse + encoder_layers=1 + ListNet(rec_n_neg=128); "
        "promoted from elayers1+listnet (Acc@1=0.4773); other new knobs stay OFF"
    )
    if _write(
        name,
        base_kv,
        _pure_xattn_base(
            user_dim=ud, with_magbal=True, with_surd_moe=True, with_rankfuse=True
        ),
        f"INTENT: {intent}; {note}",
    ):
        try:
            record_design_intent(name, "Logits公式", intent)
        except OSError:
            pass
        return name
    if (CFG / f"{name}.yaml").is_file():
        return name
    return None


def ensure_xattn_surdmoe_ablation(group: str = "train") -> str | None:
    """Ablation: magbal+surdmoe without rankfuse (t458u default)."""
    name = XATTN_PURE_SURDMOE if group == "train" else "bjc-xattn-pure-magbal-surdmoe-v1"
    if (CFG / f"{name}.yaml").is_file():
        return name
    base_kv, parent = _parent_kv_for_xattn(group)
    if not base_kv:
        return None
    ud = int(float(base_kv.get("user_dim") or 32))
    intent = (
        "ABLATION: magbal+dense-SURD-MoE without rankfuse (logit_fuse_mode=sum) — "
        "isolate rankfuse contribution vs new control"
    )
    note = f"t462u surdmoe-only ablation on parent {parent}; seed=0"
    if _write(
        name,
        base_kv,
        _pure_xattn_base(
            user_dim=ud, with_magbal=True, with_surd_moe=True, with_rankfuse=False
        ),
        f"INTENT: {intent}; {note}",
    ):
        try:
            record_design_intent(name, "Logits公式", intent)
        except OSError:
            pass
        return name
    if (CFG / f"{name}.yaml").is_file():
        return name
    return None


def ensure_xattn_magbal_ablation(group: str = "train") -> str | None:
    """Ablation: magbal-a01 without SURD MoE gate."""
    name = XATTN_PURE_MAGBAL if group == "train" else "bjc-xattn-pure-magbal-v1"
    if (CFG / f"{name}.yaml").is_file():
        return name
    base_kv, parent = _parent_kv_for_xattn(group)
    if not base_kv:
        return None
    ud = int(float(base_kv.get("user_dim") or 32))
    intent = (
        "ABLATION: magbal-a01 without SURD MoE (surd_moe_mode=none) — "
        "isolate dense MoE contribution vs magbal-surdmoe control"
    )
    note = f"t458u magbal-only ablation on parent {parent}; seed=0"
    if _write(
        name,
        base_kv,
        _pure_xattn_base(user_dim=ud, with_magbal=True, with_surd_moe=False),
        f"INTENT: {intent}; {note}",
    ):
        try:
            record_design_intent(name, "量级平衡", intent)
        except OSError:
            pass
        return name
    if (CFG / f"{name}.yaml").is_file():
        return name
    return None


def ensure_xattn_nomagbal_ablation(group: str = "train") -> str | None:
    """Ablation: pure-xattn skeleton without magbal and without SURD MoE."""
    name = XATTN_PURE_NOMAGBAL if group == "train" else "bjc-xattn-pure-nomagbal-v1"
    if (CFG / f"{name}.yaml").is_file():
        return name
    base_kv, parent = _parent_kv_for_xattn(group)
    if not base_kv:
        return None
    ud = int(float(base_kv.get("user_dim") or 32))
    intent = (
        "ABLATION: pure-xattn without magbal and without SURD MoE "
        "(signal_scale_init=1.0, surd_moe_mode=none)"
    )
    note = f"t450u/t458u nomagbal ablation on parent {parent}; seed=0"
    if _write(
        name,
        base_kv,
        _pure_xattn_base(user_dim=ud, with_magbal=False, with_surd_moe=False),
        f"INTENT: {intent}; {note}",
    ):
        try:
            record_design_intent(name, "量级平衡", intent)
        except OSError:
            pass
        return name
    if (CFG / f"{name}.yaml").is_file():
        return name
    return None


def generate_promoted_loss_batch(group: str = "train", max_new: int = 24) -> list[str]:
    """Stack effective losses on promoted elayers1/slim bases (t487u; seed=0)."""
    if group != "train":
        return []
    created: list[str] = []
    for base_name in XATTN_PROMOTED_BASES:
        if len(created) >= max_new:
            break
        if not (CFG / f"{base_name}.yaml").is_file():
            continue
        base_kv = _parse_setting_yaml(base_name)
        if not base_kv:
            continue
        if "elayers1" in base_name:
            short = "el1"
        elif "slim" in base_name:
            short = "slim"
        else:
            short = _base_tag(base_name)[:8]
        for tag, overrides, intent in XATTN_PROMOTED_LOSS_OVERLAYS:
            if len(created) >= max_new:
                break
            # Short stable names: bjt-m-xattnel1-xov-t487p-loss-... (avoid base_tag collisions).
            name = f"bjt-m-xattn{short}-xov-t487p-{tag}"
            note = (
                f"INTENT: {intent}; structural 'xov-t487p-{short}-{tag}' (Logits公式) "
                f"on base {base_name}; seed=0"
            )
            if _write(name, base_kv, overrides, note):
                try:
                    record_design_intent(name, "Logits公式", intent)
                except OSError:
                    pass
                created.append(name)
            elif (CFG / f"{name}.yaml").is_file() and name not in created:
                created.append(name)
    return created[:max_new]


def generate_seq_synergy_pure_batch(group: str = "train", max_new: int = 80) -> list[str]:
    """t462u: rankfuse control first, overlays, surdmoe/magbal/nomagbal ablations."""
    created: list[str] = []
    control = ensure_xattn_pure_control(group=group)
    if not control:
        return created
    created.append(control)
    if max_new <= 1:
        return created[:max_new]
    prefix = "bjc" if group == "causal_all" else "bjt"
    # Prefer loss stacks on promoted capacity bases before broad xov spam.
    created.extend(
        s
        for s in generate_promoted_loss_batch(group=group, max_new=max(0, max_new - len(created)))
        if s not in created
    )
    if len(created) >= max_new:
        return created[:max_new]
    control_kv = _parse_setting_yaml(control)
    if not control_kv:
        return created
    base = {
        "setting": control,
        "a1": float("nan"),
        "kv": control_kv,
    }
    ud = int(float(control_kv.get("user_dim") or 32))
    for tag, overrides, fam, intent in XATTN_STRATEGY_OVERLAYS:
        if len(created) >= max_new:
            break
        # Pin magbal+surdmoe+rankfuse skeleton; overlay only the strategy keys.
        pinned = dict(
            _pure_xattn_base(
                user_dim=ud, with_magbal=True, with_surd_moe=True, with_rankfuse=True
            )
        )
        pinned.update(overrides)
        name = _try_write_overlay(prefix, base, tag, pinned, fam, intent=intent)
        if name:
            created.append(name)
    for ensure in (
        ensure_xattn_surdmoe_ablation,
        ensure_xattn_magbal_ablation,
        ensure_xattn_nomagbal_ablation,
    ):
        if len(created) >= max_new:
            break
        abl = ensure(group=group)
        if abl and abl not in created:
            created.append(abl)
    return created[:max_new]


def generate_synergy_fuse_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """t424u-B: synergy fusion / higher-order width overlays on top-N bases."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    for tag, base_overrides in SYNERGY_FUSE_RECIPES:
        for i, base in enumerate(bases):
            if len(created) >= max_new:
                return created
            overrides = dict(base_overrides)
            base_kv = base.get("kv") or _parse_setting_yaml(base["setting"])
            ud = int(float(base_kv.get("user_dim") or overrides.get("user_dim") or 32))
            # Recompute output_dim from this base's user_dim when a width profile is set.
            if "history_width_profile" in overrides:
                profile = str(overrides["history_width_profile"])
                width_ov = _synergy_width_ov(profile, user_dim=ud)
                overrides["history_width_profile"] = width_ov["history_width_profile"]
                overrides["output_dim"] = width_ov["output_dim"]
            timed = f"{tag}-w{wave}{i % 10}"
            name = _try_write_overlay(prefix, base, timed, overrides, "Synergy融合")
            if name:
                created.append(name)
    return created


def generate_priority_batch(group: str = "train", max_new: int = 48) -> list[str]:
    """Force-create overlays only from PRIORITY_FAMILIES (CL / aug / EMA-SWA)."""
    bases = pick_top_bases(group=group, n=TOP_BASES_N)
    if not bases:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    wave = time.strftime("%H%M%S")
    # Round-robin families so EMA is not starved by long CL recipe lists.
    fam_recipes = {
        fam: list(STRUCTURAL_FAMILIES.get(fam) or []) for fam in PRIORITY_FAMILIES
    }
    max_len = max((len(v) for v in fam_recipes.values()), default=0)
    idx = 0
    while len(created) < max_new and max_len > 0:
        progressed = False
        for fam in PRIORITY_FAMILIES:
            recipes = fam_recipes[fam]
            if idx >= len(recipes):
                continue
            tag, overrides = recipes[idx]
            for i, base in enumerate(bases):
                if len(created) >= max_new:
                    return created
                timed = f"{tag}-w{wave}{i % 10}"
                name = _try_write_overlay(prefix, base, timed, overrides, fam)
                if name:
                    created.append(name)
                    progressed = True
                    break
        idx += 1
        if idx >= max_len and not progressed:
            break
        if idx >= max_len:
            idx = 0
            wave = time.strftime("%H%M%S")
    return created


def generate_method_batch(group: str = "train", max_new: int = 32) -> list[str]:
    return generate_structural_batch(group=group, max_new=max_new)


def generate_hyper_batch(group: str = "train", max_new: int = 8) -> list[str]:
    """Sparse hyper probes (<10% budget); prefer lead base only."""
    bases = pick_top_bases(group=group, n=1)
    if not bases:
        return []
    base_name = bases[0]["setting"]
    base_kv = bases[0].get("kv") or _parse_setting_yaml(base_name)
    if not base_kv:
        return []
    prefix = "bjc" if group == "causal_all" else "bjt"
    created: list[str] = []
    for key, values in HYPER_KNOBS:
        for val in values:
            if base_kv.get(key) == val:
                continue
            name = f"{prefix}-h-{_slug(key, val)}"
            if len(name) > 72:
                name = f"{prefix}-h-{_slug(key, val)[:40]}-x{abs(hash(base_name + key + val)) % 10000}"
            note = f"hyper minority probe on {base_name}; seed=0"
            if _write(name, base_kv, {key: val}, note):
                created.append(name)
            if len(created) >= max_new:
                return created
    return created


def generate_batch(group: str = "train", max_new: int = 16) -> list[str]:
    methods = max(1, int(round(max_new * (1.0 - HYPER_BUDGET_FRAC))))
    created = generate_structural_batch(group=group, max_new=methods)
    if len(created) >= max_new:
        return created[:max_new]
    created.extend(generate_hyper_batch(group=group, max_new=max_new - len(created)))
    return created[:max_new]


def pct_vs_sthgcn(a1: float, a5: float, n5: float) -> tuple[float, float, float]:
    return tuple((x / t - 1.0) * 100.0 for x, t in zip((a1, a5, n5), STHGCN))


def _xov_recipe_key(setting: str) -> str:
    """Collapse timed suffixes so each xov recipe counts once."""
    name = setting or ""
    name = re.sub(r"-w\d+$", "", name)
    name = re.sub(r"-r\d+.*$", "", name)
    # strip trailing wave digits glued onto tag: ...-v1-r0014156 already handled
    return name


def list_designed_pending(group: str = "train", max_n: int = 24) -> list[str]:
    """Existing unfinished designed settings (magbal control + one yaml per xov)."""
    from scripts.run_all import is_xattn_pure_climb_setting

    control = ensure_xattn_pure_control(group=group)
    out: list[str] = []
    if control and (CFG / f"{control}.yaml").is_file():
        out.append(control)
    # Prefer stable tags (no -w/-r); keep at most one yaml per recipe key.
    # t450u magbal base tag is xattnpuremagbalv1; keep legacy xattnpurebasev1 for drain.
    stable: list[str] = []
    timed: list[str] = []
    for pattern in (
        "bjt-m-xattnpuremagbalsurdmoerankfusev1-xov-*.yaml",
        "bjt-m-xattnpuremagbalsurdmoe*-xov-*.yaml",
        "bjt-m-xattnpuremagbalv1-xov-*.yaml",
        "bjt-m-xattnpurebasev1-xov-*.yaml",
        "bjt-m-xattnpure*-xov-*.yaml",
    ):
        for path in sorted(CFG.glob(pattern)):
            name = path.stem
            if not is_xattn_pure_climb_setting(name):
                continue
            if re.search(r"-w\d+$", name) or re.search(r"-r\d+", name):
                timed.append(name)
            else:
                stable.append(name)
    seen_keys: set[str] = set()
    for name in stable + timed:
        key = _xov_recipe_key(name)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        out.append(name)
        if len(out) >= max_n:
            break
    # Ablations near the end of the designed set (if present).
    for abl in (
        XATTN_PURE_SURDMOE if group == "train" else "bjc-xattn-pure-magbal-surdmoe-v1",
        XATTN_PURE_MAGBAL if group == "train" else "bjc-xattn-pure-magbal-v1",
        XATTN_PURE_NOMAGBAL if group == "train" else "bjc-xattn-pure-nomagbal-v1",
    ):
        if len(out) < max_n and (CFG / f"{abl}.yaml").is_file() and abl not in out:
            out.append(abl)
    return out[:max_n]


def generate_never_dry(group: str = "train", max_new: int = 48) -> list[str]:
    """t447u: unique designed overlays on pure-xattn; no timed refill spam.

    Create missing stable overlays first, then fill from one-per-recipe pending.
    Callers should write_design_gaps when nothing new can be invented.
    """
    created = generate_seq_synergy_pure_batch(group=group, max_new=max_new)
    pending = list_designed_pending(group=group, max_n=max_new)
    out: list[str] = []
    for s in created + pending:
        if s not in out:
            out.append(s)
        if len(out) >= max_new:
            break
    return out[:max_new]


def generate_stability_batch(group: str = "train", max_new: int = 24) -> list[str]:
    return generate_structural_batch(group=group, max_new=max_new)


if __name__ == "__main__":
    for g in ("train",):
        lead = pick_lead(g)
        bases = pick_top_bases(g, n=TOP_BASES_N)
        print(g, "lead", lead["setting"], lead.get("a1"))
        print("bases", [b["setting"] for b in bases])
        created = generate_batch(g, max_new=12)
        print("created", created)
