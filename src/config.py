"""Read a run yaml and seed RNGs.

configs/city.yaml is the global base. configs/<city>/base.yaml replaces the
city identity. configs/<city>/<setting>.yaml is one experiment on that city.
A yaml that is not inside configs/<city>/ is used as written.
"""

import random
from pathlib import Path

import numpy as np
import torch
import yaml

from src.data.signals import EMBED_FUSION_FLAGS, SIGNAL_FLAGS

REQUIRED = (
    "dataset_id",
    "dataset_config",
    "city",
    "category_field",
    "utc_offset_hours",
    "train_targets",
    "eval_targets",
    "trust_row_order",
    "max_history",
    "encoder_dim",
    "encoder_layers",
    "attention_heads",
    "ffn_dim",
    "interaction_dim",
    "user_dim",
    "user_mode",
    "output_dim",
    "lambda_surd",
    "batch_size",
    "lr",
    "epochs",
    "seed",
    "topk",
    "score_chunk",
    "prior_cutoff_quantile",
    "kappa_n",
    "kappa_I",
    "n_clusters",
    "id_hash_dim",
    "summary_decay",
    "kmeans_iters",
    "hash_seed",
    "head_quantile",
)


def _read_mapping(path):
    with open(path, encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"config must be a mapping: {path}")
    return loaded


def _overlay_city(path, raw):
    """Merge the global base and the city base when path is configs/<city>/<file>.yaml."""
    path = Path(path)
    if path.parent.parent.name != "configs":
        return raw
    global_path = path.parent.parent / "city.yaml"
    if not global_path.is_file():
        return raw
    cfg = _read_mapping(global_path)
    if path.name == "base.yaml":
        return {**cfg, **raw}
    base_path = path.parent / "base.yaml"
    if not base_path.is_file():
        raise KeyError(f"missing {base_path}")
    return {**cfg, **_read_mapping(base_path), **raw}


def load_config(path):
    cfg = _overlay_city(path, _read_mapping(path))
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise KeyError(f"config missing {missing}")
    if cfg["user_mode"] not in ("lookup", "gnn", "none"):
        raise ValueError("user_mode must be lookup, gnn, or none")
    if "user_gnn_dim" in cfg:
        dim = cfg["user_gnn_dim"]
        if isinstance(dim, bool) or int(dim) < 1:
            raise ValueError("user_gnn_dim must be an integer >= 1")
    if "user_gnn_hops" in cfg:
        hops = cfg["user_gnn_hops"]
        if isinstance(hops, bool) or int(hops) < 0:
            raise ValueError("user_gnn_hops must be an integer >= 0")
    if "user_gnn_min_overlap" in cfg:
        overlap = cfg["user_gnn_min_overlap"]
        if isinstance(overlap, bool) or int(overlap) < 1:
            raise ValueError("user_gnn_min_overlap must be an integer >= 1")
    if "user_gnn_seed" in cfg:
        gnn_seed = cfg["user_gnn_seed"]
        if isinstance(gnn_seed, bool) or int(gnn_seed) < 0:
            raise ValueError("user_gnn_seed must be an integer >= 0")
    if cfg["train_targets"] not in ("all_prefixes",):
        raise ValueError("train_targets must be all_prefixes")
    if cfg["eval_targets"] not in ("last_only", "manifest"):
        raise ValueError("eval_targets must be last_only or manifest")
    if cfg["category_field"] not in ("venue_category_id", "venue_category_id_code"):
        raise ValueError("category_field must be venue_category_id or venue_category_id_code")
    if cfg["encoder_dim"] % cfg["attention_heads"] != 0:
        raise ValueError("encoder_dim must be divisible by attention_heads")
    if "encoder_readout_mode" in cfg:
        rmode = str(cfg["encoder_readout_mode"]).lower()
        if rmode not in {
            "last",
            "last_valid",
            "none",
            "off",
            "false",
            "",
            "mean",
            "avg",
            "average",
            "attn",
            "attention",
            "multi",
            "lma",
            "last_mean_attn",
            "lastk_mean",
            "recent_mean",
            "lastk_attn",
            "recent_attn",
        }:
            raise ValueError(
                "encoder_readout_mode must be last|mean|attn|multi|lastk_mean|lastk_attn"
            )
    if "encoder_readout_k" in cfg:
        rk = cfg["encoder_readout_k"]
        if isinstance(rk, bool) or int(rk) < 1:
            raise ValueError("encoder_readout_k must be an integer >= 1")
    if "encoder_time_gap_pos" in cfg and not isinstance(cfg["encoder_time_gap_pos"], bool):
        raise ValueError("encoder_time_gap_pos must be true or false")
    if "synergy_seq_mode" in cfg:
        ssm = str(cfg["synergy_seq_mode"]).lower()
        if ssm not in {"off", "none", "false", "", "0", "xattn", "cross", "crossattn", "on", "true"}:
            raise ValueError("synergy_seq_mode must be off|xattn")
    if "synergy_seq_kv_mode" in cfg:
        kvm = str(cfg["synergy_seq_kv_mode"]).lower()
        if kvm not in {"sum", "add", "concat", "cat"}:
            raise ValueError("synergy_seq_kv_mode must be sum|concat")
    for flag in (
        "synergy_seq_causal",
        "synergy_seq_mix_prod",
        "synergy_seq_use_type_emb",
        "synergy_seq_pure",
        "synergy_seq_post_ffn",
        "surd_block_gate_sparsemax",
    ):
        if flag in cfg and not isinstance(cfg[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    if "synergy_seq_q_mode" in cfg:
        qm = str(cfg["synergy_seq_q_mode"]).lower()
        if qm not in {"first", "prefer_p", "fixed_p", "p_first"}:
            raise ValueError("synergy_seq_q_mode must be first|prefer_p")
    if "synergy_seq_dropout" in cfg and float(cfg["synergy_seq_dropout"]) < 0.0:
        raise ValueError("synergy_seq_dropout must be >= 0")
    for key in ("synergy_seq_heads", "synergy_seq_max_len", "surd_block_gate_topk"):
        if key in cfg:
            val = cfg[key]
            if isinstance(val, bool) or int(val) < 0:
                raise ValueError(f"{key} must be an integer >= 0")
    if "surd_block_gate_mode" in cfg:
        gm = str(cfg["surd_block_gate_mode"]).lower()
        if gm not in {
            "none",
            "off",
            "false",
            "",
            "learnable",
            "learned",
            "pred_surd",
            "predicted",
            "surd_pred",
            "teacher_global",
            "teacher",
            "surd_teacher",
            "teacher_hist",
            "hist_teacher",
            "surd_hist",
        }:
            raise ValueError(
                "surd_block_gate_mode must be none|learnable|pred_surd|"
                "teacher_global|teacher_hist"
            )
    if "surd_block_gate_temp" in cfg and float(cfg["surd_block_gate_temp"]) <= 0.0:
        raise ValueError("surd_block_gate_temp must be positive")
    if cfg["eval_targets"] == "manifest" and not cfg.get("eval_manifest"):
        raise ValueError("eval_targets manifest needs eval_manifest")
    for flag in SIGNAL_FLAGS:
        if flag in cfg and not isinstance(cfg[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    for flag in EMBED_FUSION_FLAGS:
        if flag in cfg and not isinstance(cfg[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    if "use_user_graph_embed" in cfg and not isinstance(cfg["use_user_graph_embed"], bool):
        raise ValueError("use_user_graph_embed must be true or false")
    if cfg.get("use_user_graph_embed") and cfg.get("user_mode", "lookup") != "lookup":
        raise ValueError("use_user_graph_embed requires user_mode lookup")
    if "user_graph_embed_topk" in cfg:
        topk = cfg["user_graph_embed_topk"]
        if isinstance(topk, bool) or int(topk) < 1:
            raise ValueError("user_graph_embed_topk must be an integer >= 1")
    if "user_graph_embed_min_shared" in cfg:
        shared = cfg["user_graph_embed_min_shared"]
        if isinstance(shared, bool) or int(shared) < 1:
            raise ValueError("user_graph_embed_min_shared must be an integer >= 1")
    if "user_graph_embed_gamma" in cfg:
        gamma = float(cfg["user_graph_embed_gamma"])
        if not 0.0 < gamma <= 1.0:
            raise ValueError("user_graph_embed_gamma must be in (0, 1]")
    if "embed_topk" in cfg:
        topk = cfg["embed_topk"]
        if isinstance(topk, bool) or int(topk) < 1:
            raise ValueError("embed_topk must be an integer >= 1")
    if "loc_cell_deg" in cfg and float(cfg["loc_cell_deg"]) <= 0.0:
        raise ValueError("loc_cell_deg must be positive")
    if cfg.get("test_context", "train") not in ("train", "train_val", "causal_all"):
        raise ValueError("test_context must be train, train_val, or causal_all")
    mode = cfg.get("causal_train_val_mode", "include_all")
    if mode not in ("strict_time", "include_all"):
        raise ValueError("causal_train_val_mode must be strict_time or include_all")
    if "causal_apply_to_train" in cfg and not isinstance(cfg["causal_apply_to_train"], bool):
        raise ValueError("causal_apply_to_train must be true or false")
    if cfg.get("causal_index_scope", "all") not in ("all", "train"):
        raise ValueError("causal_index_scope must be all or train")
    if "causal_widen_history" in cfg and not isinstance(cfg["causal_widen_history"], bool):
        raise ValueError("causal_widen_history must be true or false")
    if "time_popularity_alpha" in cfg and float(cfg["time_popularity_alpha"]) < 0.0:
        raise ValueError("time_popularity_alpha must be >= 0")
    if "remove_unseen_user_poi" in cfg and not isinstance(cfg["remove_unseen_user_poi"], bool):
        raise ValueError("remove_unseen_user_poi must be true or false")
    if cfg.get("select_by", "test") not in ("val", "test"):
        raise ValueError("select_by must be val or test")
    if cfg.get("select_metric", "recall@1") not in (
        "ndcg@10",
        "ndcg@5",
        "recall@1",
        "recall@5",
        "composite",
        "blend_top5",
        "acc_ndcg_blend",
    ):
        raise ValueError(
            "select_metric must be ndcg@10, ndcg@5, recall@1, recall@5, or composite"
        )
    for key in ("select_w_a1", "select_w_a5", "select_w_n5"):
        if key in cfg and float(cfg[key]) < 0.0:
            raise ValueError(f"{key} must be >= 0")
    if "protocol" in cfg and (not isinstance(cfg["protocol"], str) or not cfg["protocol"].strip()):
        raise ValueError("protocol must be a non-empty string")
    if "freeze_signal_scales" in cfg and not isinstance(cfg["freeze_signal_scales"], bool):
        raise ValueError("freeze_signal_scales must be true or false")
    if cfg.get("scale_init") not in (None, {}) and not isinstance(cfg.get("scale_init"), dict):
        raise ValueError("scale_init must be a mapping of flag to number")
    if "eval_test_every_epoch" in cfg and not isinstance(cfg["eval_test_every_epoch"], bool):
        raise ValueError("eval_test_every_epoch must be true or false")
    if "repeat_decay" in cfg and not 0.0 < float(cfg["repeat_decay"]) <= 1.0:
        raise ValueError("repeat_decay must be in (0, 1]")
    if "distance_km" in cfg and float(cfg["distance_km"]) <= 0.0:
        raise ValueError("distance_km must be positive")
    if "multihop_hops" in cfg and int(cfg["multihop_hops"]) < 2:
        raise ValueError("multihop_hops must be >= 2")
    if "multihop_norm_hops" in cfg:
        hops = cfg["multihop_norm_hops"]
        if isinstance(hops, bool) or int(hops) < 2 or int(hops) > 3:
            raise ValueError("multihop_norm_hops must be an integer in [2, 3]")
    if "multihop_norm_gamma" in cfg:
        gamma = float(cfg["multihop_norm_gamma"])
        if not 0.0 < gamma <= 1.0:
            raise ValueError("multihop_norm_gamma must be in (0, 1]")
    if "early_stop_patience" in cfg:
        patience = cfg["early_stop_patience"]
        if isinstance(patience, bool) or int(patience) < 0:
            raise ValueError("early_stop_patience must be an integer >= 0")
    if "epochs" in cfg:
        epochs = cfg["epochs"]
        if isinstance(epochs, bool) or int(epochs) < 1:
            raise ValueError("epochs must be an integer >= 1")
    if "collab_min_overlap" in cfg:
        overlap = cfg["collab_min_overlap"]
        if isinstance(overlap, bool) or int(overlap) < 1:
            raise ValueError("collab_min_overlap must be an integer >= 1")
    if "session_gap_hours" in cfg and float(cfg["session_gap_hours"]) <= 0.0:
        raise ValueError("session_gap_hours must be positive")
    if "knn_m" in cfg:
        knn_m = cfg["knn_m"]
        if isinstance(knn_m, bool) or int(knn_m) < 1:
            raise ValueError("knn_m must be an integer >= 1")
    if "shrink_alpha" in cfg and float(cfg["shrink_alpha"]) < 0.0:
        raise ValueError("shrink_alpha must be >= 0")
    if "ppr_alpha" in cfg:
        alpha = float(cfg["ppr_alpha"])
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("ppr_alpha must be in [0, 1]")
    if "ppr_iters" in cfg:
        iters = cfg["ppr_iters"]
        if isinstance(iters, bool) or int(iters) < 1:
            raise ValueError("ppr_iters must be an integer >= 1")
    if "trans_decay_hours" in cfg and float(cfg["trans_decay_hours"]) <= 0.0:
        raise ValueError("trans_decay_hours must be positive")
    if "user_multihop_hops" in cfg:
        hops = cfg["user_multihop_hops"]
        if isinstance(hops, bool) or int(hops) < 2:
            raise ValueError("user_multihop_hops must be an integer >= 2")
    if "dropout" in cfg:
        dropout = float(cfg["dropout"])
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
    if "weight_decay" in cfg and float(cfg["weight_decay"]) < 0.0:
        raise ValueError("weight_decay must be >= 0")
    if "label_smoothing" in cfg:
        ls = float(cfg["label_smoothing"])
        if not 0.0 <= ls < 1.0:
            raise ValueError("label_smoothing must be in [0, 1)")
    if "logit_temp" in cfg and float(cfg["logit_temp"]) <= 0.0:
        raise ValueError("logit_temp must be positive")
    if "rec_loss_mode" in cfg:
        rlm = str(cfg["rec_loss_mode"]).lower()
        if rlm not in {
            "ce",
            "softmax",
            "full_ce",
            "xent",
            "bpr",
            "bpr_sampled",
            "bpr_hard",
            "hard_bpr",
            "sampled_softmax",
            "ss",
            "infonce_rec",
            "nce",
            "listnet",
            "margin",
            "hinge",
            "pairwise_margin",
            "ce_bpr",
            "listwise_mix",
            "hybrid",
            "ce_hinge",
            "ce_margin",
            "ss_hinge",
            "focal",
            "focal_ce",
            "cosface",
            "am_softmax",
            "amsoftmax",
            "approx_ndcg",
            "approxndcg",
            "softmax_ndcg",
            "ce_listnet",
            "ce_listwise",
            "ss_topk_hinge",
            "listnet_hinge",
            "approx_ndcg5",
            "approxndcg5",
            "lambdarank5",
            "lambda_rank5",
            "listnet_hard",
        }:
            raise ValueError(
                "rec_loss_mode must be ce|bpr|bpr_hard|sampled_softmax|listnet|"
                "margin|ce_bpr|ce_hinge|focal|cosface|approx_ndcg|"
                "ce_listnet|ss_topk_hinge|approx_ndcg5|lambdarank5|listnet_hard"
            )
    if "rec_n_neg" in cfg:
        nn = cfg["rec_n_neg"]
        if isinstance(nn, bool) or int(nn) < 1:
            raise ValueError("rec_n_neg must be an integer >= 1")
    if "rec_margin" in cfg and float(cfg["rec_margin"]) < 0.0:
        raise ValueError("rec_margin must be >= 0")
    if "rec_mix_alpha" in cfg:
        a = float(cfg["rec_mix_alpha"])
        if not 0.0 <= a <= 1.0:
            raise ValueError("rec_mix_alpha must be in [0, 1]")
    if "rec_focal_gamma" in cfg and float(cfg["rec_focal_gamma"]) < 0.0:
        raise ValueError("rec_focal_gamma must be >= 0")
    for flag in ("use_surd_cand_bias", "use_surd_hist_token"):
        if flag in cfg and not isinstance(cfg[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    if "surd_hist_token_targets" in cfg:
        tgt = str(cfg["surd_hist_token_targets"]).lower()
        if tgt not in {"p", "poi", "p_only", "all", "pctl"}:
            raise ValueError("surd_hist_token_targets must be p|all")
    if "surd_moe_mode" in cfg:
        sm = str(cfg["surd_moe_mode"]).lower()
        if sm not in {
            "none",
            "off",
            "false",
            "",
            "0",
            "sample",
            "hist",
            "candidate",
            "cand",
            "both",
            "sample_cand",
            "all",
        }:
            raise ValueError("surd_moe_mode must be none|sample|candidate|both")
    if "surd_moe_temp" in cfg and float(cfg["surd_moe_temp"]) <= 0.0:
        raise ValueError("surd_moe_temp must be positive")
    if "surd_moe_cand_separate" in cfg and not isinstance(cfg["surd_moe_cand_separate"], bool):
        raise ValueError("surd_moe_cand_separate must be true or false")
    if "surd_moe_pool" in cfg:
        sp = str(cfg["surd_moe_pool"]).lower()
        if sp not in {"mean", "avg", "average", "attn", "attention"}:
            raise ValueError("surd_moe_pool must be mean|attn")
    for key in ("surd_moe_lb_weight", "surd_moe_zloss_weight"):
        if key in cfg and float(cfg[key]) < 0.0:
            raise ValueError(f"{key} must be >= 0")
    if "surd_prior_improved" in cfg and not isinstance(cfg["surd_prior_improved"], bool):
        raise ValueError("surd_prior_improved must be true or false")
    for key in ("use_stay_residual", "use_personal_timed", "use_nbhd_transition"):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")
    if "personal_timed_hour_window" in cfg:
        w = cfg["personal_timed_hour_window"]
        if isinstance(w, bool) or int(w) < 0:
            raise ValueError("personal_timed_hour_window must be an integer >= 0")
    if "stay_pair_loss_weight" in cfg and float(cfg["stay_pair_loss_weight"]) < 0.0:
        raise ValueError("stay_pair_loss_weight must be >= 0")
    if bool(cfg.get("use_nbhd_transition", False)):
        # Second-priority: keep off unless evidence justifies enabling.
        pass
    if "surd_prior_mode" in cfg:
        spm = str(cfg["surd_prior_mode"]).lower()
        if spm not in {"legacy", "static", "incremental", "incr", "snapshot", "segments"}:
            raise ValueError("surd_prior_mode must be legacy|incremental")
    if "surd_num_segments" in cfg:
        ns = cfg["surd_num_segments"]
        if isinstance(ns, bool) or int(ns) < 1:
            raise ValueError("surd_num_segments must be an integer >= 1")
    if "surd_loss_mode" in cfg:
        slm = str(cfg["surd_loss_mode"]).lower()
        if slm not in {"kl", "legacy", "us_red", "us+red", "usred"}:
            raise ValueError("surd_loss_mode must be kl|us_red")
    for key in ("surd_us_weight", "surd_red_weight"):
        if key in cfg and float(cfg[key]) < 0.0:
            raise ValueError(f"{key} must be >= 0")
    if "surd_history_index" in cfg:
        shi = str(cfg["surd_history_index"]).lower()
        if shi not in {"output_id", "output", "id_minus_2", "minus2", "input_id", "input", "legacy"}:
            raise ValueError("surd_history_index must be output_id|input_id")
    if "surd_eval_mode" in cfg:
        sem = str(cfg["surd_eval_mode"]).lower()
        if sem not in {"legacy", "dot", "model_forward", "forward", "model"}:
            raise ValueError("surd_eval_mode must be legacy|model_forward")
    if "contrastive_weight" in cfg and float(cfg["contrastive_weight"]) < 0.0:
        raise ValueError("contrastive_weight must be >= 0")
    if "contrastive_temp" in cfg and float(cfg["contrastive_temp"]) <= 0.0:
        raise ValueError("contrastive_temp must be positive")
    if "traj_aug" in cfg:
        mode = str(cfg["traj_aug"]).lower()
        if mode not in {"none", "off", "false", "mask", "crop", "reorder", "dropout"}:
            raise ValueError("traj_aug must be none|mask|crop|reorder|dropout")
    if "traj_aug_p" in cfg:
        p = float(cfg["traj_aug_p"])
        if not 0.0 <= p < 1.0:
            raise ValueError("traj_aug_p must be in [0, 1)")
    if "use_ema" in cfg and not isinstance(cfg["use_ema"], bool):
        raise ValueError("use_ema must be true or false")
    if "ema_decay" in cfg:
        decay = float(cfg["ema_decay"])
        if not 0.0 < decay < 1.0:
            raise ValueError("ema_decay must be in (0, 1)")
    if "use_swa" in cfg and not isinstance(cfg["use_swa"], bool):
        raise ValueError("use_swa must be true or false")
    if "swa_start_frac" in cfg:
        frac = float(cfg["swa_start_frac"])
        if not 0.0 <= frac < 1.0:
            raise ValueError("swa_start_frac must be in [0, 1)")
    if "hard_neg_weight" in cfg and float(cfg["hard_neg_weight"]) < 0.0:
        raise ValueError("hard_neg_weight must be >= 0")
    if "hard_neg_k" in cfg:
        hk = cfg["hard_neg_k"]
        if isinstance(hk, bool) or int(hk) < 1:
            raise ValueError("hard_neg_k must be an integer >= 1")
    for key in ("aux_cat_weight", "aux_loc_weight", "aux_time_weight"):
        if key in cfg and float(cfg[key]) < 0.0:
            raise ValueError(f"{key} must be >= 0")
    if "aux_loc_bins" in cfg:
        bins = cfg["aux_loc_bins"]
        if isinstance(bins, bool) or int(bins) < 2:
            raise ValueError("aux_loc_bins must be an integer >= 2")
    if "fusion_mode" in cfg:
        mode = str(cfg["fusion_mode"]).lower()
        if mode not in {"none", "off", "false", "gate", "residual", "film"}:
            raise ValueError("fusion_mode must be none|gate|residual|film")
    if "graph_edge_dropout" in cfg:
        ged = float(cfg["graph_edge_dropout"])
        if not 0.0 <= ged < 1.0:
            raise ValueError("graph_edge_dropout must be in [0, 1)")
    if "signal_fusion_mode" in cfg:
        mode = str(cfg["signal_fusion_mode"]).lower()
        if mode not in {"sum", "query_gate", "query_moe", "full_softmax", "softmax"}:
            raise ValueError(
                "signal_fusion_mode must be sum|query_gate|query_moe|full_softmax"
            )
    for key in (
        "use_signal_bilinear",
        "use_signal_query_scale",
        "use_signal_feature_norm",
        "use_signal_film",
        "use_signal_per_temp",
        "use_logit_head_gate",
        "use_logit_pathways",
        "use_logit_residual_scale",
        "logit_mlp_glu",
        "use_soft_knn",
        "use_learnable_soft_knn",
        "use_learnable_distance_temp",
        "use_soft_signal_moe",
        "use_soft_embed_topk",
        "use_soft_user_graph",
        "use_soft_hard_neg",
        "use_dot_logit_scale",
    ):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")
    if "distance_kernel_mode" in cfg:
        mode = str(cfg["distance_kernel_mode"]).lower()
        if mode not in {"exp", "exponential", "gaussian", "gauss", "rbf", "sigmoid"}:
            raise ValueError("distance_kernel_mode must be exp|gaussian|sigmoid")
    if "soft_knn_mode" in cfg:
        mode = str(cfg["soft_knn_mode"]).lower()
        if mode not in {"softmax", "full_softmax", "sm", "sigmoid"}:
            raise ValueError("soft_knn_mode must be softmax|sigmoid")
    for key in (
        "soft_knn_temp",
        "soft_knn_tau",
        "distance_sigmoid_tau",
        "distance_sigmoid_temp",
        "soft_embed_temp",
        "soft_user_graph_temp",
        "soft_hard_neg_temp",
    ):
        if key in cfg and float(cfg[key]) <= 0.0:
            raise ValueError(f"{key} must be positive")
    if "signal_feature_transform" in cfg:
        xform = str(cfg["signal_feature_transform"]).lower()
        if xform not in {"none", "off", "false", "", "softplus", "log1p"}:
            raise ValueError("signal_feature_transform must be none|softplus|log1p")
    if "signal_feature_norm_mode" in cfg:
        nmode = str(cfg["signal_feature_norm_mode"]).lower()
        if nmode not in {
            "rms",
            "zscore",
            "z",
            "standard",
            "rank",
            "rank_norm",
            "none",
            "off",
            "false",
            "",
        }:
            raise ValueError("signal_feature_norm_mode must be rms|zscore|rank")
    if "signal_dot_align_mode" in cfg:
        amode = str(cfg["signal_dot_align_mode"]).lower()
        if amode not in {
            "none",
            "off",
            "false",
            "",
            "std",
            "std_match",
            "std_norm",
            "layernorm",
            "ln",
            "temperature",
            "temp",
            "learnable_temp",
        }:
            raise ValueError(
                "signal_dot_align_mode must be none|std_match|layernorm|temperature"
            )
    if "signal_scale_init" in cfg and not isinstance(cfg["signal_scale_init"], (int, float)):
        raise ValueError("signal_scale_init must be a number")
    if "query_pre_scale" in cfg and float(cfg["query_pre_scale"]) <= 0.0:
        raise ValueError("query_pre_scale must be positive")
    if "w_init_std" in cfg and float(cfg["w_init_std"]) <= 0.0:
        raise ValueError("w_init_std must be positive")
    if "synergy_fuse_mode" in cfg:
        smode = str(cfg["synergy_fuse_mode"]).lower()
        if smode not in {
            "prod",
            "product",
            "mul",
            "",
            "attn",
            "selfattn",
            "xattn",
            "crossattn",
            "bilinear",
            "tucker",
            "mlp",
            "softmax",
            "softmax_mix",
            "mix",
            "prod_attn",
        }:
            raise ValueError(
                "synergy_fuse_mode must be prod|attn|xattn|bilinear|mlp|softmax_mix|prod_attn"
            )
    if "history_width_profile" in cfg:
        profile = str(cfg["history_width_profile"]).lower()
        if profile not in {
            "none",
            "null",
            "default",
            "off",
            "false",
            "",
            "sota",
            "beijing_sota",
            "triples16",
            "higher16",
            "uniform16",
            "all16",
        }:
            raise ValueError(
                "history_width_profile must be none|sota|triples16|uniform16"
            )
    for key in ("synergy_attn_heads", "synergy_bilinear_rank"):
        if key in cfg:
            val = cfg[key]
            if isinstance(val, bool) or int(val) < 1:
                raise ValueError(f"{key} must be an integer >= 1")
    if "synergy_prod_attn_gate_init" in cfg and not isinstance(
        cfg["synergy_prod_attn_gate_init"], (int, float)
    ):
        raise ValueError("synergy_prod_attn_gate_init must be a number")
    if "signal_extra_temp" in cfg and float(cfg["signal_extra_temp"]) <= 0.0:
        raise ValueError("signal_extra_temp must be positive")
    if "signal_gate_temp" in cfg and float(cfg["signal_gate_temp"]) <= 0.0:
        raise ValueError("signal_gate_temp must be positive")
    if "signal_moe_top_k" in cfg:
        topk = cfg["signal_moe_top_k"]
        if isinstance(topk, bool) or int(topk) < 1:
            raise ValueError("signal_moe_top_k must be an integer >= 1")
    if "logit_expr_mode" in cfg:
        mode = str(cfg["logit_expr_mode"]).lower()
        if mode not in {
            "dot",
            "none",
            "off",
            "",
            "candidate_mlp",
            "ncf",
            "pathway_mlp",
            "cross_attn",
        }:
            raise ValueError(
                "logit_expr_mode must be dot|candidate_mlp|ncf|pathway_mlp|cross_attn"
            )
    if "logit_pathway_fuse" in cfg:
        fuse = str(cfg["logit_pathway_fuse"]).lower()
        if fuse not in {"sum", "mlp"}:
            raise ValueError("logit_pathway_fuse must be sum|mlp")
    for key in ("logit_mlp_hidden", "logit_n_heads", "logit_moe_experts", "logit_cross_attn_heads", "logit_max_signals"):
        if key in cfg:
            val = cfg[key]
            if isinstance(val, bool) or int(val) < 0:
                raise ValueError(f"{key} must be a non-negative integer")
    if "logit_fuse_mode" in cfg:
        lf = str(cfg["logit_fuse_mode"]).lower()
        if lf not in {
            "",
            "none",
            "off",
            "false",
            "sum",
            "add",
            "soft_rrf",
            "softrrf",
            "rrf",
            "soft_logrank",
            "softlogrank",
            "logrank",
            "norm_sum",
            "normsum",
            "twostage",
            "two_stage",
            "recall_rerank",
            "rankfuse",
            "scale_rrf",
            "anti_swallow",
        }:
            raise ValueError(
                "logit_fuse_mode must be sum|rankfuse|soft_rrf|soft_logrank|norm_sum|twostage"
            )
    if "logit_fuse_phi" in cfg:
        phi = str(cfg["logit_fuse_phi"]).lower()
        if phi not in {"rrf", "reciprocal", "log", "logrank", "neglog", "-log", "inv", "one_over"}:
            raise ValueError("logit_fuse_phi must be rrf|logrank|inv")
    for key in (
        "logit_fuse_out_temp",
        "logit_fuse_tau_start",
        "logit_fuse_tau_end",
    ):
        if key in cfg and float(cfg[key]) <= 0.0:
            raise ValueError(f"{key} must be positive")
    if "logit_fuse_tau_anneal_epochs" in cfg:
        ep = cfg["logit_fuse_tau_anneal_epochs"]
        if isinstance(ep, bool) or int(ep) < 0:
            raise ValueError("logit_fuse_tau_anneal_epochs must be an integer >= 0")
    if "logit_fuse_residual" in cfg and float(cfg["logit_fuse_residual"]) < 0.0:
        raise ValueError("logit_fuse_residual must be >= 0")
    for key in (
        "logit_fuse_scale_invariant",
        "logit_fuse_w_softmax",
    ):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")
    if "logit_fuse_norm" in cfg:
        nmode = str(cfg["logit_fuse_norm"]).lower()
        if nmode not in {
            "log_softmax",
            "logsoftmax",
            "ls",
            "softmax",
            "zscore",
            "z",
            "standard",
            "quantile",
            "cdf",
            "rank_cdf",
        }:
            raise ValueError(
                "logit_fuse_norm must be log_softmax|softmax|zscore|quantile"
            )
    if "logit_fuse_tau" in cfg and float(cfg["logit_fuse_tau"]) <= 0.0:
        raise ValueError("logit_fuse_tau must be positive")
    if "logit_fuse_rrf_k" in cfg and float(cfg["logit_fuse_rrf_k"]) < 0.0:
        raise ValueError("logit_fuse_rrf_k must be >= 0")
    if "logit_fuse_topk" in cfg:
        topk = cfg["logit_fuse_topk"]
        if isinstance(topk, bool) or int(topk) < 1:
            raise ValueError("logit_fuse_topk must be an integer >= 1")
    if "topk_rerank" in cfg and not isinstance(cfg["topk_rerank"], bool):
        raise ValueError("topk_rerank must be true or false")
    if "topk_rerank_k" in cfg:
        rk = cfg["topk_rerank_k"]
        if isinstance(rk, bool) or int(rk) < 1:
            raise ValueError("topk_rerank_k must be an integer >= 1")
    if "topk_rerank_mix" in cfg:
        mix = float(cfg["topk_rerank_mix"])
        if not 0.0 <= mix <= 1.0:
            raise ValueError("topk_rerank_mix must be in [0, 1]")
    if "logit_fuse_chunk" in cfg:
        chunk = cfg["logit_fuse_chunk"]
        if isinstance(chunk, bool) or int(chunk) < 1:
            raise ValueError("logit_fuse_chunk must be an integer >= 1")
    if "logit_fuse_balanced" in cfg:
        balanced = str(cfg["logit_fuse_balanced"] or "off").lower()
        if balanced not in {
            "",
            "off",
            "none",
            "false",
            "0",
            "zscore",
            "z",
            "std",
            "std_norm",
            "magbal",
            "std_match",
            "logsoftmax",
            "log_softmax",
        }:
            raise ValueError(
                "logit_fuse_balanced must be off|zscore|std|magbal|logsoftmax"
            )
    if "logit_fuse_rank_accel" in cfg:
        accel = str(cfg["logit_fuse_rank_accel"] or "off").lower()
        if accel not in {
            "",
            "off",
            "none",
            "false",
            "0",
            "exact",
            "equiv",
            "checkpoint",
            "topm",
            "top_m",
            "topk",
            "sampled",
            "sample",
            "listnet_sample",
            "sortwin",
            "sort",
            "window",
            "bincdf",
            "bin_cdf",
            "cdf",
            "anchor",
            "anchors",
            "quantile_anchor",
            "anchor_rand",
            "anchor_random",
            "random_anchor",
            "sortlocal",
            "localwin",
            "hardwin",
            "fastdiff",
            "pava",
            "isotonic",
            "torchsort",
        }:
            raise ValueError(
                "logit_fuse_rank_accel must be off|exact|topm|sampled|sortwin|"
                "bincdf|anchor|anchor_rand|sortlocal|fastdiff"
            )
    if "logit_fuse_rank_bins" in cfg:
        bins = cfg["logit_fuse_rank_bins"]
        if isinstance(bins, bool) or int(bins) < 2:
            raise ValueError("logit_fuse_rank_bins must be an integer >= 2")
    if "logit_fuse_rank_anchors" in cfg:
        anchors = cfg["logit_fuse_rank_anchors"]
        if isinstance(anchors, bool) or int(anchors) < 1:
            raise ValueError("logit_fuse_rank_anchors must be an integer >= 1")
    if "logit_fuse_rank_reg" in cfg and float(cfg["logit_fuse_rank_reg"]) <= 0.0:
        raise ValueError("logit_fuse_rank_reg must be positive")
    if "logit_fuse_rank_topm" in cfg:
        topm = cfg["logit_fuse_rank_topm"]
        if isinstance(topm, bool) or int(topm) < 1:
            raise ValueError("logit_fuse_rank_topm must be an integer >= 1")
    if "logit_fuse_rank_topm_src" in cfg:
        src = str(cfg["logit_fuse_rank_topm_src"] or "union").lower()
        if src not in {"union", "both", "each", "self", "own"}:
            raise ValueError("logit_fuse_rank_topm_src must be union|each")
    if "logit_fuse_rank_fill" in cfg:
        fill = str(cfg["logit_fuse_rank_fill"] or "hard").lower()
        if fill not in {"hard", "const", "constant", "m1"}:
            raise ValueError("logit_fuse_rank_fill must be hard|const")
    if "logit_fuse_rank_chunk" in cfg:
        rchunk = cfg["logit_fuse_rank_chunk"]
        if isinstance(rchunk, bool) or int(rchunk) < 1:
            raise ValueError("logit_fuse_rank_chunk must be an integer >= 1")
    if "logit_fuse_rank_window" in cfg:
        window = cfg["logit_fuse_rank_window"]
        if isinstance(window, bool) or int(window) < 1:
            raise ValueError("logit_fuse_rank_window must be an integer >= 1")
    for key in ("logit_fuse_rank_checkpoint", "logit_fuse_rank_compile"):
        if key in cfg and not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be true or false")
    if "logit_fuse_rank_amp" in cfg:
        amp = str(cfg["logit_fuse_rank_amp"] or "off").lower()
        if amp not in {"off", "none", "false", "bf16", "bfloat16", "fp16", "float16", "half"}:
            raise ValueError("logit_fuse_rank_amp must be off|bf16|fp16")
    if "logit_fuse_recall_by" in cfg:
        rb = str(cfg["logit_fuse_recall_by"]).lower()
        if rb not in {"signal", "s", "extra", "model", "a", "content", "dot"}:
            raise ValueError("logit_fuse_recall_by must be signal|model")
    if "logit_fuse_learn_w" in cfg and not isinstance(cfg["logit_fuse_learn_w"], bool):
        raise ValueError("logit_fuse_learn_w must be true or false")
    if "logit_fuse_hard_eval" in cfg and not isinstance(cfg["logit_fuse_hard_eval"], bool):
        raise ValueError("logit_fuse_hard_eval must be true or false")
    if "keep_ckpt_on_breakthrough" in cfg and not isinstance(cfg["keep_ckpt_on_breakthrough"], bool):
        raise ValueError("keep_ckpt_on_breakthrough must be true or false")
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
