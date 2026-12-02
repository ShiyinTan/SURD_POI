"""Read configs/city.yaml and seed RNGs. The yaml is the experiment; this is not a config framework."""

import random

import numpy as np
import torch
import yaml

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


def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a mapping: {path}")
    missing = [key for key in REQUIRED if key not in cfg]
    if missing:
        raise KeyError(f"config missing {missing}")
    if cfg["user_mode"] not in ("lookup", "gnn", "none"):
        raise ValueError("user_mode must be lookup, gnn, or none")
    if cfg["train_targets"] not in ("all_prefixes",):
        raise ValueError("train_targets must be all_prefixes")
    if cfg["eval_targets"] not in ("last_only", "manifest"):
        raise ValueError("eval_targets must be last_only or manifest")
    if cfg["category_field"] not in ("venue_category_id", "venue_category_id_code"):
        raise ValueError("category_field must be venue_category_id or venue_category_id_code")
    if cfg["encoder_dim"] % cfg["attention_heads"] != 0:
        raise ValueError("encoder_dim must be divisible by attention_heads")
    if cfg["eval_targets"] == "manifest" and not cfg.get("eval_manifest"):
        raise ValueError("eval_targets manifest needs eval_manifest")
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
