# Active / common switches (in use)

Living keys for current climbs. Dead or abandoned switches stay in `docs/dead-settings-and-switches.md` — do not mix them here.

## SURD prior (t573–t576)

| Key | Default | Notes |
|---|---|---|
| `surd_prior_improved` | `false` | `true` → α=1 joint smoothing before 15-subset MI |
| `surd_prior_mode` | `legacy` | `incremental` → time-segment snapshots `prior_01…prior_K.npz` |
| `surd_num_segments` | `10` | only when incremental; same `target_time` never splits |
| `prior_cutoff_quantile` | `0.8` | **ignored** when `surd_prior_mode=incremental` |

Improved ⊥ mode: both can combine. Incremental re-smooths from **raw** cumulative counts only.

## XAttn PPT (setting `*-xattn-ppt.yaml`)

| Key | PPT value | Notes |
|---|---|---|
| `synergy_seq_mode` | `xattn` | history XAttn (v2 layout) |
| `surd_moe_mode` | `both` | bilateral chunked routing train+eval |
| `surd_history_index` | ppt: `output_id` (global default `input_id`) | hist teacher lookup: drop PAD/UNK, ID−2 |
| `surd_loss_mode` | `us_red` | replaces 26-d KL; keep `kl` for old runs |
| `surd_us_weight` / `surd_red_weight` | `1.0` | allow `0`; raw+weighted logged on model |
| `lambda_surd` | (unchanged) | scales whole US+Red (or KL) term |
| `surd_eval_mode` | `model_forward` | `model(batch)` scores; skip plain dot+duplicate signal |
| `logit_fuse_mode` | `norm_sum` | with `logit_fuse_norm: zscore` |
| `logit_fuse_w_softmax` | `true` | learnable 0.5/0.5 content↔signal weights |

Old RankFuse xattn settings are untouched. Global defaults stay OFF; only `configs/<city>/<city>-xattn-ppt.yaml` opens the ppt bundle.

## Train start (after prepare)

```bash
python3 scripts/prepare.py --config configs/beijing/beijing-xattn-ppt.yaml --out results/beijing/beijing-xattn-ppt
python3 scripts/train.py --config configs/beijing/beijing-xattn-ppt.yaml --data results/beijing/beijing-xattn-ppt
```

Same pattern for `tokyo`, `bandung`, … (15 cities).
