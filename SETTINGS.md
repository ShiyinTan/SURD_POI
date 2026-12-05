# Settings reference

How a run is assembled:

1. `configs/city.yaml` — global defaults (signals off; STHGCN protocol keys below).
2. `configs/<city>/base.yaml` — city identity (dataset, clock, `topk`). Signals stay off.
3. `configs/<city>/<setting>.yaml` — the only place new signal flags / knobs are turned on.

Loader: `src/config.py` `load_config`. Candidate-signal tables: `src/data/signals.py`. Logit terms: `src/model/signals.py` `CandidateSignals` (each enabled flag → one learned `scale_*`, init 1 unless `scale_init` / `freeze_signal_scales`).

Tokyo (`configs/tokyo/`) is the complete setting catalog. beijing / shanghai / palembang / melbourne also have `popularity`, `signals`, `graph`, `testcontext`, `select_test`. Other cities currently ship only `base.yaml`.

---

## Global defaults (STHGCN protocol)

From `configs/city.yaml` (current climb defaults after #21):

| Key | Default | Meaning |
|---|---|---|
| `epochs` | `100` | Upper training budget. Checkpoint is best tracked metric, not last epoch. |
| `early_stop_patience` | `30` | Stop after this many epochs with **no strict rise** in the tracked metric. A tie still replaces `best.pt` and still counts. `0` runs all epochs. |
| `train_targets` | `all_prefixes` | Train: every prefix of a trail (`m` check-ins → `m−1` targets). |
| `eval_targets` | `last_only` | Val/test: only the last check-in of each trail. |
| `remove_unseen_user_poi` | `true` | Drop val/test samples whose **user** or **target POI** is absent from train (Massive-STEPS STHGCN `remove_unseen_user_poi`). Train vocab already defines the closed set; this only bites eval. Implemented in `src/data/massive_steps.py` `build_split`. |
| `protocol` | `sthgcn` | Tag written into `run.json` / climb history so older-protocol runs stay distinguishable. |
| `select_by` | `test` | Split used to pick `checkpoints/best.pt`. |
| `select_metric` | `recall@1` | Metric on that split. `recall@K` = Acc@K. |
| `eval_test_every_epoch` | `true` | Log/score test every epoch (`select_by: test` already forces this). |
| `test_context` | `train` | Test history = that test trail only. `train_val` also prepends the user's train+val check-ins before the target (and uses `signals_train_val.npz`). |
| `topk` | city base usually `[1,5,10,20]` | Ranking cutoffs (city `base.yaml` overrides the global `[5,10,20]`). |

Fair climb comparison also keeps `seed: 0`, `test_context: train`. Setting yamls may override selection keys (e.g. `probe` uses `select_by: val`).

---

## Sequence encoder and user embedding

| Piece | Config / code | Modes / notes |
|---|---|---|
| Source sequence encoder | `encoder_dim` 32, `encoder_layers` 2, `attention_heads` 4, `ffn_dim` 128, `max_history` 50 → `SourceEncoder` in `src/model/blocks.py` | Four **separate** causal Transformers for sources **P / C / T / L** (shared position table; weights not shared). Post-norm ReLU FFN; no dropout. |
| Trajectory blocks | `history_widths: null` → `DEFAULT_HISTORY_WIDTHS` (112-d) | 16 gated interaction blocks (base + singles + pairs + triples + PCTL). |
| User block | `user_dim: 16`, `user_mode`, `snapshot_dir` → `src/model/users.py` via `build_recommender` | **`lookup`** (default): trainable `Embedding`, row 0 = unknown/zero. **`none`**: always-zero user block (still 17-block query). **`gnn`**: frozen snapshot vectors + bias-free map; needs `snapshot_dir`. |
| Query / logits | `output_dim: 128` = history 112 + user 16 | `logit_y = q·W[y] + b[y]` (+ optional candidate-signal terms). |

---

## Candidate signal flags

All default **false** in `configs/city.yaml`. Feature is raw count / kernel / mass; model multiplies by a learned scale. Counts use check-ins with unix time `≤ as_of`.

| Flag | 含义（中文） | Key hyperparams (defaults) | In `all-early`? |
|---|---|---|---|
| `use_popularity` | 全局 POI 打卡次数的 log1p，刻画地点整体热度。 | — | yes |
| `use_user_popularity` | 该用户到各 POI 的历史次数 log1p（可并入当前窗口未入库访问）。 | — | yes |
| `use_user_category` | 用户对各品类的偏好次数，映射到同品类 POI。 | — | yes |
| `use_repeat` | 当前历史窗口内、按步数衰减的重访权重（再 log1p）。 | `repeat_decay` 0.5 | yes |
| `use_distance` | 相对上一有效坐标的地理核 `exp(-km / bandwidth)`。 | `distance_km` 5.0 | yes |
| `use_hour_popularity` | 在 `as_of` 的当地钟点上，各 POI 的全局打卡 log1p。 | — | yes |
| `use_category_transition` | 离开上一 POI 品类后，全局常去哪些 POI（log1p）。 | — | yes |
| `use_user_category_transition` | 同上，但只统计**该用户**离开该品类后的到达。 | — | no |
| `use_transition` | 从上一 POI 出发的全局一跳转移计数 log1p。 | — | yes |
| `use_multihop` | 在全局一跳图上从上一 POI 走 `hops` 步的质量 log1p。 | `multihop_hops` 2 | yes |
| `use_user_transition` | 该用户从上一 POI 出发的个人一跳转移。 | — | no（`all` / `habits` / `probe` 有） |
| `use_user_recency` | 距用户上次访问各 POI 的步数衰减 `decay**steps`（再 log1p）。 | `repeat_decay` 0.5 | no（`all` / `habits` / `probe` 有） |
| `use_collab` | 与当前用户共享 ≥N 个 POI 的其他用户的访问合计（不含本人）。 | `collab_min_overlap` 1 | no |
| `use_pair` | 该用户在「上上个 → 上一个」有序对之后的到达计数。 | — | no |
| `use_tfidf` | `log1p(用户次数) − log1p(全局次数)`，突出相对独特的地点。 | — | no |
| `use_how` | 用户在 `as_of` 的「星期×小时」桶（0..167）内的 POI 访问 log1p。 | — | no |
| `use_session` | 个人转移，但要求离开上一 POI 的间隔 ≤ 会话间隙。 | `session_gap_hours` 6 | no |
| `use_knn` | 相对上一坐标的硬 top-m 近邻掩码（内 1 / 外 0）。 | `knn_m` 20 | no |
| `use_user_shrink` | 用户次数向全局占比收缩后再 log1p。 | `shrink_alpha` 5 | no |
| `use_ppr` | 从上一 POI 在因果一跳图上的 Personalized PageRank 质量 log1p。 | `ppr_alpha` 0.5, `ppr_iters` 10 | no |
| `use_transition_decay` | 全局一跳，边权再乘 `exp(-年龄小时 / τ)`。 | `trans_decay_hours` 24 | no |
| `use_cat_walk` | 2 跳游走，且只保留落入「上一 POI 多数品类」的边。 | hops 固定 2 | no |
| `use_user_multihop` | 在**用户自己的**轨迹转移图上从上一 POI 多跳游走。 | `user_multihop_hops` 2 | no |

`all-early` = `signals` 的 7 个旗标 + `use_transition` + `use_multihop`（共 9 个）。**故意关掉** `use_user_transition`、`use_user_recency`、`use_collab`、`use_pair`，以及一切 phase-4/5 旗标。

---

## Tokyo settings vs base

`base`：全部信号 false，仅城市身份。下列「相对 base」只列 setting yaml 显式写出的键；未列出的信号保持全局 false。

### Bundles / stacks

| Setting | 相对 base 打开的旗标 / 键 | 说明 |
|---|---|---|
| `popularity` | `use_popularity`, `use_user_popularity` | 全局 + 用户热度 |
| `signals` | popularity 两项 + `user_category`, `repeat`, `distance`, `hour_popularity`, `category_transition` | 习惯类信号，**无图** |
| `graph` | `use_transition`, `use_multihop` | 仅全局图 |
| `habits` | `user_popularity`, `repeat`, `distance`, `hour_popularity`, `category_transition`, `transition`, `user_transition`, `user_recency` | 无全局 popularity / multihop / user_category |
| `all-early` | = `signals` + `transition` + `multihop` | 东京 Acc@1 最强子集（历史记录） |
| `all` | = `all-early` + `user_transition` + `user_recency` | **不是**全部 SIGNAL_FLAGS；collab/pair/phase4–5 仍关 |
| `fpmc` | `user_popularity` + `transition` | 个人频次 + 全局一跳 |
| `probe` | `user_popularity`, `distance`, `transition`, `user_transition`, `user_recency`；`select_by: val`, `select_metric: recall@1`, `freeze_signal_scales: true`, `scale_init` 见 yaml | 冻结尺度，只训 SURD |

### Single-flag / knob variants

| Setting | 打开 | 关键超参 |
|---|---|---|
| `collab` | `use_collab` | `collab_min_overlap` 默认 1 |
| `pair` | `use_pair` | — |
| `tfidf` | `use_tfidf` | — |
| `how` | `use_how` | — |
| `session` | `use_session` | `session_gap_hours: 6` |
| `session-gap-{1,2,4,12}` | `use_session` | gap = 1 / 2 / 4 / 12 h |
| `knn` | `use_knn` | `knn_m: 20` |
| `knn-m-{5,10,50}` | `use_knn` | `knn_m` = 5 / 10 / 50 |
| `shrink` | `use_user_shrink` | `shrink_alpha: 5` |
| `shrink-alpha-{1,10,20}` | `use_user_shrink` | α = 1 / 10 / 20 |
| `ppr` | `use_ppr` | α=0.5, iters=10 |
| `ppr-alpha-{0.15,0.3,0.85}` | `use_ppr` | 对应 α；iters=10 |
| `ppr-iters-{5,20}` | `use_ppr` | 对应 iters；α=0.5 |
| `transition-decay` | `use_transition_decay` | `trans_decay_hours: 24` |
| `transition-decay-{6,168}` | `use_transition_decay` | τ = 6 / 168 h |
| `cat-walk` | `use_cat_walk` | — |
| `user-multihop` | `use_user_multihop` | hops=2 |
| `user-multihop-3` | `use_user_multihop` | hops=3 |
| `user_category_transition` | `use_user_category_transition` | — |

### Protocol / context overlays（信号保持关，除非另开）

| Setting | 改动 |
|---|---|
| `testcontext` | `test_context: train_val` |
| `select_test` | `select_by: test`, `select_metric: ndcg@10`, `eval_test_every_epoch: true`（相对当前全局默认：指标从 Acc@1 改为 NDCG@10） |

### `all-early-*` combos

每个文件 = **完整 `all-early` 九旗标** + **再开一个杠杆**（默认超参，除非注明）：

| Setting | 额外打开 |
|---|---|
| `all-early-how` | `use_how` |
| `all-early-tfidf` | `use_tfidf` |
| `all-early-session` | `use_session` |
| `all-early-knn` | `use_knn` |
| `all-early-shrink` | `use_user_shrink` |
| `all-early-ppr` | `use_ppr` |
| `all-early-user-multihop` | `use_user_multihop`（`user_multihop_hops: 2`） |
| `all-early-user-transition` | `use_user_transition` |
| `all-early-user-recency` | `use_user_recency` |
| `all-early-transition-decay` | `use_transition_decay` |
| `all-early-cat-walk` | `use_cat_walk` |

### Phase 9 — training hyperparameters on `all-early`

Each file = **full `all-early` nine flags** + **one training / prior / signal knob**. Global `configs/city.yaml` defaults stay unchanged. Selection stays STHGCN (`select_by: test`, `select_metric: recall@1`).

| Setting | Override (vs default) |
|---|---|
| `all-early-lambda-0.01` | `lambda_surd: 0.01` (default 0.1) |
| `all-early-lambda-0.05` | `lambda_surd: 0.05` |
| `all-early-lambda-0.2` | `lambda_surd: 0.2` |
| `all-early-lambda-0.5` | `lambda_surd: 0.5` |
| `all-early-lr-3e-4` | `lr: 0.0003` (default 0.001) |
| `all-early-lr-5e-4` | `lr: 0.0005` |
| `all-early-lr-0.002` | `lr: 0.002` |
| `all-early-lr-0.003` | `lr: 0.003` |
| `all-early-batch-32` | `batch_size: 32` (default 64) |
| `all-early-batch-128` | `batch_size: 128` |
| `all-early-batch-256` | `batch_size: 256` |
| `all-early-repeat-decay-0.25` | `repeat_decay: 0.25` (default 0.5) |
| `all-early-repeat-decay-0.75` | `repeat_decay: 0.75` |
| `all-early-distance-km-1` | `distance_km: 1.0` (default 5.0) |
| `all-early-distance-km-10` | `distance_km: 10.0` |
| `all-early-summary-decay-0.25` | `summary_decay: 0.25` (default 0.5) |
| `all-early-summary-decay-0.75` | `summary_decay: 0.75` |
| `all-early-kappa-n-5` | `kappa_n: 5.0` (default 10.0) |
| `all-early-kappa-n-20` | `kappa_n: 20.0` |
| `all-early-kappa-I-0.25` | `kappa_I: 0.25` (default 0.5) |
| `all-early-kappa-I-1` | `kappa_I: 1.0` |

Not config keys (no yaml): weight decay, dropout, LR warmup/schedule, label smoothing, temperature, Adam betas/eps. See `climb-plan.md` Phase 9.

---

## Notes

- 合并顺序：`city.yaml` ← `configs/<city>/base.yaml` ← `<setting>.yaml`。未写出的键保留上层默认。
- 候选信号在 17 个 SURD 块之外，加在全词表 logits 上；`explain_one` 不含这些项。
- `SIGNAL_FLAGS` 权威列表：`src/data/signals.py`。新旗标必须默认 false，并只在 setting yaml 打开。
- 代码索引与更广的超参见 `docs/README.md`；东京实验叙事见 `climb-plan.md`。
