# Settings reference

How a run is assembled:

1. `configs/city.yaml` — global defaults (signals off; STHGCN protocol keys below).
2. `configs/<city>/base.yaml` — city identity (dataset, clock, `topk`). Signals stay off; `user_mode` stays `lookup`.
3. `configs/<city>/<setting>.yaml` — the only place new signal flags, `user_mode: gnn`, or dim levers are turned on.

Loader: `src/config.py` `load_config`. Candidate-signal tables: `src/data/signals.py`. Logit terms: `src/model/signals.py` `CandidateSignals` (each enabled flag → one learned `scale_*`, init 1 unless `scale_init` / `freeze_signal_scales`). User–user GNN snapshots: `src/data/user_gnn.py`.

Tokyo (`configs/tokyo/`) is the complete setting catalog. beijing / shanghai / palembang / melbourne also have `popularity`, `signals`, `graph`, `testcontext`, `select_test`. **Beijing climb (2026-12-07):** `tokyo-transfer` plus `tt-*` lever/seed overlays (Tokyo `p14-l02d10-batch160` lineage); queue via `scripts/beijing_queue_scheduler.py`. Other cities currently ship only `base.yaml`.

---

## Global defaults (STHGCN protocol)

From `configs/city.yaml` (climb defaults after #21; still current on main):

| Key | Default | Meaning |
|---|---|---|
| `epochs` | `100` | Upper training budget. Checkpoint is best tracked metric, not last epoch. |
| `early_stop_patience` | `30` | Stop after this many epochs with **no strict rise** in the tracked metric. A tie still replaces `best.pt` and still counts. `0` runs all epochs. |
| `train_targets` | `all_prefixes` | Train: every prefix of a trail (`m` check-ins → `m−1` targets). |
| `eval_targets` | `last_only` | Val/test: only the last check-in of each trail. |
| `remove_unseen_user_poi` | `true` | Drop val/test samples whose **user** or **target POI** is absent from train (Massive-STEPS STHGCN `remove_unseen_user_poi`). Train vocab already defines the closed set; this only bites eval. Implemented in `src/data/massive_steps.py` `build_split`. |
| `protocol` | `sthgcn` | Tag written into `run.json` / climb history so older-protocol runs stay distinguishable. Queue scheduler skips a setting only when `run.json` is `status=ok` **and** `protocol=sthgcn`. |
| `select_by` | `test` | Split used to pick `checkpoints/best.pt`. |
| `select_metric` | `recall@1` | Metric on that split. `recall@K` = Acc@K. Fair climb win condition uses test Acc@1. |
| `eval_test_every_epoch` | `true` | Log/score test every epoch (`select_by: test` already forces this). |
| `test_context` | `train` | Test history = that test trail only. `train_val` also prepends the user's train+val check-ins before the target (and uses `signals_train_val.npz`). |
| `topk` | city base usually `[1,5,10,20]` | Ranking cutoffs (city `base.yaml` overrides the global `[5,10,20]`). |
| `user_mode` | `lookup` | See encoder / user section. City default stays lookup; GNN is setting-only. |
| `snapshot_dir` | `null` | When `user_mode: gnn` and null, resolve to `prepared/user_gnn_snapshots`. |
| `user_gnn_dim` / `user_gnn_hops` / `user_gnn_min_overlap` / `user_gnn_seed` | `16` / `2` / `1` / `0` | Train-only user–user graph builder knobs. Ignored unless `user_mode` is `gnn`. |

Fair climb comparison also keeps `seed: 0`, `test_context: train`. Setting yamls may override selection keys (e.g. `probe` uses `select_by: val`). Do not rank a new STHGCN-protocol run against old val-selected / OOV-POI-only scores.

**Vs STHGCN % in reports:** `% = (ours / target − 1) × 100`. Tokyo targets Acc@1/Acc@5/NDCG@5 = 0.250/0.432/0.350. Beijing Massive-STEPS STHGCN targets = 0.453/0.640/0.552 (supplementary Tables 12–14). Required in climb result tables and agent milestones (`scripts/refresh_tokyo_climb_doc.py`; Beijing → store `docs/beijing-climb-results.md`).

---

## Sequence encoder and user embedding

| Piece | Config / code | Modes / notes |
|---|---|---|
| Source sequence encoder | defaults `encoder_dim` 32, `encoder_layers` 2, `attention_heads` 4, `ffn_dim` 128, `max_history` 50, `dropout` 0 → `SourceEncoder` in `src/model/blocks.py` | Four **separate** causal Transformers for sources **P / C / T / L** (shared position table; weights not shared). Post-norm ReLU FFN; optional `dropout` (default 0, only setting yaml turns on). Phase-8+ settings may raise `encoder_dim` / `encoder_layers` / `ffn_dim`. |
| Trajectory blocks | `history_widths: null` → `DEFAULT_HISTORY_WIDTHS` = `[12, 8×4, 8×6, 4×5]` = **112-d**; `interaction_dim` 8 | 16 gated interaction blocks (base + singles + pairs + triples + PCTL). |
| User block | `user_dim: 16`, `user_mode`, `snapshot_dir` → `src/model/users.py` via `build_recommender` | **`lookup`** (default): trainable `Embedding`, row 0 = unknown/zero. **`none`**: always-zero user block (still 17-block query). **`gnn`**: frozen snapshot vectors + bias-free map into `user_dim`; needs a readable snapshot dir (auto-built when missing). |
| Query / logits | default `output_dim: 128` = history 112 + user 16 | Must keep `output_dim = sum(history_widths) + user_dim`. `logit_y = q·W[y] + b[y]` (+ optional candidate-signal terms). |

### `user_mode: gnn` (train-only user–user snapshot)

Code: `src/data/user_gnn.py`, built by `scripts/prepare.py` / `scripts/run_all.py` / `scripts/build_user_gnn_snapshot.py` via `ensure_user_gnn_snapshots`.

1. **Train rows only** — val/test check-ins never enter the graph.
2. Each train user → binary set of visited venue ids.
3. **Edge** between users `i,j` if `|P_i ∩ P_j| ≥ user_gnn_min_overlap`; weight = cosine overlap `inter / sqrt(|P_i|·|P_j|)`. Self-loops weight 1.
4. Symmetric adjacency → degree-normalized `Ã`; LightGCN-style layer average of `Ã^k I` for `k=0..hops`; truncated SVD to `user_gnn_dim`; L2-normalize rows.
5. Written as `prepared/user_gnn_snapshots/train-user-gnn-v1.npz` (`SNAPSHOT_VERSION=user_gnn_v1`). Cutoffs are 0 so every sample can read the static train graph; leakage control is train-only construction, not a per-`as_of` rebuild.
6. At train time `SnapshotUserProvider` maps `uid` → frozen vector → linear map into `user_dim`.

---

## Candidate signal flags

All default **false** in `configs/city.yaml`. Feature is raw count / kernel / mass; model multiplies by a learned scale. Counts use check-ins with unix time `≤ as_of`. Authority: `SIGNAL_FLAGS` in `src/data/signals.py` (24 logit flags). Separate **embed fusion** flags (`EMBED_FUSION_FLAGS`) inject causal transition mass into encoder inputs / PC·PL gate blocks — also default false; see below.

| Flag | 含义（中文） | Key hyperparams (defaults) | In `all-early`? |
|---|---|---|---|
| `use_popularity` | 全局 POI 打卡次数的 log1p，刻画地点整体热度。 | — | yes |
| `use_user_popularity` | 该用户到各 POI 的历史次数 log1p（可并入当前窗口未入库访问）。 | — | yes |
| `use_user_category` | 用户对各品类的偏好次数，映射到同品类 POI。 | — | yes |
| `use_repeat` | 当前历史窗口内、按步数衰减的重访权重（再 log1p）。 | `repeat_decay` 0.5 | yes |
| `use_distance` | 相对上一有效坐标的地理核 `exp(-km / bandwidth)`。 | `distance_km` 5.0 | yes |
| `use_hour_popularity` | 在 `as_of` 的当地钟点上，各 POI 的全局打卡 log1p。 | — | yes |
| `use_category_transition` | 离开上一 POI 品类后，全局常去哪些 POI（log1p）。 | — | yes |
| `use_cat_cat_transition` | 离开上一品类后，按到达 POI 多数品类聚合的 cat→cat 质量，再广播到同品类 POI（因果 `ctr_*` / as_of）。 | — | no |
| `use_user_category_transition` | 同上，但只统计**该用户**离开该品类后的到达。 | — | no |
| `use_transition` | 从上一 POI 出发的全局一跳转移计数 log1p。 | — | yes |
| `use_multihop` | 在全局一跳图上从上一 POI 走 `hops` 步的**未归一化**计数乘积 log1p（legacy）。 | `multihop_hops` 2 | yes |
| `use_multihop_norm` | 原则化 POI→POI k 跳：行归一化转移概率 × 每跳衰减 `gamma`，与一跳 `use_transition` / legacy `use_multihop` 分立。 | `multihop_norm_hops` 2（上限 3）, `multihop_norm_gamma` 0.5 | no |
| `use_cat_multihop_norm` | 原则化 cat→cat k 跳（因果 `ctr_*`），再广播到目的品类 POI。 | 同上共享 knobs | no |
| `use_loc_multihop_norm` | 原则化 loc-cell→loc-cell k 跳（因果 `lr_*`），再映射到格内 POI。 | 同上共享 knobs | no |
| `use_user_cf_multihop` | 用户 CF 双分图游走 user→POI→user→POI（3 步）；度归一化抑制热门 POI/用户，`gamma` 衰减，排除自身，因果 `as_of`。 | `multihop_norm_gamma` 0.5 | no |
| `use_user_graph_embed` | 将 as_of 因果 user–user 邻居（共访余弦 top-k，min_shared，排除自身）混入 **lookup 用户嵌入**：`own + scale·γ·mean(neigh)`；冷启动回退为自身。非 logit 偏置；需 `user_mode: lookup`。 | `user_graph_embed_topk` 8, `user_graph_embed_min_shared` 2, `user_graph_embed_gamma` 1.0 | no |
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

`all-early` = `signals` 的 7 个旗标 + `use_transition` + `use_multihop`（共 9 个）。**故意关掉** `use_user_transition`、`use_user_recency`、`use_collab`、`use_pair`，以及一切 phase-4/5 旗标。`user_mode` 仍为 `lookup`。

### Transition → embedding fusion (`EMBED_FUSION_FLAGS`)

Not logit biases. Each flag is independent; defaults false in `city.yaml`. Stats are causal (`≤ as_of`); loc-loc / poi-loc use hashed geo cells (`loc_cell_deg`, `embed_topk`). Signal index version **v3** adds `poi_cell` + loc-loc edges (reprepare required).

| Flag | 落点 | 含义 |
|---|---|---|
| `use_embed_poi_transition` | P 流输入嵌入 | 从当前位置 POI 的因果 poi→poi top-k 后继，加权聚合 POI 嵌入后投影相加 |
| `use_embed_cat_transition` | C 流输入嵌入 | 因果 cat→cat top-k，加权聚合品类嵌入 |
| `use_embed_loc_transition` | L 流输入嵌入 | 因果 loc→loc（网格）top-k，加权聚合 cell 嵌入 |
| `use_embed_poi_cat_synergy` | PC gate 块 | 从当前 POI 的因果到达品类分布，加到 PC 交互输入 |
| `use_embed_poi_loc_synergy` | PL gate 块 | 从当前 POI 的因果到达 loc 分布，加到 PL 交互输入 |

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
| `all-early` | = `signals` + `transition` + `multihop` | 东京 Acc@1 最强子集（历史记录；旧协议） |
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
| `select_test` | `select_by: test`, `select_metric: ndcg@10`, `eval_test_every_epoch: true`（相对当前全局默认：指标从 Acc@1 改为 NDCG@10；**不是** fair climb 对照） |

### `all-early` + one lever（PR #19 / #23）

每个文件 = **完整 `all-early` 九旗标** + **再开一个杠杆**（默认超参，除非注明）：

| Setting | 额外打开 | 目的（climb-plan） |
|---|---|---|
| `all-early-shrink` | `use_user_shrink` | 稀疏用户次数向全局占比收缩 |
| `all-early-ppr` | `use_ppr` | 从上一 POI 做软扩散（PPR） |
| `all-early-user-multihop` | `use_user_multihop`（hops=2） | 个人轨迹图多跳 |
| `all-early-user-transition` | `use_user_transition` | 补上 all-early 关掉的个人一跳 |
| `all-early-user-recency` | `use_user_recency` | 补上全历史 recency |
| `all-early-transition-decay` | `use_transition_decay` | 全局一跳时间衰减 |
| `all-early-cat-walk` | `use_cat_walk` | 品类约束 2 跳 |
| `all-early-user-gnn` | `user_mode: gnn`, `snapshot_dir: null`, `user_gnn_dim: 16`, `user_gnn_hops: 2`, `user_gnn_min_overlap: 1`, `user_gnn_seed: 0` | 用 train-only user–user GNN 快照替换 lookup 用户嵌入 |
| `all-early-how` | `use_how` | 较低优先级，一杆先跑完再看 |
| `all-early-tfidf` | `use_tfidf` | 同上 |
| `all-early-session` | `use_session` | 同上 |
| `all-early-knn` | `use_knn` | 同上 |

### Multi-lever combos（PR #24；yaml 已在盘上）

climb-plan：至少两个 one-lever 在 `protocol=sthgcn` 下超过 `all-early` 后再优先解读这些；队列里已列入。均为 **all-early 九旗标** + 下列额外键：

| Setting | 额外打开 |
|---|---|
| `all-early-shrink-ppr` | `use_user_shrink` + `use_ppr` |
| `all-early-user-transition-recency` | `use_user_transition` + `use_user_recency` |
| `all-early-ppr-user-multihop` | `use_ppr` + `use_user_multihop` |
| `all-early-shrink-user-gnn` | `use_user_shrink` + `user_mode: gnn`, `snapshot_dir: null`（GNN 超参用全局默认） |
| `all-early-best3` | （尚未建 yaml；等三个最强一杆确定后命名） |

### Phase 8 — capacity / dim levers（PR #25）

每个都带 **all-early 九旗标**，再改容量；**不要**改 `city.yaml` / `base.yaml`。须满足 `output_dim = sum(history_widths) + user_dim`。

| Setting | YAML 实际值 | 说明 |
|---|---|---|
| `enc64-q128` | `encoder_dim: 64`, `user_dim: 16`, `output_dim: 128` | 更宽源编码器；历史宽度与 query 宽不变（112+16） |
| `enc64-user32-q144` | `encoder_dim: 64`, `user_dim: 32`, `output_dim: 144` | 更宽编码器 + 更宽用户块（112+32） |
| `interaction-16` | `interaction_dim: 16` | 交互投影维；历史/`output_dim` 默认 |
| `interaction-32` | `interaction_dim: 32` | 同上，维 32 |
| `widths-x2-user32-q256` | `history_widths: [24, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 8, 8, 8, 8, 8]`（=224）, `user_dim: 32`, `output_dim: 256` | 默认宽度×2 + 用户 32 |
| `layers-4` | `encoder_layers: 4` | 更深因果编码器；维宽默认 |

---

## Queue scheduler and launch logs

| Piece | Where | Behavior |
|---|---|---|
| Per-GPU cap | `scripts/run_all.py` `MAX_SURD_JOBS_PER_GPU = 3` | 每张物理 GPU 最多 3 个 SURD 作业（prepare/train/evaluate/worker）。 |
| City launch log | `logs/<city>-launch.log` via `append_city_launch_log` | 一行：`[Asia/Tokyo ISO setting=<name> gpu=<id>] …`；跨进程 `flock` 追加。`run_all` 与队列调度器都写这里。 |
| Tokyo queue | `scripts/tokyo_queue_scheduler.py` | 轮询 GPU 0–3，把空位填到 cap；状态 `results/tokyo/queue_scheduler_state.json`；停止：`touch results/tokyo/QUEUE_STOP`。仅当 `results/tokyo/<setting>/run.json` 为 `status=ok` **且** `protocol=sthgcn` 才跳过。`PRIORITY_QUEUE` → Phase 11 → Phase 12；`best128-ffn-256` 完成后 **Phase 13 `ffn256-*` 领跑**。队列空时从 climb-plan 补 setting。 |
| Manual run | `python3 scripts/run_all.py --cities tokyo --setting <setting> --gpus <gpu>` | 读 `configs/tokyo/<setting>.yaml`，写 `results/tokyo/<setting>/`。 |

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

### Phase 10 — best-combo stacks

Progressive stacks of the strongest `protocol=sthgcn` levers (see `climb-plan.md` Phase 10). New flags stay off in `city.yaml` / `base.yaml`; only these setting yamls turn levers on. Queue priority ahead of leftover climb-plan items.

| Setting | Stack |
|---|---|
| `best-combo-top2` | all-early signals + `lr: 0.003` + `encoder_layers: 4` |
| `best-combo-top3` | top2 + `history_widths` ×2 + `user_dim: 32` + `output_dim: 256` |
| `best-combo` | top3 + `use_user_transition` + `use_user_recency` (**baseline for Phase 11**) |

### Phase 11 — training knobs on `best-combo`

Each file = full **`best-combo` stack** + one knob. Scheduler appends these only after `best-combo` is `protocol=sthgcn` + `status=ok`.

| Setting | Override |
|---|---|
| `best-combo-lr-0.002` | `lr: 0.002` |
| `best-combo-lr-0.004` | `lr: 0.004` |
| `best-combo-lambda-0.05` | `lambda_surd: 0.05` |
| `best-combo-lambda-0.2` | `lambda_surd: 0.2` |
| `best-combo-batch-128` | `batch_size: 128` (**Phase 12 base**: Acc@1/Acc@5/NDCG@5 0.2516/0.4376/0.3491) |
| `best-combo-batch-256` | `batch_size: 256` |

### Phase 12 — single-factor overlays on `best-combo-batch-128`

Each file = full **`best-combo-batch-128` stack** + one lever. Scheduler unlocks after that base is `protocol=sthgcn` + `status=ok`. New flags stay off in `city.yaml` / `base.yaml`.

| Setting | Override |
|---|---|
| `best128-ppr` | `use_ppr: true` |
| `best128-session` | `use_session: true` |
| `best128-cat-walk` | `use_cat_walk: true` |
| `best128-shrink` | `use_user_shrink: true` |
| `best128-user-multihop` | `use_user_multihop: true` |
| `best128-transition-decay` | `use_transition_decay: true` |
| `best128-tfidf` | `use_tfidf: true` |
| `best128-kappa-n-5` | `kappa_n: 5.0` |
| `best128-summary-decay-0.25` | `summary_decay: 0.25` |
| `best128-repeat-decay-0.75` | `repeat_decay: 0.75` |
| `best128-distance-km-10` | `distance_km: 10.0` |
| `best128-kappa-I-1` | `kappa_I: 1.0` |
| `best128-enc64` | `encoder_dim: 64` |
| `best128-interaction-16` | `interaction_dim: 16` |
| `best128-ffn-256` | `ffn_dim: 256` |
| `best128-layers-5` | `encoder_layers: 5` |
| `best128-user48-q272` | `user_dim: 48`, `output_dim: 272` |
| `best128-attention-8` | `attention_heads: 8` |
| `best128-lr-0.0025` | `lr: 0.0025` |
| `best128-lr-0.0035` | `lr: 0.0035` |
| `best128-lambda-0.05` | `lambda_surd: 0.05` |
| `best128-lambda-0.15` | `lambda_surd: 0.15` |
| `best128-lambda-0.2` | `lambda_surd: 0.2` |
| `best128-batch-96` | `batch_size: 96` |
| `best128-batch-160` | `batch_size: 160` |
| `best128-batch-192` | `batch_size: 192` |

### Phase 13 — overlays / winner merges on `best128-ffn-256`

Base: `best128-ffn-256` = batch-128 stack + `ffn_dim: 256` (Acc@1/Acc@5/NDCG@5 **0.2537/0.4376/0.3500**, STHGCN cleared). Scheduler unlocks after that base is `protocol=sthgcn` + `status=ok`.

| Setting | Override(s) on ffn-256 |
|---|---|
| `ffn256-attn8` | `attention_heads: 8` |
| `ffn256-kappa-n-5` | `kappa_n: 5.0` |
| `ffn256-session` | `use_session: true` |
| `ffn256-lambda-0.2` | `lambda_surd: 0.2` |
| `ffn256-distance-km-10` | `distance_km: 10.0` |
| `ffn256-interaction-16` | `interaction_dim: 16` |
| `ffn256-attn8-kappa` | attn8 + kappa-n-5 |
| `ffn256-attn8-session` | attn8 + session |
| `ffn256-kappa-session` | kappa-n-5 + session |
| `ffn256-attn8-lambda02` | attn8 + λ=0.2 |
| `ffn256-combo3` | attn8 + kappa-n-5 + session |
| `ffn256-combo3-lambda02` | combo3 + λ=0.2 |
| `ffn256-combo3-dist10` | combo3 + distance_km 10 |
| `ffn256-combo4` | combo3 + λ=0.2 + distance_km 10 |
| `ffn256-batch-192` | `batch_size: 192` |
| `ffn256-transition-decay` | `use_transition_decay: true` |
| `ffn256-layers-5` | `encoder_layers: 5` |
| `ffn256-ffn-384` | `ffn_dim: 384` |
| `ffn256-lr-0.0025` | `lr: 0.0025` |
| `ffn256-lr-0.0035` | `lr: 0.0035` |
| `ffn256-lr-0.004` | `lr: 0.004` |
| `ffn256-lambda-0.05` | `lambda_surd: 0.05` |
| `ffn256-lambda-0.15` | `lambda_surd: 0.15` |
| `ffn256-lambda-0.25` | `lambda_surd: 0.25` |
| `ffn256-batch-96` | `batch_size: 96` |
| `ffn256-batch-160` | `batch_size: 160` |

Optional training knobs (default off in `city.yaml`): `dropout`, `weight_decay` — only setting yamls turn them on (Phase 14 `p14-*`). LR warmup / label smoothing still absent. Epochs / patience stay global.

`keep_ckpt_on_breakthrough` (default `false` in `city.yaml`): after an ok run, keep `prepared/checkpoints/best.pt` only if test Acc@1 / Acc@5 / NDCG@5 strictly beats the best among existing `protocol=sthgcn` ok rows in `results/<city>/climb_history.csv`; otherwise delete the ckpt (run.json / metrics / history row stay). Tokyo climb enables it via `scripts/tokyo_queue_scheduler.py` (`--keep-ckpt-on-breakthrough`) and autogen yamls; already-running jobs and previously kept base/FULL/top ckpts are untouched.

### Phase 14 — continue climb (`p14-*` / autogen `p14x-*`)

Lead base `ffn256-lambda-0.2`. Overlays/merges/seeds/fine grids + `scripts/tokyo_climb_autogen.py` keeps the Tokyo queue fed. See `climb-plan.md` Phase 14.

| Setting | Override | 说明 |
|---|---|---|
| `p14-l02d10-batch160-causal-edges` | = `p14-l02d10-batch160` + `use_cat_cat_transition: true` + `test_context: train_val` | 可选 cat→cat；test 统计用 train+val 截止。首跑 Acc@1/5/NDCG@5 = 0.2442/0.4281/0.3428 vs base 0.2600/0.4408/0.3540（base 为 `test_context=train`）→ **不扩 sweep**。混杂 `test_context`，见下方单变量对照。 |
| `p14-l02d10-batch160-embed-edges` | = `p14-l02d10-batch160` + 五个 `use_embed_*` + `test_context: train_val` | 转移融入嵌入/PC·PL。首跑 Acc@1/5/NDCG@5 = 0.2463/0.4323/0.3450 vs base 0.2600/0.4408/0.3540（base `test_context=train`）→ **不扩 sweep**。混杂 `test_context`，见下方单变量对照。 |
| `p14-l02d10-batch160-testctx-trainval` | = `p14-l02d10-batch160` + **仅** `test_context: train_val` | 单变量。首跑 0.2505/0.4345/0.3479（%S +0.21/+0.57/−0.61；ΔB −0.0095/−0.0063/−0.0062）→ train_val  alone 即伤 Acc@1/NDCG。 |
| `p14-l02d10-batch160-embed-edges-train` | = `p14-l02d10-batch160` + 五个 `use_embed_*` + `test_context: train` | 单变量。首跑 0.2452/0.4323/0.3451（%S −1.90/+0.08/−1.39；ΔB −0.0148/−0.0085/−0.0089）→ **不扩**。 |
| `p14-l02d10-batch160-catcat` | = `p14-l02d10-batch160` + **仅** `use_cat_cat_transition: true` + `test_context: train` | 单变量。首跑 0.2579/0.4334/0.3500（%S +3.17/+0.32/−0.01；ΔB −0.0021/−0.0074/−0.0040）→ 弱于 batch160，**不扩**。 |
| `p14-l02d10-batch160-wd-1e-5` | = `p14-l02d10-batch160` + `weight_decay: 1e-5` | 叠 Acc@1 最佳 batch160 与 NDCG@5/Acc@5 强项 wd。首跑 0.2569/0.4387/0.3522（%S +2.75/+1.55/+0.63；ΔB −0.0031/−0.0021/−0.0018；best ep26）→ FULL 但三项均弱于 batch160 → **不扩**。 |
| `p14-l02d10-batch160-mh-norm-poi` | = `p14-l02d10-batch160` + **仅** `use_multihop_norm` + `test_context: train` | 首跑 0.2569/0.4387/0.3531（%S +2.75/+1.55/+0.90；ΔB −0.0031/−0.0021/−0.0009；ep32）→ 弱于 batch160，**不扩**。 |
| `p14-l02d10-batch160-mh-norm-cat` | = `p14-l02d10-batch160` + **仅** `use_cat_multihop_norm` + `test_context: train` | 首跑 0.2579/0.4239/0.3459（%S +3.17/−1.88/−1.16；ΔB −0.0021/−0.0169/−0.0081；ep60）→ Acc@5/NDCG 明显退，**不扩**。 |
| `p14-l02d10-batch160-mh-norm-loc` | = `p14-l02d10-batch160` + **仅** `use_loc_multihop_norm` + `test_context: train` | 首跑 0.2537/0.4366/0.3511（%S +1.48/+1.06/+0.31；ΔB −0.0063/−0.0042/−0.0029；ep31）→ **不扩**。 |
| `p14-l02d10-batch160-mh-norm-ucf` | = `p14-l02d10-batch160` + **仅** `use_user_cf_multihop` + `test_context: train` | 首跑 0.2558/0.4387/0.3527（%S +2.33/+1.55/+0.76；ΔB −0.0042/−0.0021/−0.0013；ep34）→ **不扩**。 |
| `p14-l02d10-batch160-user-graph-embed` | = `p14-l02d10-batch160` + **仅** `use_user_graph_embed` + `test_context: train` | 首跑 0.2558/0.4376/0.3519（%S +2.33/+1.30/+0.56；ΔB −0.0042/−0.0032/−0.0021；ep36，19:17 JST）→ 低于 batch160，**不扩 / 无 combo**。 |

**Principled multi-hop design (defaults OFF globally):** row-normalize adjacency to transition probs (stops raw count products dwarfing 1-hop); per-hop decay `gamma` (longer paths shrink); keep 1-hop / k-hop / legacy raw multihop as **separate** signals; `as_of`-causal like existing counts; hops capped at 2–3; hubs damped by row-norm + dangling mass death (no PPR teleport). **User CF multihop** walks user→POI→user→POI (3 steps on the bipartite graph); degree-normalized on both sides (damps hub POIs and high-activity users); self-excluded; gamma^3 per walk. **User graph embed** mixes as_of-causal top-k co-visit neighbors into the lookup user embedding with a learnable scale (LightGCN-style one hop); cold users fall back to own embedding.

---

## Notes

- 合并顺序：`city.yaml` ← `configs/<city>/base.yaml` ← `<setting>.yaml`。未写出的键保留上层默认。
- 候选信号在 17 个 SURD 块之外，加在全词表 logits 上；`explain_one` 不含这些项。
- `SIGNAL_FLAGS` / `EMBED_FUSION_FLAGS` 权威列表：`src/data/signals.py`。新旗标必须默认 false，并只在 setting yaml 打开。
- Dim / GNN 杠杆同理：只在 setting yaml 打开；全局与 city base 保持 lookup + 默认维宽。
- 代码索引与更广的超参见 `docs/README.md`；东京实验叙事与 combo 优先级见 `climb-plan.md`。
