# Beijing：候选信号融合与更强 Logits（t411u / t414u）

## 1. 现状：SOTA 信号是加法，不是相乘

当前协议默认打分：

\[
\mathrm{logits} = q W^\top + b + \sum_k \alpha_k f_k
\]

- \(qW^\top+b\)：内容内积头。
- \(f_k\)：各 `use_*` 候选信号（流行度、距离、转移、多跳等）。
- \(\alpha_k\)：全局可学习标量（`scale_*`，默认 init=1）。

结论：信号项是 **logit 偏置的线性叠加**，不是信号之间的乘法门控，也不是对 \(q\) 的逐元素调制。  
SURD 的 P/C/T/L **InteractionBlocks** 里才有乘性 synergy，但那只影响 query 构造，不改变候选侧 \(\sum\alpha_k f_k\)。

相关开关（默认关闭的增强融合见下节）：

| 开关 | 默认 | 作用 |
|------|------|------|
| `signal_fusion_mode` | `sum` | `sum` / `query_gate` / `query_moe` / `full_softmax` |
| `use_signal_bilinear` | false | \(\sum_{i<j}\beta_{ij} f_i f_j\)，\(\beta\) init 0 |
| `use_signal_query_scale` | false | query→per-sample 正尺度 |
| `use_signal_feature_norm` | false | 每信号按 POI 维标准化 |
| `use_signal_film` | false | query FiLM 调制 \(f_k\) |
| `use_signal_per_temp` | false | 每信号可学习温度 |
| `signal_feature_transform` | `none` | `softplus` / `log1p` 后再加权 |
| `signal_extra_temp` | 1.0 | 全局信号温度 |
| `signal_gate_temp` | 1.0 | query_gate / MoE 温度 |
| `signal_moe_top_k` | 2 | query_moe 保留专家数 |

t411u 首批 `sigfuse-*` Acc@1 约 **0.35–0.43**，未超过当时 lead ≈ **0.4545**（相对 STHGCN Acc@1=0.453 仍在附近波动）。

---

## 2. t414u 假设：上限在 logits 表达能力

若线性 \(\sum\alpha f\) + 内积头已饱和，应在 **打分公式** 上试更强非线性 / 交叉 / 多头，而不是继续堆同类信号或超参。  
约束：全部 **默认关闭**，仅 setting 覆盖开启；autogen 以 top10 信号底座、seed=0、调参 <10%、队头优先、保持 12/12。

---

## 3. 更强 Logits 方案清单与开关名

实现模块：`src/model/logit_expr.py`（`Recommender` 在非默认模式下走该头）。

| # | 方案 | 主开关 | 辅助开关 | Autogen 标签 |
|---|------|--------|----------|--------------|
| 1 | 候选侧非线性：\([q\cdot w_c, f_{1..K}]\)→小 MLP/GLU | `logit_expr_mode=candidate_mlp` | `logit_mlp_hidden`, `logit_mlp_glu` | `logit-candmlp-v1`, `logit-candglu-v1` |
| 2 | 信号–query 交叉：FiLM / softplus / per-temp（异于 query_gate） | `use_signal_film` 等 | `signal_feature_transform`, `use_signal_per_temp` | `logit-film-path-v1`, `logit-candmlp-film-v1`, `sigfuse-film/softplus/pertemp` |
| 3 | 多头 / MoE / 路径分解 | `logit_n_heads`, `logit_moe_experts`, `use_logit_pathways` | `use_logit_head_gate`, `logit_pathway_fuse=sum\|mlp` | `logit-heads3-v1`, `logit-moe4-v1`, `logit-pathmlp-v1` |
| 4 | 双塔+交互（NCF：`[q,w,q⊙w,f]`→MLP） | `logit_expr_mode=ncf` | `logit_mlp_hidden`, `logit_mlp_glu` | `logit-ncf-v1` |
| 5 | 候选条件化 query：cross-attn（候选看历史再打分） | `logit_expr_mode=cross_attn` | `logit_cross_attn_heads` | `logit-crossattn-v1` |
| 6 | 校准：残差缩放 / 非线性变换 / 每信号温度 | `use_logit_residual_scale` | `signal_feature_transform`, `use_signal_per_temp` | `logit-residual-v1`, `sigfuse-softplus/log1p/pertemp` |
| 7 | 尾项：`full_softmax` 混合 + 二阶 \(\beta_{ij}f_if_j\) | `signal_fusion_mode=full_softmax` | `use_signal_bilinear` | `sigfuse-fullsm-bilinear-v1`, `logit-residual-v1` |

默认保持：

```yaml
logit_expr_mode: dot
logit_n_heads: 1
logit_moe_experts: 0
use_logit_pathways: false
use_logit_residual_scale: false
```

`logit_expr_mode=dot` 且无多头/MoE/路径/残差时，仍走原 `qWᵀ+b+CandidateSignals.forward` 快路径，行为与改前一致。

---

## 4. 队列与协议

- Autogen：`generate_logit_expr_batch` → `generate_signal_fusion_batch` → 其它 structural；`generate_never_dry` 队头约 45% 给更强 logits。
- Scheduler 家族名：`更强Logits`（优先于信号融合 / CL / aug / EMA）。
- STRUCTURAL_V2_ONLY 磁盘拾取放行：`logit-*`、`sigfuse*`。
- seed=0；hyper 预算仍 `HYPER_BUDGET_FRAC=0.08`；座位目标 12/12。

---

## 5. 首批 Acc@1（相对 STHGCN 0.453）

百分比 = \((\mathrm{Acc@1}/0.453 - 1)\times 100\%\)。数据来自 lab `climb_history.csv`（JST 2026-12-11 20:58–21:03 首波 `logit-*`）。

| 方案族 | 代表 setting | Acc@1 | vs STHGCN | Acc@5 | NDCG@5 | best_epoch |
|--------|--------------|-------|-----------|-------|--------|------------|
| candidate_mlp (GLU) | `...-logit-candglu-v1-w2057520` | **0.4318** | **−4.68%** | 0.5682 | 0.4984 | 18 |
| pathway_mlp | `...-logit-pathmlp-v1-w2057520` | **0.4318** | **−4.68%** | 0.5682 | 0.5033 | 21 |
| candidate_mlp (plain) | `...-logit-candmlp-v1-w2057527` | 0.4205 | −7.18% | 0.5227 | 0.4740 | 1† |
| NCF | `...-logit-ncf-v1-w2057523` | 0.2841 | −37.29% | 0.4886 | 0.4009 | 44 |
| NCF (弱底座) | `...-logit-ncf-v1-w2057520` | 0.2614 | −42.30% | 0.5000 | 0.3939 | 9 |

† 部分 plain `candidate_mlp` 在首波出现 `best_epoch=1` / 秒级收尾，疑似显存峰值导致早停或不完整训练；随后已对 candmlp/NCF/cross-attn 做 POI chunk 以降峰值。GLU / pathway 首波更可信。

首波结论：更强 logits **尚未超过** STHGCN 0.453 或 SURD lead ≈0.4545；相对最好的是 **candglu / pathmlp ≈0.4318（−4.68%）**，NCF 明显退化。多头/MoE/cross-attn/FiLM 组合仍在队头继续跑。

历史参照：

| 参照 | Acc@1 | vs STHGCN |
|------|-------|-----------|
| STHGCN Beijing | 0.453 | 0% |
| 当时 SURD lead（约） | 0.4545 | +0.33% |
| t411u sigfuse 首批 | ~0.35–0.43 | ~−22% ~ −5% |
| t414u 更强 logits 首波 best | 0.4318 | −4.68% |

---

## 6. 代码入口

- `src/model/logit_expr.py` — 打分头
- `src/model/signals.py` — FiLM / transform / per-temp / full_softmax / `feature_stack`
- `src/model/recommender.py` — 强模式路由 + cross-attn 历史态
- `scripts/beijing_climb_autogen.py` — `LOGIT_EXPR_RECIPES` / `SIGNAL_FUSION_RECIPES`
- `tests/test_logit_expr.py` — 单元测试

---

## 7. t417u：硬 Top-K 核查与软开关

### 7.1 现在是不是 top-k？

**打分/评估：不是候选子集 top-k。** `Recommender.forward` 与 `evaluate.py` 对全词表 POI 算 logits；`topk: [5,10,20]` 只是指标上报；`score_chunk` 只是显存分块。

**信号与结构侧：有多处硬 top-k / 硬截断（默认行为）。** `distance_km`（如北京 lead 常用 7）是 **指数核带宽** `exp(-km/bw)`，**不是**硬半径截断。

| 位置 | 行为 | 默认 k / 阈值 |
|------|------|----------------|
| `src/data/signals.py` `knn_mask` ← `CandidateSignals` `use_knn` | 硬 top-m 邻居，内外 1/0 | `knn_m=20` |
| `src/data/signals.py` `distance_kernel` | 已软：`exp(-km/bw)`（可选 gaussian/sigmoid） | `distance_km=5`（北京 setting 常见 7） |
| `src/data/signals.py` `_topk_ids` / `embed_topk` | 转移嵌入硬 top-k | `embed_topk=8` |
| `src/model/user_graph_embed.py` + `user_cf_neighbors` | 用户图邻居硬 top-k | `user_graph_embed_topk=8` |
| `src/model/structural.py` `hard_negative_loss` | 难负例硬 top-k（权重默认 0） | `hard_neg_k=16` |
| `src/model/signals.py` `query_moe` | MoE 只留 top-k 专家 | `signal_moe_top_k=2` |
| `session_gap_hours` | 会话边硬时间窗（非 top-k） | 6h |

### 7.2 软开关（默认关闭）

| 开关 | 作用 |
|------|------|
| `use_soft_knn` + `soft_knn_mode=softmax\|sigmoid` | k=∞ 软邻域；可学 `use_learnable_soft_knn` |
| `distance_kernel_mode=gaussian\|sigmoid` | 平滑距离；`use_learnable_distance_temp` |
| `use_soft_embed_topk` | 转移嵌入全正边 softmax（k=∞） |
| `use_soft_user_graph` | 用户邻居全量 softmax |
| `use_soft_hard_neg` | 难负例软加权 |
| `use_soft_signal_moe` | MoE 全 softmax（去掉 top-k 掩码） |

Autogen：`SOFT_TOPK_RECIPES` → 队头家族 `软TopK`。

### 7.3 首批 Acc@1（相对 STHGCN 0.453）

> lab 首波 `soft*` 跑完后回填。

| setting | Acc@1 | vs STHGCN | 备注 |
|---------|-------|-----------|------|
| *(pending)* | — | — | climb_history 回填 |

---

## 8. t424u：量级平衡 + SURD Synergy 融合

动机（见 `docs/beijing-logits-terms.md`）：北京 lead 上 \(\sum\alpha f\) 常比 \(qW^\top+b\) 大约一个量级；synergy 块默认 \(\prod_s\mathrm{low}_s\)，且三源/四源宽度仅 8。

约束：全部 **默认关闭**；仅 setting 覆盖；autogen top10 底座、seed=0、hyper&lt;10%、队头、12/12。

### 8.1 新开关表

**A) 量级平衡**

| 开关 | 默认 | 作用 |
|------|------|------|
| `signal_feature_norm_mode` | `rms` | `rms` / `zscore` / `rank`；zscore/rank 会自动打开特征归一 |
| `use_signal_feature_norm` | false | 与上配合；仅 rms 时需显式 true |
| `signal_scale_init` | 1.0 | 全体 \(\alpha_k\) 初值（`scale_init` 仍可按 flag 覆盖） |
| `signal_dot_align_mode` | `none` | `std_match`：按 batch std 把 \(\sum\alpha f\) 对齐到 \(qW^\top+b\)；`layernorm`；`temperature`（可学习） |
| `query_pre_scale` | 1.0 | 编码后 \(q\) 乘常数，抬高内容项 |
| `w_init_std` | 0.02 | \(W\) 初始化标准差 |
| `use_dot_logit_scale` | false | 可学习正温度乘在 \(qW^\top+b\) 上 |

**B) Synergy 融合 / 宽度**

| 开关 | 默认 | 作用 |
|------|------|------|
| `synergy_fuse_mode` | `prod` | `prod` / `attn` / `xattn` / `bilinear` / `mlp` / `softmax_mix` / `prod_attn` |
| `synergy_attn_heads` | 2 | attn / xattn / prod_attn 头数 |
| `synergy_bilinear_rank` | 4 | 低秩双线性 rank |
| `synergy_prod_attn_gate_init` | 0.0 | `prod_attn` 的 `res_gate` 初值；`-8` ≈ 开训纯 prod |
| `history_width_profile` | `none` | `triples16`：三源+四源→16（history=264）；`uniform16`：全块 16（history=256）；须同步 `output_dim=sum+user_dim` |
| `interaction_dim` | 8 | mixer/`low_s` 内部维；设 16 = 宽度轴 (b) |

`prod` 路径与改前一致；宽度 profile 未设时不改 `history_widths` / `output_dim`。

宽度×模式交叉（v2）：**(a) t16** / **(b) idim16** / **(c) both16** × `{attn,xattn,bilinear,mlp,prod_attn}`，另加 prod 对照与 `prodattn-gateneg`。详见 [`beijing-synergy-fusion-defs.md`](beijing-synergy-fusion-defs.md) §0.6。

### 8.2 Autogen / 队列

| 家族 | 标签前缀 | 生成器 | 队列优先级 |
|------|----------|--------|------------|
| 量级平衡 | `magbal-*` | `generate_mag_balance_batch` / `MAG_BALANCE_RECIPES` | 队头第 1 |
| Synergy融合 | `synfuse-*` | `generate_synergy_fuse_batch` / `SYNERGY_FUSE_RECIPES` | 队头第 2 |

`generate_never_dry`：约 45% 名额先给 magbal + synfuse，再 soft-topk / logits / sigfuse。Scheduler `_balance_structural_families` 同步把这两族放在硬排水首位；`STRUCTURAL_V2_ONLY` 放行 `magbal`/`synfuse`。

例：`magbal-zscore-v1`、`magbal-a01-v1`、`magbal-align-std-v1`、`magbal-qboost-align-v1`；`synfuse-attn-v1`、`synfuse-mlp-t16-v1`（`output_dim=296` @ `user_dim=32`）、`synfuse-attn-u16-v1`（`output_dim=288`）。

### 8.3 首批 Acc@1（相对 STHGCN 0.453 / lead 0.4545）

lab `climb_history`（JST 2026-12-11 ~21:50）：**v1 波**已有 20 条 ok；**无一超过 lead 0.4545**。宽度交叉 **v2**（t16/idim16/both16 × modes + gateneg）已入队头（~240 新 setting），Acc@1 待回填。

百分比 = \((\mathrm{Acc@1}/0.453-1)\times100\%\)。

| 方案族 | 代表 setting | Acc@1 | vs STHGCN | vs lead | 备注 |
|--------|--------------|-------|-----------|---------|------|
| magbal α=0.1 | `...-magbal-a01-v1-...7050` | **0.4432** | **−2.17%** | −2.49% | 首波最好；未超 lead |
| magbal α=0.1（他底座） | `...-magbal-a01-v1-...7056` | 0.4091 | −9.69% | −9.99% | |
| magbal align-std / α=0.3 | `...-align-std` / `...-a03` | 0.3977 | −12.20% | −12.49% | |
| synfuse xattn v1 | `...-synfuse-xattn-v1-...` | 0.3977 | −12.20% | −12.49% | 融合首波相对最好 |
| synfuse attn / bilinear v1 | `...-attn/bilinear-v1` | 0.3750 | −17.22% | −17.49% | |
| synfuse mlp / mix / prodattn v1 | | 0.3523 | −22.24% | −22.49% | |
| magbal zscore | `...-zscore-v1` | 0.27–0.26 | ~−40% | ~−40% | 明显伤 Acc@1 |
| **v2 width×mode** | `*-t16/idim16/both16-v2` / `*-gateneg*` | *(pending)* | — | — | 已 prepend 队头 |

代码：`src/model/signals.py`、`recommender.py`、`blocks.py`（含 `synergy_prod_attn_gate_init`）、`tests/test_mag_balance_synergy.py`。  
公式：[`beijing-synergy-fusion-defs.md`](beijing-synergy-fusion-defs.md)。
