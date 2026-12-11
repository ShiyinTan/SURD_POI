# Beijing 序列级 Synergy Cross-Attn（t434u）

默认关闭。`synergy_seq_mode=off` 时路径与 SOTA 完全一致（向量 InteractionBlocks）。

## 开关表

| 键 | 默认 | 含义 |
|---|---|---|
| `synergy_seq_mode` | `off` | `off` / `xattn`：保留 \(X_s\in\mathbb{R}^{B\times N\times d}\) 做多源 cross-attn |
| `synergy_seq_kv_mode` | `sum` | `sum`：各 KV 源投影后相加（+可选 type emb）；`concat`：拼成 \(K\cdot N\) token |
| `synergy_seq_causal` | `true` | 历史上因果 mask（禁止看未来步） |
| `synergy_seq_heads` | `2` | 多头数 |
| `synergy_seq_max_len` | `16` | 截断到最近 N 步（控显存；0=不截） |
| `synergy_seq_mix_prod` | `true` | 残差连到 ∏ 序列；`prod_gate` 控制 attn 混合 |
| `synergy_seq_prod_gate_init` | `-8` | \(\lambda=\sigma(g)\)；−8 ⇒ \(\lambda\approx0\) ≈ 纯 prod |
| `synergy_seq_use_type_emb` | `true` | KV/Q 加 source-type embedding（零初始化） |
| `encoder_readout_mode` | `last` | 块后压缩：`last` / `mean` / `attn` / `lastk_mean` / `lastk_attn` / `multi` |
| `encoder_readout_k` | `8` | last-k 池化窗口 |
| `surd_block_gate_mode` | `none` | `none` / `learnable` / `pred_surd` / `teacher_global` |
| `surd_block_gate_temp` | `1.0` | 软门控温度 |
| `surd_block_gate_topk` | `0` | >0 时对 softmax 权重 top-k 再归一化 |
| `surd_block_gate_sparsemax` | `false` | sparsemax 替代 softmax |

Q 源规则：块名**首字母**（PC→P，CT→C，CTL→C，PCTL→P）。

## 张量形状流（`xattn` + `sum` + `last`）

记 \(d_e=\)`encoder_dim`，\(d_i=\)`interaction_dim`，\(N\le\)`synergy_seq_max_len`，宽度 \(w_b\)。

| 步骤 | 形状 |
|---|---|
| SourceEncoder states \(X_s\) | \(B\times N\times d_e\)（四源） |
| `low_s = tanh(Linear(X_s))` | \(B\times N\times d_i\) |
| 单源块 | readout → \(B\times d_i\) → Linear → \(B\times w\) |
| base | concat 四源 \(B\times N\times 4d_e\) → readout → Linear → \(B\times w_{\mathrm{base}}\) |
| 多源 prod | \(\prod_{s\in A}\mathrm{low}_s\)：\(B\times N\times d_i\) |
| cross-attn（sum KV） | Q/K/V：\(B\times N\times d_i\)；scores：\(B\times H\times N\times N\)；out：\(B\times N\times d_i\) |
| cross-attn（concat KV） | K/V：\(B\times(K N)\times d_i\)；scores：\(B\times H\times N\times(KN)\) |
| 残差 | \(\mathrm{fused}=(1-\lambda)\mathrm{prod}+\lambda(\mathrm{prod}+\mathrm{Out}(\cdot))\)，Out 零初始化 |
| 块 readout | \(B\times N\times d_i\to B\times d_i\) |
| SURD 门控 | 16 个 \(B\times w\) 块 × 软权重 → concat \(B\times\sum w\) |
| user + q | 与旧路径相同 |

## 稳定性

- `Out` 线性层 **零初始化** ⇒ 初始 \(\Delta=0\)。
- `prod_gate_init=-8` ⇒ \(\lambda\approx0\) ⇒ **初始 ≡ 逐步 ∏ 再 last-valid**（对齐旧 SOTA prod）。
- 可选 `mix_prod=false`：纯 `prod+Δ`（仍零初始化 ≈ prod）。

## 显存 / 复杂度

11 个多源块，每块 attention \(O(B H N^2 d_i)\)（sum）或 \(O(B H N\cdot(KN) d_i)\)（concat，\(K\le3\)）。  
默认 `synergy_seq_max_len=16`、`interaction_dim=8`、`heads=2`；相对旧路径慢在多源块，可用 `max_len=8` 配方。

## 队列

配方族 `序列Synergy` / tag `seqsyn-*`，top-10 底座 × 8 变体，seed=0，队头优先；座位保持 12/12。

## 首批 Acc@1（JST 2026-12-11 ~22:29，protocol=sthgcn，knn 底座）

STHGCN Acc@1 = **0.453**。队头 80×`seqsyn-*`；座位 **12/12**。

| 变体 | Acc@1 | vs STHGCN |
|---|---:|---:|
| `xattn` + attn readout | **0.4091** | **−9.7%** |
| `xattn` sum + last | 0.3750 | −17.2% |
| `xattn` concat + last | 0.3750 | −17.2% |

尚未超 lead（0.4545）/ STHGCN；`lastk` / `pred_surd` / `learnable` 仍在跑。

---

## t441u：pure xattn 爬升骨架（默认关闭）

固定合约（仅这批 setting 打开）：

| 项 | 值 |
|---|---|
| `synergy_seq_pure` | `true`（块输出 = Out(attn)，**无** prod 残差；Out **正常初始化**） |
| `synergy_seq_mix_prod` | `false` |
| `encoder_readout_mode` | `mean` |
| `synergy_seq_max_len` | **32**（不擅自缩短） |
| `interaction_dim` | **16** |
| `history_width_profile` | `uniform16` → 16 块宽度全 16 |
| \(q\) 维 | \(\sum w + d_u = 256 + d_u\)（\(d_u=32\Rightarrow D=288\)；\(d_u=16\Rightarrow D=272\)） |

新增：`synergy_seq_q_mode`（`first`/`prefer_p`）、`synergy_seq_post_ffn`、`synergy_seq_dropout`。  
配方 tag：`seqsyn-pure-*-v3`（KV/因果/头数/Q/type/SURD/postffn/dropout）。

---

## t450u：xattn 底座默认带量级平衡（magbal-a01）

**仅在 xattn setting 配方里打开；`city.yaml` / 代码全局默认仍为 OFF（`signal_scale_init=1.0`）。**

| 项 | 值 |
|---|---|
| 最优历史 magbal | `bjt-m-knndistancekm7p0-magbal-a01-v1-*`，Acc@1 **0.4432** |
| 选用参数 | **仅** `signal_scale_init: 0.1`（无 feature_norm） |
| 新对照底座 | `bjt-xattn-pure-magbal-v1`（pure xattn + magbal-a01） |
| 消融对照 | `bjt-xattn-pure-nomagbal-v1`（同骨架，`signal_scale_init: 1.0`） |
| 继承 | 所有 `xov-*` 从 magbal 底座写出，默认带 `signal_scale_init=0.1` |

意图：把 \(\Sigma\alpha f\) 相对 \(qW^\top\) 压一个数量级，避免信号通路淹没 query。

---

## t458u：xattn 默认 = magbal + 稠密 SURD MoE

**对照底座** `bjt-xattn-pure-magbal-surdmoe-v1`（仅 setting 打开；`city.yaml` 仍 `surd_moe_mode=none`）。

| 键 | 默认底座值 | 含义 |
|---|---|---|
| `signal_scale_init` | `0.1` | magbal-a01 |
| `surd_moe_mode` | `both` | 样本侧池化 + 候选侧块门控 |
| `surd_moe_temp` | `1.0` | \(\omega=16\cdot\mathrm{softmax}(z/\tau)\) |
| `surd_moe_pool` | `mean` | 历史有效步 mean（可 `attn`） |
| `surd_moe_lb_weight` | `0` | 稠密下默认关 |
| `surd_moe_zloss_weight` | `0` | 默认关 |
| `rec_loss_mode` | `ce` | 全词表 CE；BPR 等仅作 xov 实验 |

消融：`bjt-xattn-pure-magbal-v1`（无 MoE）、`bjt-xattn-pure-nomagbal-v1`。

Teacher \(T\in\mathbb{R}^{V\times 26}\) 仅由 train、`target_time < prior_cutoff` 统计（无 val/test 泄漏）。

---

## t460u：按「排序」合成 a 与 s（`logit_fuse_mode`，默认 OFF）

### 现状与维度

\[
a = qW^\top + b \in \mathbb{R}^{B\times V},\quad
s = \sum_k \alpha_k f_k \in \mathbb{R}^{B\times V},\quad
\ell = a + s
\]

北京 \(V{=}498\)。magbal-a01 把 \(\alpha\) 初值压到 \(0.1\)，缓解 \(s\) 淹没 \(a\)，但仍是**分数相加**；当两路 top-1 不一致时，量级缩放无法表达「按排名协商」。

### 模式（全局 `city.yaml` 默认 `sum`；仅 xattn xov setting 打开）

| `logit_fuse_mode` | 公式（示意） | 训练 / 推理 |
|---|---|---|
| `sum`（默认） | \(\ell=a+s\) | 恒等 |
| `soft_rrf` | \(r_a(i)=\sum_j\sigma((a_j-a_i)/\tau)\)（分块）；\(\ell=w_a/(k+r_a)+w_s/(k+r_s)\) | 训练 soft；`logit_fuse_hard_eval` 时推理硬排名 |
| `soft_logrank` | \(\ell=-[w_a\log r_a+w_s\log r_s]\) | 同上 |
| `norm_sum` | \(\tilde a,\tilde s=\) per-sample `log_softmax`/`zscore`/`quantile`；\(\ell=w_a\tilde a+w_s\tilde s\) | 可学 \(w\) 或 `logit_fuse_gate=sample` |
| `twostage` | \(s\) 召回 top-\(K\)，\(a\) 池内重排（STE mask + 池外 \(-10^4\)） | \(K=\)`logit_fuse_topk` |

软排名内存：按 `logit_fuse_chunk` 分块，峰值 \(O(BN\cdot\mathrm{chunk})\) 而非 \(BN^2\)。

### 与 magbal / Acc@1 假设

- magbal 仍作用于 \(\alpha\)（\(s\) 的尺度）；fuse 在 \(a,s\) **之后**工作，二者正交。
- **soft_rrf**：假设两路排序信号互补，RRF 对量级不敏感 → Acc@1 可能高于单纯 α=0.1 相加。
- **norm_sum**：假设对齐后加权和即可，比 RRF 更平滑、更易与 CE 配合。
- **twostage**：假设 \(s\) 覆盖、\(a\) 精排；\(K=50\) 时若正样本常落在信号 top-50，Acc@1 受益，否则被 mask 伤。

### 入队变体（叠在 magbal-surdmoe 底座）

| setting tag | 开关 |
|---|---|
| `xov-logfuse-softrrf-v1` | `soft_rrf` + learn_w + hard_eval |
| `xov-logfuse-normls-v1` | `norm_sum` + `log_softmax` + learn_w |
| `xov-logfuse-twostage-v1` | `twostage` recall_by=signal topk=50 |
