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

## t462u：默认 xattn = magbal + SURD MoE + scale-invariant rankfuse

**目的**：避免 \(a=qW^\top+b\) 与 \(s=\sum\alpha_k f_k\) 中任一路靠量级吞噬另一路。

### 维度与公式

\[
a,s\in\mathbb{R}^{B\times V},\quad V{=}498
\]

1. **尺度无关软排名**（对 \(a\)、\(s\) 各自；分块防 OOM）：

\[
r_i = 1 + \sum_{j\neq i}\sigma\!\Big(\frac{x_j-x_i}{\tau\cdot\mathrm{std}(x)}\Big)
\]

\(\tau\) 可退火（大→小，`tau_start→tau_end`）。

2. **有界合成**（两边进入同量级空间，无法靠幅度压制）：

\[
\ell = \frac{w_a\,\phi(r_a)+w_s\,\phi(r_s)}{\tau_f},\quad
\phi(r)=\frac{1}{k+r}\ \text{(RRF)} \ \text{或}\ -\log r
\]

\((w_a,w_s)=\mathrm{softmax}(\cdot)\)，起步 \(0.5/0.5\)。可选残差 \(\varepsilon\cdot(\mathrm{z}(a)+\mathrm{z}(s))\) 默认 \(\varepsilon{=}0\)。

3. **训练**：在 \(\ell\) 上 CE；**推理**可硬排名 RRF（`logit_fuse_hard_eval`）。

### 默认底座开关（仅 setting；`city.yaml` 仍 `logit_fuse_mode=sum`）

| 键 | 默认底座值 |
|---|---|
| `signal_scale_init` | `0.1`（magbal；与 rankfuse 正交：magbal 缩 \(s\)，rankfuse 消量级） |
| `surd_moe_mode` | `both` |
| `logit_fuse_mode` | `rankfuse` |
| `logit_fuse_phi` | `rrf` |
| `logit_fuse_scale_invariant` | `true` |
| `logit_fuse_w_softmax` | `true`（\(w\approx0.5/0.5\)） |
| `logit_fuse_hard_eval` | `true` |
| `logit_fuse_tau_start/end` | `2.0 → 0.5`（30 epoch） |
| `logit_fuse_residual` | `0` |

对照底座：`bjt-xattn-pure-magbal-surdmoe-rankfuse-v1`  
消融：`bjt-xattn-pure-magbal-surdmoe-v1`（无 rankfuse）、`…-magbal-v1`、`…-nomagbal-v1`。

### 与 magbal

magbal 只压 \(\alpha\) 初值；rankfuse 在 \(a,s\) **之后**做排序合成。单测要求 \(s\leftarrow100s\) 时 rankfuse 输出不变——这是 magbal 做不到的「不被吞噬」保证。

---

## t489u：默认 xattn = v1 + encoder_layers=1 + ListNet（base-v2）

用户审批默认化。对照底座改为 `bjt-xattn-pure-magbal-surdmoe-rankfuse-v2`；旧 v1 保留作消融。  
完整指标与依据见 [`beijing-seq-synergy-design.md`](beijing-seq-synergy-design.md)。

| 键 | v1 → v2 |
|---|---|
| `encoder_layers` | 2 → **1** |
| `rec_loss_mode` | ce → **listnet** |
| `rec_n_neg` | 64 → **128** |

来源 setting：`bjt-m-xattnel1-xov-t487p-loss-listnet-v1`（Acc@1 **0.4773** / Acc@5 0.6023 / NDCG@5 0.5444，val_ndcg@10 0.551；相对 STHGCN **105.4% / 94.1% / 98.6%**）。`city.yaml` 全局默认仍 OFF。
