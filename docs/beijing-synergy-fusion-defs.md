# Beijing SURD Synergy 融合：与代码一致的定义

对照实现：`src/model/blocks.py` 中 `SynergyMixer` + `InteractionBlocks`；开关在 `configs/city.yaml`（默认 `synergy_fuse_mode: prod`）。  
本文只描述 **多源 synergy 块**（`PC,PT,PL,CT,CL,TL,PCT,PCL,PTL,CTL,PCTL`）。`base` 与单源 `P/C/T/L` **不走** mixer。

---

## 0. 公共前置（所有模式共用）

### 0.1 从 encoder 到 `low_s`

对每个源 \(s\in\{P,C,T,L\}\)：

\[
h_s \in \mathbb{R}^{B\times d_{\mathrm{enc}}},\quad
\mathrm{low}_s = \tanh(W^{(s)}_{\mathrm{int}} h_s)\in\mathbb{R}^{B\times d}
\]

- \(d_{\mathrm{enc}}=\)`encoder_dim`（北京 climb 常用 **32**）
- \(d=\)`interaction_dim`（`city.yaml` 默认 **8**，不是块输出宽 16）
- \(W^{(s)}_{\mathrm{int}}\in\mathbb{R}^{d\times d_{\mathrm{enc}}}\)：`to_interaction[s]`（`nn.Linear`，含 bias）

代码：

```python
low = {name: torch.tanh(self.to_interaction[name](hidden[name])) for name in SOURCES}
```

### 0.2 块名 → token 序列

对 synergy 块名（字符串，如 `"PC"`、`"PCTL"`）：

\[
K = |\mathrm{name}|,\quad
\mathrm{tokens} = \mathrm{stack}([\mathrm{low}_{s}]_{s\in\mathrm{name}},\ \mathrm{dim}=1)
\in\mathbb{R}^{B\times K\times d}
\]

源顺序 = 块名字母顺序（`P`→`C`→`T`→`L`）。例如：

| 块 | \(K\) | tokens 顺序 |
|----|------:|-------------|
| `PC` | 2 | \([\mathrm{low}_P,\mathrm{low}_C]\) |
| `PCT` | 3 | \([\mathrm{low}_P,\mathrm{low}_C,\mathrm{low}_T]\) |
| `PCTL` | 4 | \([\mathrm{low}_P,\mathrm{low}_C,\mathrm{low}_T,\mathrm{low}_L]\) |

### 0.3 原版乘积（始终先算，作 fallback）

\[
\mathrm{prod} = \bigodot_{s\in\mathrm{name}} \mathrm{low}_s
\in\mathbb{R}^{B\times d}
\]

（逐元素乘；可选再加 `synergy_add[name]`。）  
`prod` 模式直接用它；`prod_attn` 用它做残差支路。

### 0.4 Mixer 之后的公共尾部（与模式无关）

设 mixer 输出 \(u\in\mathbb{R}^{B\times d}\)（或 prod）：

\[
r = W_{\mathrm{proj}} u + b_{\mathrm{proj}}\in\mathbb{R}^{B\times w},\quad
q_{\mathrm{block}} = \bigl(2\sigma(g(r))\bigr)\cdot\frac{r}{\|r\|_2}
\]

- \(w=\) 该块 `history_widths` 项（北京 SOTA：两源块 **16**，三/四源常 **8**；`triples16` 后三/四源也是 16）
- \(W_{\mathrm{proj}}\in\mathbb{R}^{w\times d}\)：`proj`；gate：`Linear(w→1)`，init 全 0 → 初值 scale≈1

**注意**：用户常说的「16 维」多半指 **块输出宽 \(w\)**；mixer 内部交互维是 **\(d=\)`interaction_dim`**（默认 8）。下文 PC 小例子按请求取 \(d=16\)（即假设 `interaction_dim=16`）；默认配置请把所有 \(d\) 换成 8。

### 0.5 开关与接线

| 配置键 | 默认 | 作用 |
|--------|------|------|
| `synergy_fuse_mode` | `prod` | 见下各模式 |
| `synergy_attn_heads` | `2` | attn / xattn / prod_attn 头数；若 \(d\nmid n_{\mathrm{heads}}\) 则强制 1 头 |
| `synergy_bilinear_rank` | `4` | bilinear 低秩 |
| `synergy_prod_attn_gate_init` | `0.0` | 仅 `prod_attn`：`res_gate` 初值；`-8` → \(\lambda=\sigma(-8)\approx 0\)（开训≈纯 prod） |
| `history_width_profile` | `none` | `triples16` 把三/四源块输出宽 \(w\) 从 8→16（须同步 `output_dim`） |
| `interaction_dim` | `8` | mixer / `low_s` 内部维 \(d\) |

- 仅当 `mode ∉ {prod,product,mul,""}` 时，每个 `MULTIS` 块建一个 **独立** `SynergyMixer(k=len(name), …)`。
- 代码位置：`SynergyMixer` / `InteractionBlocks.forward`（`src/model/blocks.py`）；`Recommender` 传入 cfg（`src/model/recommender.py`）。

### 0.6 宽度对照轴（与融合模式交叉）

| 轴 | 含义 | 典型覆盖 | `output_dim`（`user_dim=32`） |
|----|------|----------|-------------------------------|
| **base** | 底座原样：SOTA 常 \(w_{\mathrm{triple}}=8\)，\(d=8\) | 只改 `synergy_fuse_mode` | 256 |
| **(a) t16** | `history_width_profile=triples16`：三/四源 **\(w=16\)**，\(d\) 仍底座 | + mode | **296** |
| **(b) idim16** | `interaction_dim=16`：所有 mixer/`low_s` **\(d=16\)**，\(w\) 仍底座 | + mode | 不变（常 256） |
| **(c) both16** | (a)+(b) 同时 | + mode | **296** |

Autogen 标签：`synfuse-{mode}-{base|t16|idim16|both16}-v2`，另加 `synfuse-prod-{t16|idim16|both16}-v2` 与 `synfuse-prodattn-gateneg[-{axis}]-v2`。

---

## 1. `prod`（原版，默认）

**开关**：`synergy_fuse_mode: prod`（别名 `product` / `mul`）

**输入**：各源 \(\mathrm{low}_s\in\mathbb{R}^{B\times d}\)（不建 mixer 参数）。

**公式**：

\[
u = \mathrm{prod} = \bigodot_{s\in\mathrm{name}}\mathrm{low}_s
\quad(+\,\mathrm{synergy\_add}\ \text{若有})
\]

**参数**：无（仅后续共享的 `proj`/`gate`）。

**2/3/4 源**：\(K\) 个向量逐元素连乘，形状始终 \([B,d]\)。

**与 ∏ 的区别**：就是 ∏。

**复杂度**：\(O(K\,B\,d)\)；参数量 \(0\)（mixer）。

**PC 例（\(d=16\)）**：\(u = \mathrm{low}_P\odot\mathrm{low}_C\in\mathbb{R}^{16}\)。

---

## 2. `attn` / `selfattn`（多源 self-attention）

**开关**：`synergy_fuse_mode: attn`（别名 `selfattn`）  
**头数**：\(H=\)`synergy_attn_heads`（默认 2）；\(d_h=d/H\)。若 \(d\bmod H\neq 0\)，代码强制 \(H=1\)。

**输入**：\(\mathrm{tokens}\in\mathbb{R}^{B\times K\times d}\)。

**参数**（每个 synergy 块一份）：

| 模块 | 形状 |
|------|------|
| `qkv` | `Linear(d → 3d)`：\(W_{\mathrm{qkv}}\in\mathbb{R}^{3d\times d}\)，bias \(3d\) |
| `out` | `Linear(d → d)`：\(W_o\in\mathbb{R}^{d\times d}\)，bias \(d\)；**init 全 0** |

**逐步公式**（`_self_attn`）：

1. \(Q,K,V = \mathrm{split}(\mathrm{tokens}\,W_{\mathrm{qkv}}^\top)\)，reshape 为 \([B,H,K,d_h]\)。
2. 分数（**无额外温度**，只除 \(\sqrt{d_h}\)）：

\[
S = \frac{Q K^\top}{\sqrt{d_h}}\in\mathbb{R}^{B\times H\times K\times K},\quad
A = \mathrm{softmax}(S,\ \mathrm{dim}=-1)
\]

3. \(\mathrm{ctx}=A V\) → 拼头 → \([B,K,d]\)。
4. \(u = \mathrm{mean}_{k=1..K}\bigl(\mathrm{ctx}\,W_o^\top\bigr)\in\mathbb{R}^{B\times d}\)。

**无**：残差连到 prod；**无** LayerNorm；softmax 在 key 维。

**2/3/4 源**：同一套 \(K\times K\) attention；\(K=2,3,4\)。

**与 ∏ 区别**：交互是内容相关加权，不是逐元素乘；`out` 初值 0 → 训练早期 \(u\approx 0\)（随后仍经 `proj`）。

**复杂度**：\(O(B H K^2 d_h + B K d^2)\)；参数约 \(4d^2+4d\)（qkv+out）。

**PC 例（\(d=16,H=2,d_h=8\)）**：

\[
\mathrm{tokens}=[\mathrm{low}_P;\mathrm{low}_C]\in\mathbb{R}^{B\times 2\times 16}
\]

\(S\in\mathbb{R}^{B\times 2\times 2\times 2}\) → softmax over 2 keys → 对 2 个 token 做 mean → \(u\in\mathbb{R}^{B\times 16}\)。

---

## 3. `xattn` / `crossattn`（第一源 query，其余 key/value）

**开关**：`synergy_fuse_mode: xattn`（别名 `crossattn`）  
**头数**：同 `synergy_attn_heads`（\(d\nmid H\) 则 \(H=1\)）。

**输入**：同上 tokens；约定 **`name[0]` 为 query 源**（`PC`→P 问 C；`PCT`→P 问 {C,T}；`PCTL`→P 问 {C,T,L}）。

**参数**：

| 模块 | 形状 |
|------|------|
| `xq`,`xk`,`xv` | 各 `Linear(d→d)` |
| `xout` | `Linear(d→d)`，**init 全 0** |

**逐步公式**（`_cross_attn`）：

1. 若 \(K=1\)：直接返回 `tokens[:,0]`（单源不会进 mixer，防御分支）。
2. \(q=\mathrm{xq}(\mathrm{tokens}_{:,0:1})\)，\(k=\mathrm{xk}(\mathrm{tokens}_{:,1:})\)，\(v=\mathrm{xv}(\mathrm{tokens}_{:,1:})\)。
3. 多头：\(q_h\in\mathbb{R}^{B\times H\times 1\times d_h}\)，\(k_h,v_h\in\mathbb{R}^{B\times H\times (K-1)\times d_h}\)。
4. \(S=q_h k_h^\top/\sqrt{d_h}\)，\(A=\mathrm{softmax}(S,\mathrm{dim}=-1)\)（对 \(K-1\) 个 key）。
5. \(u=\mathrm{xout}((A v_h)_{\mathrm{merge}})\in\mathbb{R}^{B\times d}\)。

**无** 额外温度；**无** 与 prod 残差。

**2/3/4 源**：query 始终 1 个；key/value 数为 \(K-1\)（1 / 2 / 3）。

**与 ∏ 区别**：非对称——第一字母源“查询”其余源；不是对称乘积。

**复杂度**：\(O(B H (K-1) d_h + B d^2)\)；参数 \(4d^2+4d\)。

**PC 例（\(d=16,H=2\)）**：P 为唯一 query，C 为唯一 key/value；\(A\) 对 1 个 key softmax → 恒为 1；\(u=\mathrm{xout}(V_C')\)。两源时 xattn 退化为「可学习线性读 C（经 P 的 Q 投影仍参与分数，但只有一个 key）」。

---

## 4. `bilinear` / `tucker`（成对低秩双线性 + 门控残差）

**开关**：`synergy_fuse_mode: bilinear`（别名 `tucker`；**不是**完整 Tucker 核，只是低秩成对积）  
**秩**：\(r=\)`synergy_bilinear_rank`（默认 4）

**输入**：tokens \([B,K,d]\)。

**参数**：

| 模块 | 形状 |
|------|------|
| `left` | `Linear(d→r, bias=False)` |
| `right` | `Linear(d→r, bias=False)` |
| `bilin_out` | `Linear(r→d)` |
| `gate` | `Linear(2d→d)` |

**逐步公式**（`_bilinear`）：

\[
m = \frac{1}{K}\sum_{i=1}^{K}\mathrm{tokens}_{i}
\]

\[
a = \sum_{1\le i<j\le K}
\bigl(\mathrm{left}(\mathrm{tokens}_i)\odot\mathrm{right}(\mathrm{tokens}_j)\bigr)
\in\mathbb{R}^{B\times r}
\]

\[
f = \mathrm{bilin\_out}(a),\quad
g=\sigma\bigl(\mathrm{gate}([m;f])\bigr),\quad
u = g\odot f + (1-g)\odot m
\]

**2/3/4 源**：枚举全部无序对；对数 = \(\binom{K}{2}\)（1 / 3 / 6）。

**与 ∏ 区别**：在秩-\(r\) 空间做成对交互再映回 \(d\)，并用 mean 作门控残差；不是逐元素全维乘积。

**复杂度**：\(O(\binom{K}{2} B (dr + r) + B d^2)\)；参数 \(2dr + rd + d + 2d\cdot d + d = 2dr + (r+1)d + 2d^2 + d\)（含 bilin_out/gate bias）。

**PC 例（\(d=16,r=4\)）**：仅一对 \((P,C)\)：

\[
a=\mathrm{left}(\mathrm{low}_P)\odot\mathrm{right}(\mathrm{low}_C)\in\mathbb{R}^{4},\quad
m=\tfrac12(\mathrm{low}_P+\mathrm{low}_C),\quad
u=g\odot f+(1-g)\odot m\in\mathbb{R}^{16}
\]

---

## 5. `mlp`

**开关**：`synergy_fuse_mode: mlp`

**输入**：`tokens.reshape(B, K·d)`。

**参数**（依赖 \(K\)，故每块一个 mixer）：

\[
\mathrm{Linear}(Kd\to 2d)\ \to\ \mathrm{ReLU}\ \to\ \mathrm{Linear}(2d\to d)
\]

**公式**：

\[
u = W_2\,\mathrm{ReLU}(W_1\,[\mathrm{low}_{s_1};\ldots;\mathrm{low}_{s_K}] + b_1) + b_2
\]

**2/3/4 源**：输入宽 \(2d/3d/4d\)；隐藏层始终 \(2d\)；输出 \(d\)。

**与 ∏ 区别**：拼接后非线性混合，保留各源独立坐标；∏ 强制同维对齐相乘。

**复杂度**：\(O(BKd\cdot 2d)\)；参数 \((Kd)(2d)+2d + (2d)d+d = 2K d^2 + 2d^2 + 3d\)。

**PC 例（\(d=16\)）**：输入 \(32\) → hidden \(32\) → 出 \(16\)。

---

## 6. `softmax_mix` / `mix`（可学习源权重）

**开关**：`synergy_fuse_mode: softmax_mix`（别名 `softmax` / `mix`）

**参数**：\(\ell\in\mathbb{R}^{K}\)，`nn.Parameter(zeros(K))`。

**公式**：

\[
\alpha = \mathrm{softmax}(\ell)\in\Delta^{K-1},\quad
u = \sum_{i=1}^{K}\alpha_i\,\mathrm{tokens}_{i}
\]

无温度（等价 \(T=1\)）；权重 **全局共享**（不依赖 batch / query）。

**2/3/4 源**：\(K\) 维 logits。

**与 ∏ 区别**：凸组合，不是乘积；init \(\ell=0\) → 均匀平均。

**复杂度**：\(O(BKd)\)；参数 \(K\)。

**PC 例**：\(\alpha=(\tfrac12,\tfrac12)\) 起训；\(u=\alpha_P\mathrm{low}_P+\alpha_C\mathrm{low}_C\)。

---

## 7. `prod_attn`（乘性 + self-attn 残差）

**开关**：`synergy_fuse_mode: prod_attn`  
**初值**：`synergy_prod_attn_gate_init`（默认 `0.0`；climb 变体 `-8.0`）

**参数**：self-attn 全套（同 §2）+ 标量 `res_gate`（init = 上述配置）。

**公式**：

\[
u_{\mathrm{attn}} = \mathrm{SelfAttn}(\mathrm{tokens}),\quad
\lambda=\sigma(\texttt{res\_gate}),\quad
u = (1-\lambda)\,\mathrm{prod} + \lambda\, u_{\mathrm{attn}}
\]

- 默认 init 0：\(\lambda=\sigma(0)=\tfrac12\)（prod / attn 各半）。  
- **`synergy_prod_attn_gate_init: -8.0`**：\(\lambda\approx 3\times 10^{-4}\) → 开训 **≈纯 prod**，attn 支路可慢慢学起来（标签 `synfuse-prodattn-gateneg-*-v2`）。

**2/3/4 源**：prod 为 \(K\) 元逐元素积；attn 同 §2。

**与 ∏ 区别**：显式凸混合可学习注意力支路；\(\lambda\to 0\) 时退回 ∏。

**复杂度**：prod \(O(KBd)\) + attn；参数 = attn + 1。

**PC 例（\(d=16\)）**：

\[
\mathrm{prod}=\mathrm{low}_P\odot\mathrm{low}_C,\quad
u=(1-\lambda)\mathrm{prod}+\lambda\,\mathrm{SelfAttn}([\mathrm{low}_P;\mathrm{low}_C])
\]

---

## 8. 模式对照简表

| mode | 融合核心 | 归一化 / 温度 | 残差 | 出维（mixer） | 代码 |
|------|----------|---------------|------|---------------|------|
| `prod` | \(\odot_s\mathrm{low}_s\) | — | — | \(d\) | fallback，无 mixer |
| `attn` | 多源 MHSA + mean pool | \(\mathrm{softmax}/\sqrt{d_h}\) | 无 | \(d\) | `_self_attn` |
| `xattn` | 首源 Q，其余 KV | 同上 | 无 | \(d\) | `_cross_attn` |
| `bilinear` | 成对 \(\mathrm{left}\odot\mathrm{right}\) 低秩 | gate \(\sigma\) | 对 mean | \(d\) | `_bilinear` |
| `mlp` | concat → MLP | ReLU | 无 | \(d\) | `self.mlp` |
| `softmax_mix` | 可学习 \(\alpha\) 加权和 | softmax | 无 | \(d\) | `mix_logits` |
| `prod_attn` | \((1-\lambda)\mathrm{prod}+\lambda\mathrm{attn}\) | 同 attn；\(\lambda=\sigma(g)\) | 有 | \(d\) | `forward` |

之后一律：`proj: d→w` → gate·L2 → 写入 query 拼接。

---

## 9. PC 两源数值骨架（\(d=16\)，教学用）

设 \(B=1\)，`interaction_dim=16`，`synergy_attn_heads=2`，块宽 \(w=16\)。

1. \(\mathrm{low}_P,\mathrm{low}_C\in\mathbb{R}^{16}\)（来自 \(\tanh(W_{\mathrm{int}}h)\)）。  
2. \(\mathrm{prod}=\mathrm{low}_P\odot\mathrm{low}_C\)。  
3. 按 mode 得 \(u\in\mathbb{R}^{16}\)（上表）。  
4. \(r=W_{\mathrm{proj}}u\in\mathbb{R}^{16}\)，\(q_{\mathrm{PC}}=(2\sigma(g(r)))\,r/\|r\|_2\)。

默认北京配置把步骤 1–3 的 16 全部换成 **8**，步骤 4 的 \(w\) 仍常为 **16**（`history_widths` 里 PC 槽）。

---

## 10. 实现注意（与“论文写法”的差）

1. **没有**单独 temperature 超参；attn 分数只除 \(\sqrt{d_h}\)。  
2. **`out` / `xout` 零初始化**：attn/xattn 开训输出近 0，靠后续 `proj` 与训练拉起。  
3. **`prod_attn` 的 \(\lambda\) init=0.5**，不是 0。  
4. **`tucker` 别名 ≠ 高阶 Tucker 核**，实为成对低秩双线性。  
5. **单源块不用 mixer**；只有 `MULTIS`。  
6. 改 `history_width_profile` 只改 \(w\)（块输出），**不改** mixer 内 \(d\)；要 \(d=16\) 需改 `interaction_dim`。
