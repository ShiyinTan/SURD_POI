# Beijing SourceEncoder：序列如何压成 \(h_s\)（t430u）

## 1) 压缩发生在哪里

- **编码器类型**：不是 GRU / pooling。每个源 \(s\in\{P,C,T,L\}\) 各自一套 **因果 Transformer**（`CausalEncoder` → `EncoderLayer` → `MultiHeadSelfAttention` + FFN）。
- **位置编码**：共享的可学习 `nn.Embedding(max_history, d_model)`，按绝对步下标 `0..T-1` 相加（`SourceEncoder.forward`）。
- **时间特征**：`T` 源用 `Linear(TIME_DIM→d)`；`TIME_DIM=6` 含 hour/dow 正余弦、`log_gap_hours`、`gap_valid`。默认 **没有**跨源的间隔感知位置偏置（`encoder_time_gap_pos=false`）。
- **Mask**：`key_padding = ~batch.valid`（右填充）；注意力另加因果上三角，禁止看未来步。
- **读出（压缩点）**：`SourceEncoder.forward` 在因果编码得到 `states[B,T,d]` 后，默认

```text
hidden[s] = states[rows, last]   # last = last_valid_index(batch.valid)
```

  即 **取最后有效步**（不是 mean / 注意力池化）。函数：`last_valid_index` + `_readout`（默认 mode=`last`）。
- **`max_history`**：`configs/city.yaml` 默认 **50**；超长 prefix 直接报错。
- **`token_deltas`**：可选，在进 Transformer 前加到 token 上（embed fusion）；不改变“最后一步读出”本身。
- **per-step 表示**：默认路径 `encode_query` 只拿 `hidden`；**整段 `states` 被丢弃**。仅当 `return_states=True`（例如 `logit_expr_mode=cross_attn`）才保留全序列。

## 2) \(h_s\) 之后还剩什么

| 问题 | 答案 |
|------|------|
| \(h_s\) 形状 | **是**，每个源一个向量 \(\mathbb{R}^{B\times d_{\mathrm{enc}}}\)（`encoder_dim`，默认 32） |
| 顺序 | Transformer 因果注意力已写入最后一步；读出后 **显式序列轴消失** |
| 间隔 | 仅间接触入：`T` 的 `log_gap` 特征 +（可选）`encoder_time_gap_pos`；P/C/L 默认只有绝对位置 id |
| 重复 / 局部窗口 | 无显式保留；只能靠注意力间接编码进最后一步 |
| InteractionBlocks `base`（H\*） | `packed = [h_P;h_C;h_T;h_L]`，仍是 **4 个向量拼接**，**不再含时间步**；base 块没有额外序列信息 |

结论：默认路径下序列结构在 **last-valid readout** 被压成单向量；后续块无法再访问中间步。

## 3) 默认关闭的结构性开关（已入队头）

| 开关 | 含义 |
|------|------|
| `encoder_readout_mode=mean` | 有效步 masked mean |
| `encoder_readout_mode=attn` | 可学习 score 注意力池化 |
| `encoder_readout_mode=multi` | last∥mean∥attn → Linear→\(d\)（init≈恒等 last） |
| `encoder_readout_mode=lastk_attn` + `encoder_readout_k` | 最近 k 有效步上注意力池化 |
| `encoder_time_gap_pos=true` | 用 `(log_gap, gap_valid)` 加性间隔位置偏置（零初始化） |

配方族名：`序列读出` / tag `seqread-*`。默认仍是 `last`，不影响旧实验。

## 4) 首批 Acc@1（JST 2026-12-11 ~22:11，protocol=sthgcn）

STHGCN Acc@1 = **0.453**。队头已入 80 个 `seqread-*`；座位 12/12。

| setting（摘） | mode | Acc@1 | vs STHGCN |
|---|---|---:|---:|
| `…sessiongap-seqread-attn-v1-…` | attn | **0.3977** | **−12.2%** |
| `…knndistancekm7p0-seqread-attn-v1-…` | attn | 0.3750 | −17.2% |
| `…knndistancekm7p0-seqread-attn-timegap-v1-…` | attn+timegap | 0.3523 | −22.2% |

首波尚未超过 lead（0.4545）或 STHGCN；`multi` / `mean` / `lastk_*` 仍在跑。
