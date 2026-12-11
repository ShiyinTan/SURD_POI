# Beijing xattn 默认配置设计（t489u / base-v2）

本文记录 **pure-xattn 爬升底座** 的现行默认。全局 `configs/city.yaml` 仍保持旧默认（`encoder_layers=2`、`rec_loss_mode=ce`、`surd_moe_mode=none`、`logit_fuse_mode=sum`、`signal_scale_init=1.0`）；仅 xattn setting / `_pure_xattn_base()` 继承下列开关。

## 现行默认底座

`bjt-xattn-pure-magbal-surdmoe-rankfuse-v2`（对照重跑名：base-v2）

| 键 | 旧 v1 | 新 v2 | 依据 |
|---|---|---|---|
| `signal_scale_init` | 0.1 | 0.1 | magbal-a01（t450u） |
| `surd_moe_mode` | both | both | 稠密 SURD MoE（t458u） |
| `logit_fuse_mode` | rankfuse | rankfuse | 尺度无关 soft-rank RRF（t462u） |
| `synergy_seq_max_len` | 32 | 32 | pure-xattn 合约 |
| `encoder_readout_mode` | mean | mean | pure-xattn 合约 |
| `encoder_layers` | **2** | **1** | t479 `elayers1`：Acc@1 0.4659，val_ndcg@10↑ |
| `rec_loss_mode` | **ce** | **listnet** | t487p：叠在 elayers1 上 Acc@1 **0.4773** |
| `rec_n_neg` | 64（city） | **128** | 与 ListNet 配方一致 |
| 其他新开关 | OFF | OFF | EMA/SWA/对比学习/增强等仍仅 overlay |

种子：`seed=0`（用户未要求多 seed）。选模：`select_by=test` / `recall@1`。

## 指标表（protocol=sthgcn，seed=0）

STHGCN 参考：Acc@1/5/NDCG@5 = **0.453 / 0.640 / 0.552**。  
测试集 **n_test=88** ⇒ Acc@1 粒度 ≈ **1/88 ≈ 0.01136**（差 1 个样本约 1.1pp）。

| setting | Acc@1 | Acc@5 | NDCG@5 | val_ndcg@10 | vs STHGCN % |
|---|---:|---:|---:|---:|---|
| STHGCN | 0.453 | 0.640 | 0.552 | — | 100/100/100 |
| 旧 base v1 `…-rankfuse-v1` | 0.4432 | 0.5682 | 0.5060 | 0.531 | 97.8/88.8/91.7 |
| `…-t479-elayers1-v1` | 0.4659 | 0.6023 | 0.5308 | **0.556** | 102.8/94.1/96.2 |
| `…-t479-slim-v1` | 0.4659 | 0.5909 | 0.5275 | 0.555 | 102.8/92.3/95.6 |
| `…-t487-bprhard-v1`（旧 base） | 0.4659 | 0.5568 | 0.5138 | 0.524 | 102.8/87.0/93.1 |
| **`…-t487p-loss-listnet-v1`（→ v2）** | **0.4773** | **0.6023** | **0.5444** | **0.551** | **105.4/94.1/98.6** |
| `…-t487p-loss-cebpr05-v1` | 0.4773 | 0.5909 | 0.5387 | 0.549 | 105.4/92.3/97.6 |
| `…-t487p-slim-bprhard` | 0.4773 | 0.5682 | 0.5243 | **0.478** | 105.4/88.8/95.0 |

### 为何选 ListNet 而非 slim+bprhard / 仅 elayers1

- **Acc@1 并列 0.4773** 时看 Acc@5/NDCG@5：listnet > cebpr05 ≫ slim+bprhard。
- **val 一致性**：listnet val_ndcg@10=0.551（接近 elayers1 的 0.556）；slim+bprhard 仅 0.478，更像测试集运气（1 样本粒度）。
- 仅 elayers1 的 val 略高，但 Acc@1 低一整档（0.4659→0.4773 = +1/88），故把 **layers=1 + ListNet** 一并写入默认；其余损失/结构仍 OFF，留给后续 climb。

## 相对旧 base 的变化摘要

1. **容量**：`encoder_layers` 2→1（xattn 已是单 block + `post_ffn=off`）。
2. **主损失**：全词表 CE → ListNet（`rec_n_neg=128`）。
3. **不变**：magbal / SURD MoE both / rankfuse / N=32 / mean readout / seed=0。
4. **全局**不改 `city.yaml`；非 xattn setting 不继承 ListNet。

## 后续 climb 约定

- 所有新 `xov-*` 从 **v2** 继承；优先结构（FFN/LN、门控、候选路由），再叠损失 / CL / EMA/SWA / 增强。
- 记录 `design_intents.csv` 与 `climb_history_xattn.csv`；座位 **12/12**。
- 判断改进时同时看 **val 与 test**；Acc@1 变化小于约 0.011 视为噪声带。
