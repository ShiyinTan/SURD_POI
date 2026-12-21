# Depart 和 Pref 的时间截断

适用于 SURD_POI 提交 `fdd0985`，已包含 PR #80–82。分支文件标记为 `train_as_of_v1`。当前 Tokyo、Beijing 和 Bandung 的融合配置使用 `test_context: train`。

## 应用补丁

从没有应用过旧版时间修复的工作区开始。将 `SURD_POI_Causal_fdd0985.patch` 放在仓库根目录，运行以下命令。

```bash
git apply --check SURD_POI_Causal_fdd0985.patch && git apply SURD_POI_Causal_fdd0985.patch
python -m pytest -q tests/test_city_branch_causal.py tests/test_city_branch.py tests/test_city_branch_cpu.py tests/test_fusion_weights.py
```

## 已有实验目录

先停止或等候正在读写该目录的任务，备份需要留存的分支和实验结果。每个独立的 prepared 目录都要生成新分支文件。以下为 Tokyo 示例，可按表格替换 CITY 和 SETTING。

| 城市 | CITY | SETTING |
|---|---|---|
| Tokyo | tokyo | tokyo-sota 或 tokyo-sota-lr002 |
| Beijing | beijing | beijing-sota |
| Bandung | bandung | bandung-t599-timed 或相应的 bandung-a1-fuse-* 配置 |

```bash
CITY=tokyo
SETTING=tokyo-sota
DATA="results/$CITY/$SETTING/prepared"
python scripts/fit_city_branch.py --data "$DATA" --city "$CITY" \
  --config "configs/$CITY/$SETTING.yaml" --depart --pref
```

- 升级会从 examples.pt 的 train 部分生成 depart.npz 和 preference.npz，替换原 depart.npz 并更新 meta.json。已有 tree.txt、evidence.npz 和 PPT checkpoint 保持不变。旧 preference.npy 不再读取。定制过 city_branch_dir 时，用 --out 指向实际分支目录。
- 四路融合首次运行且没有 Tree 时，改用 --all。Bandung 启动器会在运行时检查来源目录 `results/bandung/bandung-t599-timed/prepared` 和每个已有实验目录。旧目录已有 Tree 时只升级 Depart 和 Pref。缺少 Tree 时沿用 CITY_BRANCH_MAX_TRAILS，默认上限为 20000。新生成的分支不需要再手工升级。
- 新版会拒绝加载旧静态表或签到记录不一致的两个分支。调权缓存按版本和输入文件隔离。训练缓存包含查询时刻和实际输入。
- run_all.py 的 --resume 会重新运行使用过 Depart 或 Pref 且缺少当前时间标记的旧融合实验，可能覆盖该目录的旧报告和检查点。保留旧结果时请先备份。已在运行的 Python 进程要重启后才能使用补丁。

## 验证

用已有检查点对比时建议显式指定当前的融合权重，避免沿用旧检查点里记录的分支开关。以下命令适用于上面的 Tokyo 示例。

```bash
python scripts/evaluate.py --data "$DATA" --ckpt "$DATA/checkpoints/best.pt" \
  --split validation --fusion-weights configs/fusion/sota_tokyo.yaml
```

检查输出中的 city_branch_time_policy 是否为 train_as_of_v1。正式报告应在新流程下用验证集重新选轮次和权重。本补丁没有更改 select_by 或搜索策略。

## 时间规则

每条查询仅使用签到时间不晚于 as_of 的训练记录。首条完整前缀的起点在该前缀的 as_of 可见，转移目的地到训练样本的 target_time 才可见。截断前缀不作为新轨迹的首条签到。验证和测试标签不参与更新。不受时间约束的合并历史或混入其他划分的训练前缀需重新准备。

- Depart 按签到时间对全局、用户、上一个 POI、类别、小时五组参数做单遍 AdaGrad 更新。首签到权重为 0.35，每次到达权重为 1.0，避免使用未来的轨迹长度。起点坐标在首签到时写入，后续转移的起点坐标在转移完成时写入。原始打分公式和距离惩罚保持不变。与原先全量九轮训练相比，更新顺序、轮数和部分权重有变化。优化器仅为实际更新的行分配累积量。
- Pref 仅对该用户可见的签到按原轨迹顺序重新拟合一行，保留九轮 SGD。未知用户或无历史的用户得到零向量。
- 评估和调权按 as_of 安排 Depart 打分，保留 PPT 批次与输出顺序。逆序查询缺少对应缓存时，从零回放训练事件，重置参数、优化器状态和坐标。
- 时间限制适用于 Depart 和 Pref。固定训练词表、PPT、SURD 先验、Tree 和选模过程仍需单独评估。
