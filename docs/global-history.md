# 按全城签到时间回放历史

该实验入口独立于原始训练和评估脚本。保留原有配置的语义。默认逐城合并 train、validation 和 test 的原始签到，由时间决定可见性。原始文件里的 split 仍然决定监督和评测的目标。每个城市有独立的事件索引，15 个城市共享一套路线排序树。支持 Linux 和 macOS，使用 Python 3、C++17 编译器和 pybind11。首次执行自动编译本地扩展。

## 从当前仓库开始

在仓库根目录执行。使用新的输出目录。训练只用固定版本的 Massive-STEPS tabular 数据。每份数据的 revision 在 `configs/global_revisions.json`。已下载的 Parquet 文件可用 `--raw PATH` 指定，目录内使用 tab_beijing_train.parquet、tab_beijing_validation.parquet 和 tab_beijing_test.parquet 等名称。

```bash
python3 -m pip install -r requirements-global.txt
python3 -m pytest -q tests/test_global_history.py
python3 scripts/global_history.py --out artifacts/clock15 --online
```

默认跑四组历史和时间对照。只重训目标设定时使用下列命令。

```bash
python3 scripts/global_history.py --out artifacts/clock-target --modes all_target --online
```

指定 `--cities beijing tokyo` 后从头训练只在选中的城市拟合。若要得到 15 城共享树在指定城市的结果，使用结果包的 models。假设结果包已解压到仓库根目录，可以这样复现北京和东京。

```bash
K=SURD_POI_GlobalHistory
python3 scripts/global_history.py --out artifacts/clock-bj-tk \
  --cities beijing tokyo --models "$K/models" --online
```

上一版的 Top5 仅作为单独的融合实验。加入 `--base` 会读取结果包里与评测顺序对齐的匿名内部编号，使用验证集调融合权重。只有显式加入 `--tune-test` 才会使用上一版测试集选参预测，并直接在测试集选择新的融合权重。两列保存在不同文件。直接重算完整报告的实验数据可执行下列命令。

```bash
K=SURD_POI_GlobalHistory
python3 scripts/global_history.py --out artifacts/clock-replay --models "$K/models" \
  --online --base "$K/base" --tune-test
python3 scripts/global_summary.py artifacts/clock-replay
```

## 四组对照

| 历史标记 | 索引来源 | 可见时间 |
|---|---|---|
| train_prefix | 训练签到 | 小于等于当前轨迹最后一个已知签到时间 |
| train_target | 训练签到 | 严格小于目标签到时间 |
| all_prefix | 全部签到 | 小于等于当前轨迹最后一个已知签到时间 |
| all_target | 全部签到 | 严格小于目标签到时间 |

当前轨迹前缀在四组里都可作为输入。原始时间精确到秒。索引按时间推进，同秒事件对该秒的所有目标都不可见。前缀对照有自己的截止规则。真实目标时间用于确定观测边界和时间衰减，显式时段与星期特征使用上一次签到时间。真实目标地点不进入特征函数。每批核对游标与二分搜索计数。原始轨迹中重复签到去重，未被选作预测样本的行仍进索引。时间并列的签到计入后续访问统计，不建立存在歧义的相邻转移。

保留训练集词表作为固定输出空间，验证和测试每条轨迹取最后一步，去掉训练中未见的用户和目标地点。未知用户和地点在历史内有不同编号。当前前缀最多 50 步，跨轨迹访问记忆没有这项截断。个人记忆排除当前轨迹，该前缀另行建模。候选来自用户访问、前缀、已发生的转移、共访、类别、热度和可见的地理邻居。没有召回的目标仍计入分母。

## 训练和审计

- 每城按固定 seed 0 选至多 1,500 个合格 Train 轨迹末步作为树的监督样本。相同查询用于四组。只有能召回正例且至少两个候选的组提供训练梯度。共享树使用 104 个历史特征和 8 个从 26 维 SURD 汇总的特征。独立对照会重新拟合 120 棵树。另将 all_target 的树冻结后分别输入两种 train 历史，检查同一模型下的变化。
- SURD 对无歧义的已到达转移建立联合表，P、C、T、L 用该轨迹的历史前缀编码。最初 256 个合格转移含末端整个时间桶用于量化器初始化，后续累计量到上一批约 1.5 倍时发布快照。按时间边界选取已发布的最新快照。第一份发布前置零。索引每次到达都更新，SURD 有快照延迟。
- 离线模型的权重从所有选中的训练样本学习，日期可能晚于某条测试样本。实验另提供 `--online` 作为独立的参数时序检查。它逐城使用预设初始系数，对合格 Train 前缀按已知前一步做约 1/16 的确定性抽样，不使用轨迹末步标记。按本地日累计梯度，下一日更新。测试查询不会用于更新参数。所有历史记录仍按秒推进。该模型为在线线性排序器，不能把它的绝对成绩与树之间的差距归因于时间条件。
- `metrics.csv` 以 0 到 1 的比例记录指标。history 与 model 同名的行为各自重训的对照。model 为 all_target、history 为 train 开头的行使用固定树。online 为按日更新的线性对照。base 和 blend 为附加融合。后缀 val 和 test 表示融合的选参集。逐样本输出保存于本地 results 目录，避免公开这些数据。
- `paired.csv` 的 scope_at_target 是核心比较，按目标截止时从 train 扩展到全城历史。scope_at_prefix 为前缀时刻的相同对比。train_clock 和 all_clock 只改变截止点。joint 同时改变两项。fixed 表示固定树，scope_online 对比按日更新模型。差值以百分点计。audit.json 记录各个 split 的可见事件统计，Train 部分按抽样前的合格末步统计。
