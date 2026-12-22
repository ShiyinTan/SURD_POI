# SURD_POI 复现任务交接

请在 [ShiyinTan/SURD_POI](https://github.com/ShiyinTan/SURD_POI) 的干净工作区执行随附补丁，先在指定 GPU 上验证北京，再完成 15 城复现。报告实际设备、验证结果、指标和输出路径。若 CUDA 不可用，请保留首条错误和设备诊断，可另跑 CPU 对照并明确标注设备。

**只需本说明与 `SURD_POI_Agent_6e00ed2.patch` 两个附件。** 请将补丁按原文件保存至磁盘，使用 Git 直接应用。无需将补丁全文送入模型上下文，逐行复制、网页预览或聊天框粘贴可能截断二进制段。补丁已包含此前的 GPU 改动，请勿叠加旧补丁。源码基线为 `6e00ed24234ddc13417875dc366117771aed1665`。

## 1. 按顺序执行

### 1.1 应用补丁

在已有 GitHub 仓库的根目录启动。假设两个附件位于仓库上一级，实际位置可自行调整。以下命令新建独立工作区，保留本地已有改动。

```bash
set -e
PATCH="$(realpath ../SURD_POI_Agent_6e00ed2.patch)"
git fetch origin main
git worktree add --detach ../SURD_POI_agent_run 6e00ed24234ddc13417875dc366117771aed1665
cd ../SURD_POI_agent_run
git apply --check "$PATCH"
git apply "$PATCH"
sha256sum -c configs/global/replay_files.sha256
```

若已有该提交且环境无法联网，可省略 fetch。已在对应的干净工作区时可直接执行最后三条。若校验失败，优先检查是否收到完整附件、提交是否正确及是否重复应用。不要使用跳过失败文件的方式继续。

### 1.2 环境和北京验收

Linux x86-64，Python 3.12，C++17 编译器和 OpenMP 运行库。目标机器驱动为 575.57.08，使用 PyTorch 2.14.1 的 cu126 wheel。普通回放无需 nvcc。若 Ubuntu 24.04 缺少系统依赖，所需软件包为 `build-essential python3.12-dev python3.12-venv libgomp1 curl`。首次安装 Python 依赖需要联网。已有 Python 3.12 环境可用 `PYTHON_BIN` 指定解释器路径。

```bash
nvidia-smi
bash scripts/setup_replay.sh cuda
source .venv-replay-cu126/bin/activate
python scripts/global_history.py --config configs/global/replay.yaml --cities beijing
```

安装脚本会执行北京预检查，真实树模型在所选设备上的合成输入分数须与 CPU LightGBM 对齐。正式运行还会检查第一批真实候选分数。北京数据随补丁附带，无需另行下载。验收应显示 `Reference OK: 6 metric rows`，共享树命中 39/88，test 选参融合命中 44/88。若只分配了物理卡 2，可先执行 `export CUDA_VISIBLE_DEVICES=2`，进程中仍使用 `cuda:0`。

### 1.3 复现 15 城

```bash
python scripts/fetch_replay_data.py
python scripts/global_history.py --config configs/global/replay.yaml
```

下载脚本通过 curl 从 Hugging Face 获取另外 14 城共 42 个分片，使用固定提交并验证新下载文件的 SHA-256。已有同名本地文件会保留，需确保数据版本一致。中断后可重跑。若已有全部原始 Parquet，直接在第二条命令末尾加 `--raw /path/to/data` 即可，目录中应有 `tab_tokyo_train.parquet`、`tab_tokyo_validation.parquet`、`tab_tokyo_test.parquet` 等 45 个文件。

验收应显示 `Reference OK: 90 metric rows`。每次在 `artifacts/global_时间戳/` 生成新结果。请返回 `run.json`、`metrics.csv`、`audit.json` 的实际位置及命令输出。北京和 15 城均须分开报告 `all_target`、`blend_val`、`blend_test`。核对模型列时也要确认 `history=all_target` 和 `split=test`。默认使用冻结模型，换用训练配置时请保留全部城市。

## 2. 对照结果

所有指标均在 test 上评估。15 城宏平均对城市等权，命中数直接按样本累计，所以 37,494 除以 175,715 得到的是另一种平均值。

| 模式 | 15 城 Acc@1 | Acc@5 | NDCG@5 | Top 1 命中 | 北京 Acc@1 | 北京 Acc@5 | 北京 NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `all_target` 共享树 | 23.69% | 40.93% | 32.88% | 36,565 | 44.32% | 62.50% | 54.54% |
| `blend_val` 验证集选参 | 23.77% | 41.90% | 33.37% | 37,017 | 43.18% | 62.50% | 53.65% |
| `blend_test` 测试集选参 | **24.97%** | **43.38%** | **34.59%** | **37,494** | **50.00%** | **70.45%** | **60.24%** |

**北京单城训练和只评测北京是两个实验。** 这次用 `train.yaml --cities beijing` 重训得到 36/88。用 15 城共享树只评测北京得到 39/88。融合的 44/88 来自上一版 test 选参排名，首位权重为 0，旧模型第一名被保留。融合将北京前五命中从 61/88 提升至 62/88。东京和 Bandung 的 `blend_test` 首位分别为 262/946 和 2,301/9,913。

### 历史与选参

同一城市内合并所有 split 的原始签到。对于每个训练、验证或测试目标，历史只含时间严格小于目标时刻的事件，排除同秒和未来记录。输出 POI 词表由 Train 确定，监督只用 Train，评测保留原始目标过滤规则。目标时刻用于截止和衰减。该设定假定目标时间已知。离线共享树仍在所有抽到的 Train 目标上拟合，这些目标的时间可能晚于部分评测查询。它不能代表逐时在线更新模型的效果。

冻结回放只读取旧排名和已选好的权重，不重新用测试标签搜索参数。`blend_test` 保留了上次 test 选参的偏差。旧分支的开发也参考过 test，`blend_val` 是选参方式的对照。两套融合均复用历史模型排名，只有 `all_target` 单分支完整对应这里的全城时间规则。若要检验泛化，应另留未参与开发的数据。

## 3. 配置和训练

| 配置文件 | 作用 |
|---|---|
| `configs/global/replay.yaml` | 加载已训练的树和旧模型排名。默认设备为 `cuda:0`，不会静默切换为 CPU |
| `configs/global/train.yaml` | 从原始数据训练 15 城共享树，默认 CPU，所有训练超参数可直接修改 |
| `configs/global/fusion.json` | 每城的 val 和 test 权重。first 决定第一名，rest 决定剩余名次。每项依次为新树的权重和温度 |
| `configs/global_revisions.json` | 每城 Massive-STEPS 数据的固定提交 |
| `requirements-replay.txt` | 除 PyTorch 以外的直接依赖，含 LightGBM 4.7.0 和 pybind11 3.1.0 |

默认从每城抽最多 1,500 个 Train 轨迹末端目标，抽样和树种子都是 0。15 城共抽 21,400 个目标，保留有正例和至少两个候选的 11,832 组，共 1,050,594 行。112 个特征由 104 个时序与路线特征和 8 个 SURD 汇总值组成。SURD 先验使用 8 簇、kappa_n=10、kappa_I=0.5，首个快照在至少 256 个有效转移后发布，后续规模约乘 1.5。相同秒的事件一起更新。实现位于 `src/data/global_prior.py`。

树模型使用组内 softmax，120 轮，学习率 0.08，15 个叶子，max_bin 为 63，feature_fraction 为 0.85，CPU 拟合固定单线程及按列构建。命令行可以覆盖 YAML 的设备、城市、批量和目录。从头训练时保留所有 15 城，先运行下面第一条即可得到共享树。第二条增加旧排名，能在同一次运行里重训共享树并核对三种口径。两条可以任选一条。

```bash
python scripts/global_history.py --config configs/global/train.yaml

python scripts/global_history.py --config configs/global/train.yaml \
  --device cuda:0 --base SURD_POI_GlobalHistory/base \
  --frozen configs/global/fusion.json --reference SURD_POI_GlobalHistory/metrics.csv
```

这里的重训范围是全城历史分支。旧模型的排名文件已经冻结，不能用来预测新的数据集。重训树保存为输出目录下的 `models/all_target.txt`。参考文件 SHA-256 为 `198528ba51cb468a05942dcc9813a9925abe16869803ad2f2afb3439d6c2555b`。不同平台的数值库可能使重训有差异。优先用冻结树核对指标。

若希望完整回放上次四组历史对照和在线模型，运行下列命令。额外的 `online` 是逐日更新的线性对照，不参与融合。

```bash
python scripts/global_history.py --config configs/global/replay.yaml \
  --modes train_prefix train_target all_prefix all_target --online
```

## 4. GPU 与 CPU 的分工

`device` 控制推理。PyTorch 在 CUDA 上并行遍历每批候选和全部树，使用 float64 比较阈值，CPU 按树顺序累加叶值以稳定并列排序。数据准备、SURD 先验、候选检索、排序、融合仍在 CPU 上。脚本会在正式运行前用合成输入、正式打分时用首个真实批次与 CPU 参考值核对。首批外的结果通过最终参考指标核对。没有实测整条流水线的 GPU 加速比。

`train_device` 独立控制 LightGBM 建树。CPU 拟合配合 GPU 打分即可复现原方案。若另做原生 CUDA 建树实验，需 Linux、含 nvcc 的 CUDA Toolkit 和 CUDA 版 LightGBM。下面的安装命令只用于可选实验，建议使用单独虚拟环境。自检会先用相同的自定义目标训练两棵小树。即使用 GPU 建树，组内梯度仍由 CPU 计算，模型和指标可能变化。

```bash
nvcc --version
python -m pip install --no-cache-dir --force-reinstall --no-deps --no-binary lightgbm \
  --config-settings=cmake.define.USE_CUDA=ON \
  --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=native lightgbm==4.7.0
python scripts/global_history.py --config configs/global/train.yaml \
  --device cuda:0 --train-device cuda:0 --check
python scripts/global_history.py --config configs/global/train.yaml \
  --device cuda:0 --train-device cuda:0
```

只想核对 CPU 原实验时，可以在已装 cu126 的环境里直接加 `--device cpu`。无 NVIDIA 设备时也可以独立安装 CPU 环境。

```bash
bash scripts/setup_replay.sh cpu
source .venv-replay-cpu/bin/activate
python scripts/global_history.py --config configs/global/replay.yaml --device cpu --cities beijing
```

## 5. 常见问题

| 现象 | 优先排查 |
|---|---|
| `CPU-only PyTorch` 或 `torch.version.cuda=None` | 用 `.venv-replay-cu126/bin/python`，检查 shell、Jupyter 内核与 pip 是否使用同一环境 |
| `cuda:0 unavailable` | 在同一个容器或作业中检查 `nvidia-smi`、设备分配和 `CUDA_VISIBLE_DEVICES`。若只暴露物理卡 2，进程中通常应指定 `cuda:0` |
| `Python.h`、`c++`、`libgomp.so.1` 缺失 | 安装匹配 Python 版本的开发头文件、编译器和 libgomp1 |
| 显存不足 | 从 `--chunk-rows 2048 --batch-size 256` 开始。前者控制 GPU 候选行数，后者控制一次检索的查询数 |
| `CUDA Tree Learner was not enabled` | 普通回放只需 PyTorch CUDA。训练指定 `--train-device cpu`，只有原生 GPU 建树才需要重编 LightGBM |
| `ledger mismatch` 或 `Reference` 不一致 | 使用固定版本的原始分片和补丁内的旧排名重跑，检查是否误用了其他城市、抽样参数、旧缓存或数据版本。切勿关闭目标对齐检查 |
| 输出只有较低的 Acc@1 | 核对入口、配置名、`model` 列和是否为 15 城共享训练。仓库 `scripts/train.py` 与 `scripts/run_all.py` 属于另一条模型流程 |

诊断时可保存以下两条命令的输出。第一条报告驱动和卡，第二条打印 Python 依赖、设备和推理检查结果。

```bash
nvidia-smi
.venv-replay-cu126/bin/python scripts/global_history.py --config configs/global/replay.yaml --check
```

## 6. 文件来源和验证范围

补丁包含四组训练好的 LightGBM 树、15 城旧排名、参考指标、融合参数、北京的 3 个分片和下载脚本。北京分片取自 CRUISEResearchGroup 公开发布的 Massive-STEPS，保留 user_id、trail_id、venue_id、timestamp、venue_category_id、latitude、longitude 七列，去掉名称和地址等字段。数据仍包含坐标和轨迹，请按研究数据管理。数据源和许可证见 replay_data/DATA_SOURCES.txt 与 replay_data/LICENSE-Apache-2.0.txt。

此前已在 CPU 上核对 15 城全部 87,283 个验证目标和 175,715 个测试目标，重训共享树与归档文件逐字节一致。制作补丁的环境没有 NVIDIA GPU。请在实际机器运行自检，不能把 CPU 验证写成 GPU 验证。若 agent 所处环境与本地 GPU 服务器隔离，需在能访问该显卡的环境运行。

环境参考见 [PyTorch 官方版本与 wheel 列表](https://pytorch.org/get-started/previous-versions/)、[NVIDIA CUDA 12.6 驱动兼容表](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-toolkit-release-notes/index.html) 和 [LightGBM CUDA 构建说明](https://pypi.org/project/lightgbm/)。
