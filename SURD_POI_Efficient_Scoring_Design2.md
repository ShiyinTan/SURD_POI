# 基于逐 POI 的 SURD 先验与用户表示的下一地点推荐

**方法与实现规范 · Massive-STEPS · 单城市全库排序**

给定同一条轨迹中已经发生的签到以及预测时可用的用户表示，模型输出该城市训练词表中每个 POI 成为下一站的分数。时间敏感的早餐店和依赖“时间与位置”组合的剧场，可以从同一条轨迹获得不同的证据强度。为使这种差异可训练、可解释且适用于大词表，模型把一次预测拆成两部分：轨迹与用户共同生成一次查询向量 $q$，每个 POI 在输出矩阵中拥有独立的一行分块权重。一次矩阵乘法得到全库分数。离线的逐 POI SURD 分解通过训练损失约束来源权重，预测时只需模型参数和当前输入。

## 1. 任务与接口

在城市 $c$ 中，记训练签到中出现的不同地点集合为 $\mathcal V_c$，$V=|\mathcal V_c|$。用户 $u$ 的一条 trail 包含按时间排列的签到 $e_j=(p_j,c_j,t_j,\ell_j)$，依次为地点、类别、时刻和位置。为预测 $y=p_{j+1}$，取截至 $j$ 的最后 $N_{\max}$ 次签到，构造四路对齐历史 $X=(X_P,X_C,X_T,X_L)$。预测时刻定义为最后一个可见签到之后；外部用户特征也必须在此时可用。每个样本的监督标签是 $y$ 在 $\mathcal V_c$ 中的整数行号。

$$
q_i=f_\theta(X_i,u_i)\in\mathbb R^D,\quad
z_{iy}=q_i^\top w_y+b_y,\quad
p_\theta(y\mid X_i,u_i)=\frac{\exp z_{iy}}{\sum_{k\in\mathcal V_c}\exp z_{ik}}.
$$

| 接口 | 输入 | 输出 |
|---|---|---|
| 训练前向 | 四路历史、有效位置掩码、用户键与可用时间 | 原始分数 $Z:[B,V]$ |
| 训练目标 | $Z$、真实地点行号 $[B]$、离线先验及可靠性 | 推荐损失、SURD 辅助损失及其加权和，均为标量 |
| 推理 | 与训练前向相同的可见输入、返回个数 $K$ | 按分数降序排列的原始 venue ID 和分数，各为 $[B,K]$，$1\le K\le V$ |
| 单条结果解释 | $q_i$、预测地点的参数行 $w_y$、偏置 $b_y$ | 16 个轨迹块贡献、1 个用户块贡献和偏置，相加还原该地点的 logit |

这里的全库始终指**当前城市训练词表**。接口没有逐样本的候选 ID 列表。输出层仍要计算 $V$ 个内积，但 4 个序列编码器、15 种来源变换和用户表示均不随 $V$ 重复计算。

## 2. Massive-STEPS 数据契约

### 2.1 数据源、数据列与词表

默认使用官方城市数据集的 **tabular** 配置，其 train、validation、test 三个 split 各自包含逐签到记录。官方 default 配置提供文本形式的 inputs 和 targets，部分提示包含预测目标的时间。本方案直接读取结构化字段，时间输入来自已观察签到。以下以官方上海数据卡为格式依据；城市目录的名称由配置明确给出。[Massive-STEPS 上海数据卡](https://huggingface.co/datasets/CRUISEResearchGroup/Massive-STEPS-Shanghai/blob/main/README.md) · [官方项目](https://github.com/cruiseresearchgroup/Massive-STEPS)

~~~python
from datasets import load_dataset

splits = load_dataset("CRUISEResearchGroup/Massive-STEPS-Shanghai", "tabular")
train_rows = splits["train"]
val_rows   = splits["validation"]
test_rows  = splits["test"]
~~~

| 原始字段 | 使用方式 |
|---|---|
| trail_id、user_id | 以数据集城市、user_id、trail_id 确定一条轨迹。user_id 还用于读取用户表示。固定并序列化原始键的规范化方式 |
| venue_id | 构造历史 P、唯一监督标签以及输出词表。保留原始 ID 到输出行号的双向映射 |
| venue_category_id、venue_category_id_code | 构造历史 C。本实现默认选稳定的 venue_category_id；已有流水线若使用 code，应先核对跨 split 映射一致性，并沿用与先验缓存相同的类别键 |
| timestamp | 解析历史签到时间并排序，构造 T、历史截断与快照查询时间。记录所用时区和单位 |
| latitude、longitude | 构造 L，保留精确坐标缺失标记；城市中心坐标属于另一种空间粒度 |
| venue_city、venue_country、name、address 等 | 可用于核验和结果展示。模型所属城市由数据集配置确定，避免按 venue_city 字符串误删同一城市数据集中的近郊记录 |

每城独立拟合词表、训练模型、报告指标。输出索引为 $0,\ldots,V-1$。P 输入可约定 PAD=0、UNK=1、已知地点输入索引为输出索引加 2。C 使用独立 PAD/UNK。用户查表模式以 0 表示未知用户，训练集已知用户从 1 开始编号。外部图使用原始用户键及其显式映射，禁止假设图的行号与推荐模型的用户索引相同。

### 2.2 前缀、目标与评价单位

1. 保留发布的 split。先核对轨迹键在各 split 的归属，再在每个 split 内按轨迹分组、按 timestamp 和可靠的原始事件顺序稳定排序。已确认为重复导入的记录只保留一次；相邻两次访问相同 POI 仍可构成两个真实事件。同时间戳缺少可靠顺序时，剔除依赖该组内部先后关系的预测样本，保留排除计数。
2. 本文的训练配置采用 **all-prefix**：一条长度 $m$ 的有效 trail 最多生成 $m-1$ 个目标。样本键固化为 city、split、user_id、trail_id 及目标事件位置。先确定目标位置，再对四路共同截取最近 50 次已有签到。窗口内第一个时间差和空间位移的有效标记均置零。
3. 本文的独立验证/测试配置采用 **last-only**：每条有效 trail 取最后一次访问为目标。与项目 STHGCN 对照时，以该基线实际导出的可评估样本清单为共同评价单位，精确匹配轨迹和目标位置，并记录过滤数量。若该清单采用其他目标位置，以清单为准，单独命名协议。训练前缀扩增、验证/测试策略均写入实验配置。
4. 词表仅从 train 构建。验证/测试中未见的历史地点映射到输入 UNK；未见的目标地点无法由当前闭集模型命中。分别报告全部有效目标数、闭集目标数和覆盖率，以及注明分母的排名指标。一个 split 的真实目标不会用来拟合先验、位置变换或用户图。
5. 示例：用户 7 的 trail 为 $[17,42,19,83]$。预测 83 时，唯一可见的签到是前三次，user_id 为 7，as_of 为第 3 次签到时间，label 为 $\mathrm{out\_id}(83)$。训练时还可由该 trail 生成 42、19 两个更早的目标。预测不需要知道第 4 次签到何时发生。

### 2.3 批张量

记 $B$ 为 batch 大小，$N\le50$ 为该批最长前缀（或固定补齐长度）。统一右侧 padding。每城单独组批，batch.city 由数据集配置提供。每条样本至少有一次有效签到。数值无效项填有限值，并用标记区别于真实零值。

| 张量 | 类型和形状 | 内容及约定 |
|---|---|---|
| poi、category | int64，各 $[B,N]$ | 当前前缀中 P、C 的输入索引 |
| time | float32，$[B,N,6]$ | 小时 sin/cos、星期 sin/cos、与上一历史签到的 $\log(1+\Delta t_{\rm hours})$、gap_valid |
| loc | float32，$[B,N,8]$ | 球面三维坐标、$\log(1+\Delta d_{\rm km})$、方位角 sin/cos、coord_valid、step_valid |
| valid | bool，$[B,N]$ | 真表示已观察签到。作 Transformer key padding mask 时传入其取反 |
| uid、raw_user_key、as_of | 分别为 int64 $[B]$、长度 $B$ 的键数组、时间 $[B]$ | Embedding 模式使用 uid；GNN 模式以城市、原始用户键和 as_of 查找合法行 |
| y、target_event_key | int64 $[B]$、长度 $B$ 的键数组 | y 供训练/评价使用，事件键用于去重与协议对齐；两者不参与查询构造 |

经纬度（弧度）$(\phi,\lambda)$ 转成 $(\cos\phi\cos\lambda,\cos\phi\sin\lambda,\sin\phi)$。距离、方位角均由窗口内相邻历史坐标计算。无效坐标或无前序点时，相应位移和方向填零；零位移时方向填零。缺少类别可用 UNK，不能把四路分别删除缺失值后再按位置拼接。

## 3. 离线估计逐 POI 的 26 维 SURD 先验

本节中的四个统计来源始终是 $P,C,T,L$。用户身份与 GNN 表示是额外的预测上下文，不参与这一分解。统计目标描述地点在给定历史来源上的预测信息，其中 U 表示 unique，用户模块统一写作 user。[SURD 原论文](https://doi.org/10.1038/s41467-024-53373-4)

**离散化与联合表。** 每个合法训练参考样本 $(X,y)$ 先对四路独立生成固定摘要。沿用项目量化器：P/C 采用固定种子的 ID 哈希表示，T/L 用上述数值特征，各路独立汇总末步、衰减均值、均值与长度，再在参考训练段拟合标准化和 K-means。记录哈希、中心数、中心和时间边界。由冻结量化器得到 $s=(s_P,s_C,s_T,s_L)$。每个真实目标事件只向稀疏联合表 $n(y,s_P,s_C,s_T,s_L)$ 加 1。所有非空来源子集 $A$ 的频数均从这一张表边缘化。对有观测的 $y$ 计算

$$
I_A(y)=\sum_{s_A:p(s_A\mid y)>0}p(s_A\mid y)
                    \log_2\frac{p(s_A\mid y)}{p(s_A)}.
$$

**排序分配。** 单源信息由小到大排列。从零开始，每次增量分给尚处于当前信息水平及以上的来源集合：集合只剩一个来源时记入该来源的 U，集合含多个来源时记入对应 R。对二至四阶分别按同阶 $I_A(y)$ 升序排列，其增量为 $\max(0,I_A(y)-\max(m_{k-1},a_{\rm prev}))$，其中 $k=|A|$，$m_{k-1}$ 为上一阶所有组合的最大信息，$a_{\rm prev}$ 为当前阶前一个值，初始为零。该增量记入 $S_A$。同阶并列按固定来源索引稳定排序并保存规则，以便复现与敏感性检查。

固定多来源列顺序为 PC、PT、PL、CT、CL、TL、PCT、PCL、PTL、CTL、PCTL。输出按 $[U_{P,C,T,L};R_{11};S_{11}]$ 存储。验证 26 项非负（容许数值误差），每行和等于 $I_{PCTL}(y)$。令 $I_y$ 为该总量，$n_y$ 为支持事件数。有效行先归一化为 $r_y$，再收缩为

$$
a_y=\frac{n_y}{n_y+\kappa_n},\qquad
\bar r_y=a_y r_y+(1-a_y)r_{\rm global},\qquad
\omega_y=a_y\,\frac{I_y}{I_y+\kappa_I}.
$$

$r_{\rm global}$ 由各原始行按参考集频率加权平均后归一化。无有效本地信息时，令 $\omega_y=0$，全局行可作占位；全局也无信息时使用零占位。保存 raw、normalized、prior 三张 $[V,26]$ 表、$\omega:[V]$、标记与列名。索引按**输出行号**对齐。

**一次建表的默认协议。** 从 train 固定较早参考段 $\mathcal D_{\rm ref}$，使其最后可用目标严格早于边界 $t_0$。只拟合一次量化器和联合表。推荐主损失可覆盖完整 train；只有 $\mathrm{as\_of}_i\ge t_0$ 的训练样本参与先验监督。这样早期样本不会通过辅助损失接触自己的未来统计。官方 split 的离线比较与“任一预测日期都只能使用更早训练过的模型”的日历回测是不同的评价协议；后者还需相应裁剪模型训练数据、词表、图参数和特征，不能仅靠屏蔽输入实现。

## 4. 前向模型

以下为固定总宽度的参考配置。取历史宽度 $d=32$、公共交互宽度 $r=8$、用户输出宽度 $d_u=16$、总宽度 $D=128$。上一版无用户模型的 Base 占 28 维；本版从该预算中划出 16 维给 user，因此历史 Base 为 12 维。单源与协同块保留相同宽度。

| 分块与固定拼接顺序 | 块数 | 每块宽度 | 合计 | 进入 SURD 辅助损失 |
|---|---:|---:|---:|---|
| 轨迹 Base | 1 | 12 | 12 | Base 的相对份额与冗余相关 |
| P、C、T、L | 4 | 8 | 32 | 4 个 U |
| PC、PT、PL、CT、CL、TL | 6 | 8 | 48 | 6 个二阶 S |
| PCT、PCL、PTL、CTL、PCTL | 5 | 4 | 20 | 5 个三/四阶 S |
| user | 1 | 16 | 16 | 单独参与推荐打分 |
| **合计** | **17** | | **128** | **仅前 16 个轨迹块进入先验份额归一化** |

### 4.1 历史来源编码与交互

对 $m\in\{P,C,T,L\}$，分别将 P/C 做 embedding，T/L 做 6→32、8→32 投影，加上同一事件位置的可学习位置编码，得到 $H_m^{(0)}:[B,N,32]$。每路独立使用两层因果 Transformer，4 个注意力头、每头 8 维、前馈层 32→128→32。四路共享有效事件位置，编码器参数各自学习。取最后一个有效位置的输出：

$$
H_m=\operatorname{Enc}_m(H_m^{(0)},M),\qquad
h_{i,m}=H_m[i,n_i-1,:]\in\mathbb R^{32},\qquad
v_{i,m}=\tanh(V_m h_{i,m}+c_m)\in\mathbb R^8 .
$$

令 $H_i^\ast=[h_{i,P};h_{i,C};h_{i,T};h_{i,L}]\in\mathbb R^{128}$。定义

$$
u_{i,0}=J_0H_i^\ast+c_0,\qquad
u_{i,A}=J_A\left(\bigodot_{m\in A}v_{i,m}\right)+c_A .
$$

$J_0$ 将 128 维映射至 12 维，$J_A$ 将 8 维映射至表中该块的宽度。单元素的乘积就是自身。例如 TL 先将时间与位置两个 8 维向量逐元素相乘，再作 8→8 的线性投影。对于每个轨迹块 $A$（包括 Base），采用有界标量门和单位方向：

$$
\gamma_{i,A}=2\sigma(g_A^\top u_{i,A}+d_A),\qquad
q_{i,A}=\gamma_{i,A}\,\operatorname{unit}(u_{i,A}),\qquad
\operatorname{unit}(v)=v/\max(\lVert v\rVert_2,\epsilon).
$$

门参数可初始化为零，初始强度为 1。每个来源块仅访问其声明的历史来源。两个来源各自汇总后做乘积，表达的是**两个历史摘要的交互**；若论文关注精确到同一次签到的时空对应，需要另做“逐位置乘积再池化”的模型对照。

### 4.2 两种用户编码器，共用一个融合接口

定义 $\operatorname{UserProvider}(u_i,\tau_i)=(e_i,m_i)$。其中 $\tau_i=\mathrm{as\_of}_i$，$e_i\in\mathbb R^{16}$，$m_i\in\{0,1\}$ 表示存在可用表示。两种 provider 输出形状均为 $[B,16]$ 和 $[B,1]$。

| 模式 | 如何得到 $e_i$ | 可学习参数与未知用户处理 |
|---|---|---|
| lookup | 以训练集用户索引查 $E_{\rm user}\in\mathbb R^{(U+1)\times16}$ | $E_{\rm user}$ 由推荐损失更新。保留索引 0，使用 padding_idx=0 和显式可用掩码；未知用户的 user 块为零 |
| gnn | 从合法外部图快照取 $g_{u_i}^{(s)}\in\mathbb R^{d_g}$，通过无偏置投影 $e_i=A_g g_{u_i}^{(s)}$，$A_g\in\mathbb R^{16\times d_g}$ | 第一版冻结导出的外部向量，只训练适配层。缺行、非法快照或零向量视作缺失。按原始用户键查表，一批查询无需逐 POI 执行 GNN |
| none（消融） | $e_i=0,m_i=0$ | 使用相同的 17 块模型；另与上一版 Base=28 的同宽无用户模型比较 |

**外部 GNN 导出契约。** 每个快照提供 vectors、raw_user_to_row、city、dim、snapshot_id、特征及边可见的截止边界、GNN 参数训练截止边界与版本。以 $[-\infty,t_s)$ 表示快照所使用的数据范围。选取数据边界及参数可用时间均不晚于 $\tau_i$ 的最近快照；图边、归一化统计、监督标签和预训练参数均须满足该协议。快照清单应存训练数据最大时间、模型拟合数据边界和推理可用时间，例如某快照使用 4 月 1 日之前的事件、4 月 2 日发布，则 4 月 1 日的样本仍不能使用它。沿时间导出多份快照时应用同一套已经可用的冻结 GNN 参数，保持嵌入坐标系一致。只有一张 train 末尾快照时，较早的训练样本不能直接回查它；可使用较早的固定快照供后续训练和评测，之前的样本令 $m_i=0$。训练集至少需要有一部分样本能读到合法向量，才能通过推荐损失训练适配层。外部图可来自历史 user–POI 访问图；推荐模型对图算法本身没有依赖。

下面是两种来源在同一接口内的具体查询逻辑。对一批图查询可先按 snapshot_id 分组，再批量取行。

~~~python
def user_provider(batch):
    if mode == "lookup":
        valid = batch.uid != 0
        return lookup_table(batch.uid), valid[:, None]              # [B,16], [B,1]
    if mode == "gnn":
        snap = store.latest_available(batch.city, batch.as_of)       # 已过滤参数和数据截止时间
        raw, valid = store.gather_or_zero(snap, batch.raw_user_key)  # [B,d_g], [B]
        valid = valid & (l2_norm(raw, dim=-1) > eps)
        embedding = graph_adapter(raw.detach())                     # 例如 [B,64] -> [B,16]
        return embedding, valid[:, None]
    return zeros(batch.size, 16), zeros(batch.size, 1)
~~~

**融入查询。** 以当前历史判断长期用户偏好在此时应有多强：

$$
\eta_i=2\sigma(a_h^\top H_i^\ast+a_e^\top e_i+d_u^{\rm gate}),\qquad
q_{i,\mathrm{user}}=m_i\,\eta_i\,\operatorname{unit}(e_i)\in\mathbb R^{16}.
$$

用户门初始可设为 1。即便两条轨迹有相同的 $P,C,T,L$，不同的 $e_i$ 仍可使下一站排名不同。同一个用户在两条不同前缀上的 $\eta_i$ 也可不同。用户向量直接进入最终 $q$，不改动四来源统计。外部图若含历史地点、类别等信息，它们属于 user 分支中的额外上下文；论文应将这部分的收益报告为用户分支贡献。

### 4.3 拼接、输出与贡献解释

$$
q_i=[q_{i,0};q_{i,P};q_{i,C};q_{i,T};q_{i,L};
             (q_{i,A})_{|A|\ge2};q_{i,\mathrm{user}}]\in\mathbb R^{128}.
$$

学习 $W\in\mathbb R^{V\times128}$、$b\in\mathbb R^V$。POI $y$ 的一行按相同顺序分块。历史 P 的输入 embedding 与分类矩阵分别学习。全库输出及单个地点的解释为

$$
Z=QW^\top+\mathbf1_B b^\top,\qquad
z_{iy}=b_y+\sum_{A\in\mathcal H} q_{i,A}^\top w_{y,A}
              +q_{i,\mathrm{user}}^\top w_{y,\mathrm{user}},
$$

其中 $\mathcal H$ 含 Base 和 15 种非空历史组合。$Q:[B,128]$，$Z:[B,V]$。在非零块上，轨迹贡献等于 $\gamma_{i,A}\lVert w_{y,A}\rVert_2\cos(u_{i,A},w_{y,A})$。因此块范数控制该地点对该来源的敏感程度，实际加分或减分由有符号内积给出。相同历史面对两个不同 POI 时，$q_{i,TL}$ 只算一次，分别匹配两行各自的 $w_{y,TL}$。user 块也有每个 POI 自己的匹配方向。仅对要解释的地点展开贡献即可。

**同轨迹、不同用户的数值例。** 假定历史块与偏置合计给剧场 83 打 1.10 分，给早餐店 27 打 1.25 分。为便于手算，用户块的后 14 维均为零。两家店的用户块前两维分别为 $(0.6,-0.1)$、$(0,0.5)$。取门强度为 1，以下结果可由内积直接复算，数值仅用于说明机制。

| 同一段历史的用户 | 用户查询块前两维 | 剧场 83 总分 | 早餐店 27 总分 | 排名第一 |
|---|---:|---:|---:|---|
| 用户 A | (1, 0) | 1.10 + 0.60 = 1.70 | 1.25 + 0 = 1.25 | 剧场 |
| 用户 B | (0, 1) | 1.10 − 0.10 = 1.00 | 1.25 + 0.50 = 1.75 | 早餐店 |
| 无可用用户表示 | (0, 0) | 1.10 | 1.25 | 早餐店 |

| 流程 | 输出批维度（示例 $B=64,N=50,V=50{,}000$） |
|---|---|
| 四个来源的事件 embedding → 编码输出 | 各 $[64,50,32]$ → 各 $[64,50,32]$ |
| 末步读出 → 共享低维投影 | 四个 $[64,32]$ → 四个 $[64,8]$ |
| 轨迹分块、门控、拼接 | 16 个块 → $[64,112]$ |
| lookup / 外部 GNN → 用户门 | $[64,16]$ 或 $[64,d_g]\to[64,16]$；用户门为 $[64,1]$ |
| 拼接 $q$ → 矩阵乘法 → Top-K | $[64,128]\to[64,50000]\to[64,K]$；50,000 为规模示例 |

## 5. 训练目标与梯度

**全库推荐损失。** 真实地点行号为 $y_i$。对原始 logits 做数值稳定的交叉熵：

$$
\mathcal L_{\rm rec}=\frac1B\sum_i
  \big[\operatorname{logsumexp}(Z_{i,:})-Z_{i,y_i}\big].
$$

**逐 POI 的先验监督。** 取本步先验已可用的样本目标去重形成集合 $J$。仅对 $y\in J$ 读取其 $W_y$。对前 16 个轨迹块求范数并归一化；user 块不进入分子或分母：

$$
\pi_{y,A}=
\frac{\lVert w_{y,A}\rVert_2+\epsilon}
     {\sum_{C\in\mathcal H}(\lVert w_{y,C}\rVert_2+\epsilon)},\quad
d_y^R=\operatorname{softmax}\!\left(D_R\operatorname{unit}(w_{y,0})+b_R\right),
\quad D_R\in\mathbb R^{11\times12}.
$$

完整的 26 维预测为 $\widehat r_y=[\pi_{y,\mathrm{singles}};\ \pi_{y,0}d_y^R;\ \pi_{y,\mathrm{multis}}]$。各段宽度为 4、11、11。$d_y^R$ 的 11 项和为 1，因此冗余预测之和等于 Base 份额，整行和为 1。Base 可以学习各类历史主效应，映射冗余总量到 Base 是软监督假设。模型中的块贡献以 logit 为单位，统计 SURD 以 bit 为单位。

$$
\mathcal L_{\rm prior}=
\begin{cases}
|J|^{-1}\sum_{y\in J}\omega_y\,D_{\rm KL}(\bar r_y\Vert\widehat r_y),
& |J|>0,\\
0,& |J|=0,
\end{cases}
\qquad
\mathcal L=\mathcal L_{\rm rec}+\lambda\mathcal L_{\rm prior}.
$$

无有效本地先验的行贡献计为零，KL 只在有效行上求值，教师分布的零坐标贡献为零。分母仍取整步 $J$ 的大小；这明确了当可靠行较少时损失的尺度。KL 可统一使用自然对数。取 batch 去重标签使实现无需另采样，但头部 POI 获得辅助监督的步数会更多。$J$ 不改变全库交叉熵分母。训练初始各 POI 块采用非零随机权重，块范数计算、归一化与 KL 使用 FP32。

| 梯度来源 | 更新范围 |
|---|---|
| 推荐损失 | 历史编码器、来源投影及门、用户门、Embedding 或 GNN 适配层、输出 $W,b$ |
| SURD 辅助损失 | $W[J]$ 的 16 个轨迹块及 $D_R,b_R$。用户块、用户编码器、轨迹查询和离线统计表均无此项直接梯度 |
| 推理 | 读取模型参数及合法用户表示。无需训练标签、SURD 表或冗余预测头 |

## 6. 伪代码

以下伪代码描述模块边界与形状。区间、行号均从零开始。所有模块参数在初始化时注册，训练迭代和 POI 循环中均不创建新层。

### 算法 1　准备数据与先验

~~~python
splits = load_city_tabular(dataset_id, revision)
vocab = fit_city_vocab(splits["train"])
examples = {}
for split, rows in splits.items():
    examples[split] = []
    for key, events in ordered_trails(rows):             # (uid, trail_id)，保留稳定事件索引
        positions = target_positions(events, split, eval_manifest)
        for j in positions:                              # j 是目标下标，j >= 1
            history = events[max(0, j - Nmax):j]
            target = events[j]
            if target.venue_id not in vocab.output_pois:
                count_oov_target(split, key, j)
                continue                                 # 闭集指标另报覆盖率
            examples[split].append(make_example(
                history=history, uid=key.uid, as_of=history[-1].time,
                y=vocab.output_id(target.venue_id), event_key=(key, j),
                target_time=target.time))                # target_time 仅用于审计和构造参考段

ref = distinct_target_events(examples["train"], target_time_before=t0)
quantizer = fit_four_source_quantizers(ref)
counts = count_joint(quantizer.encode(ref.histories), ref.labels)
prior = make_26d_prior_from_marginals(counts, vocab, cutoff=t0)
save_versioned(vocab, quantizer, prior, example_manifest(examples))
~~~

### 算法 2　在线查询与个性化全库打分

~~~python
def encode_query(batch):
    last = batch.valid.sum(dim=1) - 1
    h, v = {}, {}
    for source in ("P", "C", "T", "L"):
        x = token_layer[source](batch[source]) + position(batch.valid)
        states = encoder[source](x, causal=True, padding_mask=~batch.valid)
        h[source] = gather_position(states, last)       # [B,32]
        v[source] = tanh(to_interaction[source](h[source]))  # [B,8]

    history = cat([h[m] for m in SOURCES], dim=-1)      # [B,128]
    blocks = [gated_unit(base_projection(history), gate["base"])]  # [B,12]
    for A in SINGLETONS + MULTIS:                       # 15 个常量组合
        product = elementwise_product([v[m] for m in A])
        blocks.append(gated_unit(project[A](product), gate[A]))

    e, available = user_provider(batch)
    eta = 2 * sigmoid(user_gate(cat([history, e], dim=-1)))  # [B,1]
    q_user = available * eta * l2_normalize(e, dim=-1)  # [B,16]
    return cat(blocks + [q_user], dim=-1)               # [B,128]

def forward(batch):
    return linear(encode_query(batch), output_weight, output_bias)  # [B,V]

# gated_unit(x, g) = 2 * sigmoid(g(x)) * l2_normalize(x, dim=-1)
# user_provider.lookup returns (trainable_embedding(uid), known_user_mask)
# user_provider.gnn    = adapter(frozen_store.lookup_asof(raw_user_key, as_of))
# 两种 provider 均对缺失行返回零向量及 [B,1] 形状的 0/1 可用标记。
~~~

### 算法 3　训练、推理与单个 POI 的分数解释

~~~python
def training_step(batch):
    logits = model(batch.features)
    rec = cross_entropy(logits, batch.y)
    eligible = batch.as_of >= prior.cutoff
    J = unique(batch.y[eligible])
    aux = rec.new_zeros(())
    if len(J) > 0:
        good = prior.valid[J] & (prior.weight[J] > 0)
        rows = J[good]
        if len(rows) > 0:
            # 历史块覆盖输出列 [0,112)，user 的最后 16 列与此次正则无关
            parts = split(model.W[rows, :112].float(), HISTORY_WIDTHS, dim=-1)
            norms = stack([l2_norm(w, dim=-1) for w in parts], dim=-1) + eps
            pi = norms / norms.sum(dim=-1, keepdim=True)             # [M_good,16]
            dR = softmax(red_decoder(unit(parts[0])), dim=-1)       # [M_good,11]
            pred = cat([pi[:, 1:5], pi[:, :1] * dR, pi[:, 5:]], dim=-1)
            per_row = kl_target_to_prediction(prior.teacher[rows], pred)  # 沿 26 项求和
            aux = (prior.weight[rows] * per_row).sum() / len(J)
    return rec + lambda_surd * aux

def predict_topk(batch, k):
    q = model.encode_query(batch)
    # 对 W 的每个行块算 q @ W_block.T + b_block。
    # 保留每行历史最佳 k 个，与当前块合并；并列时优先较小的全库行号。
    scores, idx = exact_blockwise_topk(q, model.W, model.b, k)
    return vocab.decode_output(idx), scores

def explain_one(query, poi_index):
    qparts = split(query, ALL_WIDTHS, dim=-1)
    wparts = split(model.W[poi_index], ALL_WIDTHS, dim=-1)
    contributions = [dot(q, w) for q, w in zip(qparts, wparts)]
    return contributions, model.b[poi_index]
~~~

训练优先使用完整 $B\times V$ logits 和交叉熵。若显存成为瓶颈，推理可直接使用算法 3 的精确分块排序；训练中要保留精确归一化，则需支持分块反向或重算的交叉熵。若多个城市词表大到必须改用 batch 共享负例，那是近似训练配置，应单列实验，验证和测试仍以精确全库结果为准。

## 7. 建议的代码结构与运行顺序

以下是拟实现的 Python 包结构。表中的函数名构成编程接口，并不表示目前仓库已包含对应文件。

| 路径 | 主要类 / 函数 | 职责和持久化边界 |
|---|---|---|
| configs/city.yaml | dataset_id、revision、target_policy、user_mode、prior_cutoff、seed | 一份配置确定城市、样本协议、时间边界与模型维度 |
| src/data/massive_steps.py | load_city_tabular、fit_city_vocab、ordered_trails、target_positions | 加载官方 splits 或等价本地 Parquet；生成可复现的词表及目标清单 |
| src/data/features.py | make_example、collate_prefixes | 从同一历史窗口生成四路特征、掩码、用户键与标签 |
| src/data/surd.py | fit_four_source_quantizers、count_joint、make_26d_prior_from_marginals | 联合计数、边缘化、SURD、收缩、可靠性与版本校验 |
| src/model/blocks.py | BLOCK_ORDER、HISTORY_WIDTHS、ALL_WIDTHS、SourceEncoder、InteractionBlocks | 共享唯一的列顺序与切片定义，完成四路编码和 16 个轨迹块 |
| src/model/users.py | LookupUserProvider、SnapshotUserProvider、lookup_asof | 对两种表示提供相同接口，生成可用掩码，校验快照时间和用户映射 |
| src/model/recommender.py | encode_query、forward、explain_one | 生成 128 维查询，拥有 $W,b$ 和用户门，全库打分 |
| src/model/objectives.py | PriorDecoder、prior_loss、training_step | 处理 KL 方向、可靠性、16 个历史块归一化和无有效先验情况 |
| src/evaluate.py | exact_blockwise_topk、ranking_metrics、coverage_counts | 做全库排名、覆盖率和分组统计 |
| scripts/prepare.py、scripts/train.py、scripts/evaluate.py | 命令行入口 | 依次准备训练资源、选取验证最优 checkpoint、在固定清单上测试 |
| tests/test_contract.py | 数据窗口、时间边界、块切片、先验和分块排序断言 | 单批验收，防止数据泄漏、行号错配及实现与公式漂移 |

建议的配置起点如下。cutoff 由每城训练数据选择并固化；lambda 与收缩超参数按验证集或训练参考段选择。示例值用于工程起步。

~~~yaml
dataset_id: CRUISEResearchGroup/Massive-STEPS-Shanghai
dataset_config: tabular
train_targets: all_prefixes
eval_targets: last_only              # 对齐基线时切至 manifest
max_history: 50
encoder_dim: 32
encoder_layers: 2
attention_heads: 4
interaction_dim: 8
history_widths: [12, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4]
user_dim: 16
user_mode: lookup                    # lookup | gnn | none
output_dim: 128
lambda_surd: 0.1
batch_size: 64
~~~

**产物约定。** 每城导出 vocab、split/sample manifest、quantizer、surd_prior、可选 graph_snapshot_manifest 与 checkpoint。checkpoint 记录配置、随机种子、数据 revision、词表指纹、来源列语义、来源块切片、特征版本、用户 provider 与快照版本。重新载入时核对这些标识，避免维数相同但类别键、POI 行号或组合顺序发生变化。推荐训练按目标事件时间组织 batch。对于需要时间回放的统计，先查历史再更新；重复训练 epoch 时复位动态状态或读取预先在正确时间点固化的特征。

## 8. 复杂度、实验与验收

设轨迹编码与融合耗时为 $C_{\rm traj}$（含每条轨迹四路宽度 $d$ 的 Transformer，注意力部分与 $N^2$ 相关）。每批的在线前向为 $C_{\rm traj}+O(Bd_gd_u)+O(BVD)$，其中 GNN 适配项只在外部向量模式出现；按 ID 查表成本约为 $O(Bd_u)$。外部图的预训练和快照构建属离线成本，应单独报告。若按快照存储，每份图向量占用约 $O(U_s d_g)$。主输出矩阵始终有 $V(D+1)$ 个参数，user 切换不扩大其宽度。完整 logits 占 $O(BV)$ 空间，块长为 $C$ 的推理只需额外 $O(B(C+K))$ 的分数存储。无需构造任何形状为 $[B,V,N]$ 的候选历史注意力或 $[B,V,17]$ 的贡献张量。

**对照与指标。** 在相同城市、切分、目标清单、输出词表、宽度和训练预算下，比较原始无用户版（历史 Base=28）、同布局零用户版、lookup 版与 gnn 版。另比较 $\lambda=0$、真实逐 POI 先验、同频次组内置换先验；对照普通同宽输出头时保持相同的用户信息和历史编码器。报告全库 Recall@K、NDCG@K、MRR、闭集覆盖率、用户向量覆盖率，按头/尾 POI 与已知/未知用户分层。成本至少包括 samples/s、峰值显存、推理 p50/p95 与图准备时间。单真实目标下 Recall@K 是命中指示的均值，NDCG@K 为命中时 $1/\log_2(\mathrm{rank}+1)$ 的均值，全库 MRR 为 $1/\mathrm{rank}$ 的均值。

**数值与协议验收。**

1. 一条长度 4 的 trail 在 all-prefix 配置产生三个样本；其最后样本的输入恰为前三次签到。替换目标及更晚的时间、地点或类别，保持相同前缀和用户快照，预测 $q$ 不变。
2. $12+4\times8+6\times8+5\times4=112$，再加用户 16 维恰为 128。单地点的 17 项内积加偏置应在浮点容差内等于完整 logits。分块与整库 Top-K 使用相同的并列处理规则。
3. 缺失用户令 $q_{\rm user}=0$，历史块不变。只改变用户时，两个 logits 的差应等于用户块差值与对应 POI 用户权重的内积。在 GNN 模式对一个边界选择前、后两条样本，验证较早样本无法读取较晚快照。
4. 对相同的轨迹参数和先验改写 $W$ 的最后 16 列，$\mathcal L_{\rm prior}$ 不变。检查 $\widehat r$ 每行和为 1、11 个 R 之和等于 Base 份额、无有效行时辅助损失为零。
5. 将 eval_manifest 与基线按城市、轨迹、用户和目标事件逐项匹配，检查总样本、词表外目标、最终评估量可对账。训练资源和推理输入分别记录时间截止。

**现有证据的范围。** 前一版无用户头在合成 FP32 输入上的局部 CPU 测试中，$B=64,V=50{,}000,D=128$ 时，普通头与分块头从四路池化表示到 logits 的中位数分别为 12.93 和 13.55 ms，四分位区间分别为 9.12–17.42 和 9.23–19.05 ms。该测试未包含用户分支、Encoder、反向传播或数据读取。本版另用合成张量核对了三种用户模式、17 块贡献与矩阵乘法的一致性、精确分块 Top-K、未知用户回退，以及更改用户输出列不影响 26 维辅助分布。这些检查未训练完整模型，真实城市精度、GPU 吞吐和 GNN 收益仍待测量。

## 9. 可用于论文 Method 的英文表述

Given an observed check-in prefix and a user representation available at prediction time, we rank all venues in the city-specific training vocabulary. Four source-specific encoders summarize historical venues, categories, times, and locations. We construct a shared query from a trajectory summary, fifteen source-subset representations, and a user representation. Each venue has a learned output vector with matching blocks. Its logit is the sum of the blockwise inner products and a venue bias, allowing different venues to assign different strengths to the same historical evidence. The packed representation scores the entire vocabulary with one matrix multiplication. We obtain the user block either from a trainable embedding table or by projecting an external graph embedding available at the prediction cutoff. A history-dependent scalar gate controls its contribution. During training, a reliability-weighted auxiliary loss aligns the relative norms of the trajectory blocks with a venue-specific decomposition of the predictive information in the four historical sources. The user block participates in ranking and is excluded from this normalization. We optimize this objective jointly with full-vocabulary cross-entropy.

## 参考资料

- Wongso, Xue & Salim. *Massive-STEPS: Massive Semantic Trajectories for Understanding POI Check-ins — Dataset and Benchmarks*. [数据与基线](https://github.com/cruiseresearchgroup/Massive-STEPS)
- CRUISE Research Group. *Massive-STEPS Shanghai*, tabular 字段与 split 配置。[数据卡](https://huggingface.co/datasets/CRUISEResearchGroup/Massive-STEPS-Shanghai/blob/main/README.md)
- Martínez-Sánchez, Arranz & Lozano-Durán (2024). *Decomposing causality into its synergistic, unique, and redundant components*. Nature Communications 15, 9296. [DOI](https://doi.org/10.1038/s41467-024-53373-4)
