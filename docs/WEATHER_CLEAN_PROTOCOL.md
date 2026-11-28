# Weather 清洗扩展：独立数据版本、监督掩码与比较边界

本扩展由用户明确要求忽略 Weather 中 81 个精确的 `-9999` 值触发，依据的是只读数据质量审计，**不是依据预测测试成绩决定清洗或选模型**。原始 `weather` 数据、配置、checkpoint、日志和预测保留；新版本统一命名 `weather_clean`，不覆盖原文件，也不把旧成绩改名为清洗结果。

审计发现的 81 个数值全在训练段，验证段和测试段没有这些值；原快照还有训练段的重复时间戳与异常时间间隔。当前未取得足以证明这份镜像中 `-9999` 官方语义的一手说明。因此这里准确的说法是“按用户指定规则把这些值作为缺失观测处理”，不是宣称已证实它们全是气象站官方缺失码。原审计见 [data_quality_audit.json](../reports/data_quality_audit.json)。

## 1. 新旧版本的身份

| 项目 | 原快照 `weather` | 新派生版本 `weather_clean` |
|---|---|---|
| 数据文件 | `data/weather.csv`，原样保留 | `data/weather_clean.csv`，单独生成 |
| 精确数值 -9999 | 保留在原始数值记录中 | 作为缺失观测，不参与训练尺度或监督标签 |
| 时间行/变量顺序 | 原顺序 | 相同顺序，保留所有行、重复时间戳和时间间隔 |
| 标准化 | 原快照训练段的统计量 | 每变量仅用训练段实际有效观测重新计算 |
| 训练标签 | 原协议 | 使用原始观测可见性掩码 |
| 验证/测试原单位标签 | 原真值 | 与原快照保持一致；若发现缺失则拒绝当前评估协议 |
| 结果身份 | 原始快照结果，作为历史记录保留 | 独立清洗扩展，不复用旧训练权重或旧成绩 |

数值匹配是精确的 `value == -9999`，不是“所有负数”或事后选择的阈值。程序不删除包含该值的整行，否则会改变时间间隔、划分边界和预测标签。这个扩展也不修复重复时间戳、不插入缺失时刻、不重采样频率、不排序或去重；它只执行明确声明的缺失值规则。

`weather_clean.source.json` 记录原始 Weather 内容摘要、派生数据摘要和缺失统计。训练/评估的 `data_manifest.json` 另记录 `missing_label_policy=mask_original_missing`、分段缺失/有效坐标数及 `mask_sha256`。同一个文件名不足以证明版本相同，原始数据、派生数据、观测掩码和尺度都要核验。

当前已经生成的新快照保留全部 52,696 行；派生 SHA256 为 `76d3d74b2ab2c213681b078182d8699cb5cb0dc44ddf13760496dc86bc4f9731`，原数据 SHA256 为 `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`。81 个缺失坐标分布为 `wv` 1 个、`max. PAR` 30 个、`OT` 50 个，全部在训练段。划分边界仍为 `[0, 36887, 42156, 52696]`，每段右端不包含在该段内；这些是数据派生的检查结果，不是模型实验完成声明。

## 2. 输入填补与真实标签必须分开

“观测掩码”是一个布尔数组：`true` 表示该时间行、该变量确实有可监督的观测，`false` 表示该位置按规则视为缺失。代码中为 `Segment.label_mask`，形状是 `[时间行数, 变量数]`；`observed_mask` 是其别名。掩码在填补输入之前确定，填补后不能把 `false` 改回 `true`。

处理顺序如下：

1. 在原始行序上将精确的 `-9999` 置为缺失，建立观测掩码；时间行和列都保留。
2. 保持原有训练/验证/测试行边界。各变量的均值和标准差只用训练段掩码为真的数值估计；不将 -9999、前向填补值或验证/测试值混入统计量。
3. 为模型输入执行因果前向填补：缺失位置仅使用它之前最近一次有效观测；之前从未有有效观测时，使用固定的原单位 0。当前真实快照并没有这种起始缺失，固定 0 分支未实际触发。这里不使用后一个有效值，不做双向插值，不回填未来信息。
4. 使用第 2 步的训练尺度标准化输入，再执行所选模型协议中的 clip 和缩放。固定原单位 0 经过标准化后未必为 0，不应混淆“缺失初值”与“标准化窗口的左侧零填充”。
5. 模型依旧预测起点 `t` 之后第 `D` 行的标签，`D` 是提前量；训练监督必须读取 `label_mask[t+D]`，不能错误地用 `label_mask[t]`。模型的状态与窗口仍按原分段规则重置。

`Segment.raw` 和 `Segment.y` 为保持数值输入完整而含有填补后的载体值；**训练时一个数组位置有数值，不等于这个位置有真实标签**。掩码为假的载体值只能帮助构造因果输入，不能进入参考回归拟合或监督误差。

当前真实快照的验证/测试段没有缺失标签，所以评估仍针对完整多变量目标向量；loader 对 `weather_clean` 的验证或测试缺失明确报错。这里没有引入“任意缺失测试标签下重新定义主指标”的规则。

## 3. 三类训练计算怎样使用掩码

下面的公式仅描述训练，模型冻结后的完整目标评估口径保持原定义。所有符号先定义：

- `p` 是目标变量数。
- `S` 是当前批次中实际计损的“片段、时间位置”集合；预热时刻不属于这个集合。
- `s` 表示集合 `S` 中的一条目标向量，`j` 表示其中第 `j` 个变量。
- `m[s,j]` 为真实标签掩码，真实可见时为 1，缺失时为 0。
- `q[s]` 是这条目标向量中有效坐标数，即对全部 `j` 的 `m[s,j]` 求和。
- `y[s,j]` 是有效位置的训练尺度真实标签，`prediction[s,j]` 是同尺度预测；训练尺度沿用标准化、所选 clip 及除以 `sqrt(p)` 的约定。
- `A` 是所有满足 `q[s] > 0` 的计损向量集合，`|A|` 表示它的大小。
- `theta` 是自由网络参数，`lambda2` 是显式 L2 正则系数，`||theta||²` 是这些自由参数平方和。

### ReMemTree 与 FullBasis

每条有有效标签的向量先只累加可见坐标误差，再乘 `p/q[s]`，最后对有效向量平均：

```text
supervised_loss = sum over s in A [
    (p / q[s]) * sum over j with m[s,j]=1 [(prediction[s,j] - y[s,j])²]
] / max(1, |A|)

total_training_loss = supervised_loss + lambda2 * ||theta||²
```

`p/q[s]` 将各条向量的计损量缩放到原来“每向量所有变量平方误差和”的量级，避免仅因为一个向量的观测坐标少，它的权重就自动变小。全部坐标可见时 `q[s]=p`，公式退回原监督目标。它仍只使用可见坐标，**不意味着补出了真实标签，也不在缺失机制未知时保证无偏估计完整目标风险**。

全空向量不进入平均分母；若整批都没有有效标签，监督项为可微的 0，不重采样，也不跳过优化器步。此时 L2 正则若非零仍可作用，Adam 历史动量也可能导致参数变化。因此不能把这样的步骤描述为“使用了真实标签”或“参数一定不更新”。训练摘要显式记录这类向量和批次数。

### 上游监督基线

DLinear、PatchTST、iTransformer、TSMixer 和 TimeMixer 保持各自的网络结构，监督项改为有效坐标上的 MSE：

```text
baseline_supervised_loss = sum over s,j with m[s,j]=1 [
    (prediction[s,j] - y[s,j])²
] / max(1, sum over s,j [m[s,j]])
```

这里的分母是有效坐标总数，不是有效向量数；它与上面的向量平方误差目标单位不同，不能直接比较两类训练日志里的 loss 数值。只有每个坐标全部可见时，该监督项才严格退回原逐坐标 MSE。基线显式 `baseline_l2` 的处理保持原约定。

### 参考岭回归

第 `j` 个输出的岭回归只使用该输出真实标签可见的训练行；不因另一个输出缺失就丢掉这个输出的有效监督。缺失模式相同的输出可共享同一个 Gram 矩阵计算、用多个右端项求解；这只减少重复计算，不改变每个输出使用的有效行、目标或正则化定义。

checkpoint 和训练摘要的 `missing_label_training` 对象记录 `missing_target_coordinates`、`all_missing_target_vectors`、`loss_normalization`、`all_missing_batch` 与 `mask_alignment`；ReMemTree 另记录 `ridge_normalization`。训练摘要还记录实际采到的 `sampled_missing_target_coordinates`、`sampled_all_missing_target_vectors` 和 `sampled_all_missing_batches`，用于区分数据集缺失量与随机训练批次真正遇到的缺失量。`clipped_fraction_by_split` 只统计有效观测，`input_clipped_fraction_by_split` 另记填补后输入的裁剪比例。

## 4. 对理论结论的影响

部分坐标可见的训练误差，相当于在输出空间引入按观测位置变化的加权内积。它一般不会在原固定正交基上自动保持无交叉项；因此不把原完整向量损失的正交分解直接套到掩码训练公式。

当前在线控制与测试仍使用完整可见的目标，网络仍在部署前冻结。原执行层分析若仅依赖冻结模型的有界输出、收缩更新和完整目标平方误差，则应检查这些前提后继续使用相应结论；不能因为增加了训练掩码就宣布已经证明任意缺失反馈场景的新系统定理。`weather_clean` 的 loader 拒绝缺失验证/测试标签，正是把这项扩展限制在清楚的训练预处理范围内。

## 5. 独立复现命令

`weather_clean` 是 loader 的独立数据集名，自动选择上述观测掩码规则，不需要隐藏开关。先从固定原始数据派生新文件：

```bash
python -m rememtree.data --datasets weather_clean --root data
```

该入口复用/获取固定 `weather` 来源后创建新数据版本；原 `weather.csv` 不应改变。执行前后的原始 SHA256 都应一致。

四套配置保留原各方法的搜索设置与预算，使用独立清洗数据身份。原 ReMemTree 与神经基线拆成两个现有 runner 可直接运行的套件，以分别选择合适执行设备；不引入新的通用 model override 接口：

| 配置 | 方法与设备 | 预先固定的预算 |
|---|---|---|
| [weather_clean_suite.yaml](../configs/weather_clean_suite.yaml) | 原 ReMemTree；CPU | D=4，三个训练种子，首种子两个学习率，每次 300 步；保留原执行对照和三项独立敏感性设置 |
| [weather_clean_baselines_suite.yaml](../configs/weather_clean_baselines_suite.yaml) | DLinear、PatchTST、iTransformer、TSMixer、TimeMixer；GPU | D=4，三个训练种子，首种子两个学习率，每次 300 步；不追加资源敏感性运行 |
| [weather_clean_full_basis_suite.yaml](../configs/weather_clean_full_basis_suite.yaml) | FullBasis；CPU | 原四组搭配候选，D=4，三个训练种子，每次 300 步，未裁剪标准化验证 MSE 选模 |
| [weather_clean_foundation_suite.yaml](../configs/weather_clean_foundation_suite.yaml) | 官方 Chronos-2；GPU | D=4，一个推理种子，matched32/native_raw512 两个固定协议均保留，0 次任务训练 |

```bash
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

两个双学习率监督套件合计仍为 24 次训练：原 ReMemTree 4 次，五个基线各 4 次，共 20 次。每个方法先执行首种子两个候选，复用赢家，再训练另外两个种子；不是拆设备后增加搜索次数。FullBasis 四候选方案另需 6 次训练，Chronos 不进行任务训练。

清洗版原 ReMemTree 采用 CPU，而旧原快照原版采用 GPU；该变更依据此前 debug 吞吐观察，不使用测试误差。硬件、数值优化路径及实测时间也可能随之改变，所以旧新误差差异不能解释为孤立的清洗因果效应，墙钟时间更不能直接归因于算法加速。主要比较对象是清洗版内部同一明确数据任务上的全部方法。

以上是运行入口，不是已完成成绩。不要复用旧 Weather 的 checkpoint 充当新训练结果，因为训练统计量、监督有效位置和模型选择目标的数值均已变化。Chronos 外部权重仍固定，但匹配尺度协议也必须按新训练统计量重新评估；原始上下文协议不能靠复制旧目录冒充新版本的完整证据。

当全部指定任务确实完成后，清洗版内部的汇总与执行费用报告可分别运行：

```bash
python scripts/summarize_results.py --results results/weather_clean --output reports/weather_clean --comparison-scope forecast_task
python scripts/compare_execution_costs.py --results results/weather_clean --output reports/weather_clean/execution_costs
```

`forecast_task` 只允许这里不同模型的输入/clip 设置不同，仍要求同一个 `weather_clean` 任务的真实标签、日期、训练均值/标准差和数据身份匹配；不是允许混入旧 `weather`。

## 6. 新旧成绩应怎样解释

清洗后重新计算的均值/标准差不同，因此即使验证/测试原单位真值完全没有变化，新旧 **标准化 MSE** 的计量单位也已改变。不能用旧 Weather 的标准化 MSE 与 weather_clean 的标准化 MSE 直接求改善百分比，也不能把它们混成同一任务的种子、同一排名或两份独立领域证据。

旧新版本若要比较，只另做**相同日期、相同目标索引、相同变量原单位真值上的 `raw_mse` 配对表**，并先逐元素核对原单位目标一致。跨变量 raw MSE 还受不同物理单位影响，宜同时按变量显示。这种差异是“采用指定清洗、重新拟合尺度、重训和重新验证选模后的流程变化”，不是一个孤立去异常参数的因果效应。

清洗版性能主表只比较在清洗版协议上完整训练/评估的方法。原 Weather 成绩单独标为原始快照历史记录，保留所有失败与结果；不按哪一版更好选择性展示，不把旧数据删除以隐藏差异。训练段重复时间戳和间隔异常仍然存在，所以也不能将本版本称为已彻底修复所有气象数据质量问题。

若汇总根目录包含所有原、新任务，三个展示入口 `summarize_results.py`、`compare_execution_costs.py` 和 `rememtree.plots` 都通过显式 `--exclude-datasets weather` 将原快照移出最终主表/主图，而保留 `weather_clean`。排除数据集名、运行数量、源指标路径、哈希与理由写入各自 manifest；可用 `--exclusion-reason` 指明本轮用户指定清洗协议。缺省不排除任何数据，未知排除名会失败；过滤不是改写 `suite_role` 或删除档案。两个表格报告仍逐文件核验被排除的 benchmark，`verify_artifacts.py` 对完整归档继续全量检查，绘图本身不替代该核验。上面第 5 节以仅包含清洗版的 `results/weather_clean` 为根，因此那些命令不需要此排除选项。

## 7. 完成判据

- 原数据内容摘要保持不变，新数据与掩码有独立来源记录；行数、时间戳顺序、列顺序和分段边界保持一致。
- 在当前快照上，81 个指定值只在训练段被排除，验证/测试没有新增缺失；训练尺度只由有效观测决定。
- 因果填补不会改变历史缺失掩码；训练目标和掩码均对齐 `t+D`，参考回归不拟合填补伪标签。
- 训练、验证选择、checkpoint 保存、全测试预测、独立重载检查和日志归档全部完成后才进入结果表。
- 旧新结果分别展示，标准化尺度不混用；任何 raw MSE 对照另做原单位目标与时间配对检查。

这些条件用于验证协议实现。它们本身不预告清洗后预测误差一定变好，也不提供临床、金融收益或会议发表等级的保证。


## 7. 独立清洗前后报告：只比较逐变量原单位误差

全部评估完成后，可以对保留旧档案的完整结果根目录运行：

```bash
python scripts/compare_weather_cleaning.py --results results --output reports/weather_cleaning
```

该入口只读已保存的 `weather` 与 `weather_clean` benchmark，不训练、不预测、不改变现有产物，也**不排除旧 Weather**，因为旧档案正是这份单独对照的必要来源。每条记录先经过 `verify_evaluation`，然后使用同一 loader 和已验证的源 CSV 重建预测起点日期；严格逐元素匹配全部起点/目标索引、两类日期、列序和未裁剪原单位真值。现有 NPZ 只有目标日期时，不凭目标日期猜起点日期。源数据必须可用；迁移路径继续继承 `REMEMTREE_ARTIFACT_PATH_MAP`。

默认预期种子为 `20261127 20261128 20261129`。每个方法保留全部共同种子的逐变量 MSE、MAE 和“新减旧”差值，不按误差好坏删种子。**方法级均值仅在两侧都恰好具有完整预期种子集合时给出**；缺少或多出种子时只保留逐种子记录，列明缺失/额外种子，不做部分种子平均。只有另行预声明不同集合时才使用 `--expected-seeds`，不能为了完成均值而事后挑有利种子；零样本方法若另做单种子报告，应明确只有固定权重推理，没有新增训练重复。

输出包括：

- `weather_cleaning_per_variable.csv`：每方法、种子、变量的原/新 MSE 与 MAE，以及各自差值。
- `weather_cleaning_aggregate.csv`：仅完整预期种子组的逐变量均值和成对差值标准差；标准差不是置信区间。
- `weather_cleaning_pairs.csv`：所有配对与未配对项，原/新 checkpoint、协议差异，以及仅供审计的整体 `raw_mse/raw_mae`。
- `weather_cleaning_report.json` 与 `WEATHER_CLEANING.md`：完整来源和哈希、全部方法缺失情况、训练设备/窗口/clip/选择指标差异、原/新训练尺度及解释限制。

MSE 的单位是该变量原单位的平方，MAE 是原单位。不同变量可能使用不同物理单位，所以整体 `raw_mse/raw_mae` 只作为混合单位审计值保存；不计算通用整体改善百分比，不跨变量汇总成物理意义统一的收益。新旧标准化 MSE 和有界总目标不用于本报告的变化比较。原 TimeMixer、FullBasis 等方法若没有原 Weather 的已完成评估，报告明确记为无法配对，不能复制或推测旧成绩。

这份报告描述的是缺失处理、重新拟合训练尺度、重训、验证集重选和可能不同设备/配置共同形成的端到端流程变化。即使某个变量误差降低，也不证明清洗这一个因素的孤立因果效应，更不证明普遍泛化。新脚本的合成夹具测试只验证核验和统计逻辑，不是实际 Weather 结果。
