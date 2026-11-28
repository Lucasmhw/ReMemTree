# 比较方法、来源与复现状态的边界

核验日期：2026-11-28。以下链接用于说明方法来源与需要比较的问题。实际是否运行、哪个 commit、哪个适配器、采用哪些配置，只能由对应运行的来源记录和 `metrics.json` 证明。本文不把文献表当成绩表。

## 预测骨干：2020 至 2026 研究范围内的代表性方法

| 方法 | 出版/版本 | 所代表的比较问题 | 一手来源 |
|---|---|---|---|
| N-BEATS | ICLR 2020 | 全连接残差与基展开，不依赖注意力 | [作者论文](https://arxiv.org/abs/1905.10437)、[ServiceNow 实现](https://github.com/ServiceNow/N-BEATS) |
| Informer | AAAI 2021 | 长历史注意力与预测效率 | [作者论文](https://arxiv.org/abs/2012.07436)、[作者仓库](https://github.com/zhouhaoyi/Informer2020) |
| Autoformer | NeurIPS 2021 | 显式分解、自相关与时序结构 | [作者论文](https://arxiv.org/abs/2106.13008)、[作者仓库](https://github.com/thuml/Autoformer) |
| TFT | International Journal of Forecasting 2021；预印本 2019 | 已知未来协变量、选择和可解释门控；需清楚处理可用信息差异 | [作者论文](https://arxiv.org/abs/1912.09363) |
| N-HiTS | AAAI 2023；预印本 2022 | 分层插值与多采样速率 | [作者论文](https://arxiv.org/abs/2201.12886) |
| DLinear | AAAI 2023 | 简单分解线性预测是否已经足够 | [作者论文](https://arxiv.org/abs/2205.13504)、[作者实现](https://github.com/cure-lab/LTSF-Linear) |
| PatchTST | ICLR 2023 | 分段输入与通道独立 Transformer | [作者论文](https://arxiv.org/abs/2211.14730)、[作者实现](https://github.com/yuqinie98/PatchTST) |
| TimesNet | ICLR 2023 | 多周期二维时间变化建模 | [作者论文](https://arxiv.org/abs/2210.02186)、[TSLib 作者实现](https://github.com/thuml/Time-Series-Library) |
| TSMixer | TMLR 2023 | 时间与变量维度上的 MLP 混合 | [Google 原论文入口](https://research.google/pubs/tsmixer-an-all-mlp-architecture-for-time-series-forecasting/)、[原作者实现](https://github.com/google-research/google-research/tree/master/tsmixer)；本仓库使用 TSLib 版本，二者须区分 |
| iTransformer | ICLR 2024 | 把变量作为 token，学习跨变量关系 | [作者论文](https://arxiv.org/abs/2310.06625)、[作者实现](https://github.com/thuml/iTransformer) |
| TimeMixer | ICLR 2024 | 不同采样尺度上的分解与混合 | [作者论文](https://arxiv.org/abs/2405.14616)、[作者实现](https://github.com/kwuking/TimeMixer) |

这里使用作者代码的前提是保留其许可证、固定源码 commit，并记录具体改动。不能把“从 TSLib 导入某模型类”自动等同于复现原论文训练协议。直接预测未来第 D 时刻、输出 D 步后取末端、训练整段 D 步损失，是三种不同设定，应提前选择统一的一种，而不是各方法任选对自己最有利的一种。

当前 `baselines.py` 可执行入口为 DLinear、PatchTST、iTransformer、TSMixer、TimesNet、TimeMixer，固定 TSLib commit `4e938a1767106324dd753b2a44832bf870a0252e`，校验源文件集合与 SHA256。TSMixer 的 TSLib 实现不冒充 Google 原作者实现。N-HiTS、TFT 等仍属于计划比较，不能因为出现在此表就声称已运行。TimesNet 测试逐起点执行，避免其批内频率统计访问未来预测起点的输入窗口。

TimeMixer 是用户追加的正式适配入口，导入[固定 TSLib 的原始模型类](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/TimeMixer.py)，不改写上游源码；作者仓库明确记录了 [2024 年 3 月的 TSLib 集成](https://github.com/kwuking/TimeMixer)。`configs/timemixer_suite.yaml` 另存原五数据集、三种子、两学习率、300 步的追加实验设计。原 `weather` 仅保留历史档案；最终气象比较改用 `configs/weather_clean_baselines_suite.yaml` 中的独立 TimeMixer 训练，与其他四个监督基线采用相同清洗输入和有效标签规则，详见 [WEATHER_CLEAN_PROTOCOL.md](WEATHER_CLEAN_PROTOCOL.md)。默认移动平均分解、平均池化、三层下采样、窗口 2、通道独立和窗口内归一化；直接标签仍为 `y[t+D]`，输出长度为 1，不冒充原论文多步预测表格的完整复现。

这份固定源码的 DFT 分解使用跨批全局阈值，`conv` 下采样分支在前向中创建新卷积层。适配器因此拒绝这两个分支，而使用上游已有的移动平均与确定性池化配置；不是暗中修补源码再称为原版。`tests/test_timemixer.py` 检查真实模型前后向、训练后重载、批次重排、不同起点输入梯度隔离和未来输入扰动。软件测试通过不构成真实 benchmark 结果；实际完成情况必须看追加套件的 checkpoint、测试重载记录和结果报告。

基础对照不受年份限制：最后值持久预测、季节持久预测、训练段均值、岭回归。金融数据上强持久性可让这些对照非常有竞争力；不应因为它们不是最近论文而删掉。

## 官方预训练基础模型与输入协议

官方 Chronos-2 的资产与管线由 [FOUNDATION.md](FOUNDATION.md) 固定来源、权重版本和内容摘要；本地入口不重写其上游网络。两个固定名称 `Chronos2ZS_matched32` 与 `Chronos2ZS_native_raw512` 分别表示 32 步训练尺度/裁剪历史和最多 512 步原单位历史，均使用预先固定的中位数点预测，不根据测试 MSE 选择分位数。上下文、外部预训练预算与预处理不同，必须用共同未裁剪目标的 `forecast_task` 性能表披露，不能解释成同预算架构因果比较。预训练数据与测试序列的重叠尚未逐条排除。

当前编排为 `foundation_nonweather_suite.yaml` 四任务加 `weather_clean_foundation_suite.yaml` 单任务，每任务两个协议、一个推理种子，零次本任务训练；原 `foundation_suite.yaml` 含原 Weather 的设计仅作溯源。零样本重复推理不是额外训练种子，空资源账单不是零资源。真实完成状态由对应产物验收，不能从支持入口推断。

## 在线适配、记忆与最近邻

| 工作 | 应比较的机制 | 不能声称已经等价的地方 | 一手来源 |
|---|---|---|---|
| PADRE | 根据延迟漂移证据选择适配幅度 | 它的权重更新决策与本模型的驻留/回放决策不同；用 SGD 代替不是 PADRE 复现 | [IJCAI 2026 正式论文页](https://ijcai.org/proceedings/2026/503) |
| AURA | 离线学习适配表示，在线潜在 Bayesian 跟踪 | 原文报告无线接收与图像分类任务；迁移到本回归协议需要新增适配和验证 | [作者预印本](https://arxiv.org/abs/2609.31559) |
| Nested Learning | 不同目标与更新时钟的记忆层次 | 本实现不是 Hope 全架构，也没有部署时任意自修改权重 | [NeurIPS 2025 论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4309616aaed8e848009bc4a7ef73b493-Abstract-Conference.html) |
| PTW | 在不同时间分段之间进行加权 | 时间分段思想本身不是这里的首创 | [Veness 等，DCC 2013](https://arxiv.org/abs/1211.0587) |
| Online Dynamic Programming | 用动态规划聚合指数多个组合选择 | 树动态规划本身不是首创，应检验具体预算、模式和控制开销 | [NeurIPS 2017 论文](https://proceedings.neurips.cc/paper/2017/hash/7a6a74cbe87bc60030a4bd041dd47b78-Abstract.html) |
| 容量约束延迟在线学习 | 每块抽样代表时刻，压缩待反馈档案 | 单点审计已有先例；本系统需额外处理恢复和独立缓存比较 | [COLT 2025 论文](https://proceedings.mlr.press/v291/ryabchenko25a.html) |

2026 年更新很快。尚未核验代码许可证、下载可用性和训练协议的方法保留在实验计划中，不能用推测分数填结果。特别是 AURA 的作者接收状态、正式论文集状态、可运行源码状态需要分别记录。

## 结果身份字段

每个外部方法的运行记录应保存：

```json
{
  "model": "PatchTST_official_adapter",
  "upstream_repository": "https://github.com/yuqinie98/PatchTST",
  "upstream_commit": "<actual commit, not a moving branch>",
  "adapter_version": "<our commit>",
  "task": "direct_single_target",
  "horizon": 4,
  "training_protocol": "train-only normalization; validation selection",
  "status": "completed only after checkpoint reload and test finish"
}
```

`<...>` 表示文档格式示例，不能原样写进已完成结果。精简复现应命名 `*_compact_adapter` 并解释其层数、维数、正则化和输出头差异。报告保留所有已执行方法的档案与失败原因；最终主表按用户指定的清洗范围显式排除原 `weather`，并在 manifest 记录数量、路径与理由。原快照历史报告另存，这项数据版本替换不依据测试分数，也不能被误述成从未执行过原 Weather。

## 新颖性判断与实验结论

本模型的候选贡献是：固定可恢复预测记忆的真实删除、有限共同后缀恢复、结构与执行方式联合选择、延迟反馈档案及控制器费用的统一执行与比较。Haar 基、收缩递推、指数加权、PTW、动态规划、重要性加权和单点审计均有既有来源。

即使本实现通过全部一致性测试，也只能说明代码与指定模型相符；即使部分数据上指标更好，也不直接证明首创、完整理论、普遍泛化或发表等级。论文应把理论假设、实测收益区间、失败情形和复现实验分别陈述。
