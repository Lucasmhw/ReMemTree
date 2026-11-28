# 第二阶段结果：验证改进与 ETTh2 确认

本阶段已完成20次表示研究训练、42次确认训练、52项真实测试评估，保存并独立重载测试预测；全部180,960个测试预测向量通过原始数据、时间索引及重载核验。六种新增图（各PNG/PDF）全部生成并检查。完整结果及复核见 [独立结果解释](reports/CONFIRMATION_INTERPRETATION.md)、[自动主表](reports/confirmation/RESULTS.md)、[同检查点费用报告](reports/confirmation_execution_costs/EXECUTION_COSTS.md)。

**有局部基线优势，但新增表示机制没有通过独立确认。** 原机制 Control 的 ETTh2 MSE 比本轮最好的监督基线 PatchTST 低0.9552%；MAE却高1.8377%。Refined相对Control的MSE高1.3201%、MAE高1.1248%，三个种子两项均退步。不能把这轮结果写成“双指标全面改善”或“新机制得到支持”。

## 1. 固定任务的主要结果

ETTh2全部7变量，训练/验证/测试按70/10/20时间划分，每运行3480个测试起点。提前量D=4，只预测单个未来观测向量。监督方法共同窗口64、clip=6、训练统计标准化；评分对未裁剪真值。每方法4个学习率候选、1000步、验证选择后共3种子。主要自有模型固定full_retain，不以测试选择执行策略。

| 方法 | MSE均值 | MAE均值 |
|---|---:|---:|
| ReMemTree 原机制 Control/full_retain | 0.084355 | 0.201483 |
| ReMemTree 表示改进 Refined/full_retain | 0.085469 | 0.203749 |
| DLinear | 0.089833 | 0.205695 |
| PatchTST | 0.085169 | 0.197847 |
| iTransformer | 0.087909 | 0.202257 |
| TSMixer | 0.089972 | 0.206553 |
| TimeMixer | 0.086690 | 0.200275 |
| 自有固定ridge参考预测器 base | 0.083810 | 0.201250 |
| 原值持久预测 | 0.138819 | 0.257245 |
| Chronos-2 native raw512（补充） | 0.073649 | 0.174666 |

各随机种子、标准差及所有策略完整保留在 [逐运行CSV](reports/confirmation/run_metrics.csv) 与 [独立解释](reports/CONFIRMATION_INTERPRETATION.md)。监督方法三种子标准差不是时间序列置信区间；base与持久预测的来源种子不构成三个独立估计。Chronos只有一次固定零样本运行，使用外部预训练与最多512步原值上下文，其预算与监督模型不同，训练数据重叠风险未排除。

Control相对DLinear、iTransformer、TSMixer的平均MSE/MAE均更低；相对PatchTST、TimeMixer只在MSE更低。Refined相对DLinear、TSMixer两项更低，但不能超过最强监督对照PatchTST。这些是本仓库明确任务和训练预算下的结果，不等于各原论文完整训练配方或标准长轨迹排行榜SOTA。

## 2. 收益归属与成本

两个完整模型的三种子平均MSE/MAE均未超过自身base；本任务没有证明记忆修正带来预测收益。Refined三个种子均未超过base。这项消融与基线优势同时报告，不把线性参考的能力归功于记忆树。

18个同检查点费用配对、6个完整三种子组核验通过。adaptive相对full_retain，Control的资源代理费用高17.15%，Refined高16.77%；相对统一16步回放，两者资源约低8.99%和8.84%，标量总目标约低1.53%和1.22%。没有比全保留更省资源的结论。代理费用包含控制器、档案、初始化及收尾，但不是物理FLOPs、整机RAM或美元。

## 3. 验证研究、源码与复现

五个旧任务的预声明2×2验证研究选出unit_norm/directional，平均相对验证MSE低0.8127%，四个任务改善、ECB退步。这是单种子验证选择；ETTh2随后出现负的泛化结果，已完整保留。详见 [全局选择](reports/representation_global_selection.json) 和 [协议](docs/REFINEMENT_PROTOCOL.md)。

本阶段源代码冻结提交为372ecf0e4e882a2413b5758c2903a15dd23b91cd；pretest_source_snapshot绑定96个源码、配置与测试文件。之后的文档与报告更新不修改这些预测源码。本地回归386项通过、3项因环境跳过；服务器387项通过、2项因缺少历史本地smoke工件跳过；两侧各24个subtests通过。GitHub Actions对应代码检查通过。

逐步复现命令见 [REFINEMENT_REPRODUCTION.md](docs/REFINEMENT_REPRODUCTION.md)。训练权重、逐步日志、预测、原始标签与冻结证据位于本地及服务器对应的results/confirmation和results/representation_study，完整工件不随Git自动下载。第一阶段已完成的五数据集与50种图保留在原ReMemTree目录及Git标签 [phase1-2026-11-28](https://github.com/Lucasmhw/ReMemTree/tree/phase1-2026-11-28)，不被第二阶段覆盖。

## 4. 新增真实图

- [R01 全部20候选验证地图](figures/refinement/R01.pdf)
- [R02 各任务验证改善与退步](figures/refinement/R02.pdf)
- [R03 固定方法的测试MSE/MAE与三种子波动](figures/refinement/R03.pdf)
- [R04 同检查点误差与完整资源费用](figures/refinement/R04.pdf)
- [R05 七方法全部学习率验证曲线](figures/refinement/R05.pdf)
- [R06 全部七变量的MAE](figures/refinement/R06.pdf)

每张图对应同名PNG，来源和图文件SHA256记录在figures/refinement/manifest.json。图文件保留在本地与服务器的工件目录，Git默认不包含大图。图形核验记录见 [refinement_figure_qa.json](reports/refinement_figure_qa.json)。
