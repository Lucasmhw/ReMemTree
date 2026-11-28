# 已完成运行结果（不代表整个预设套件已经完成）

本表自动读取真实运行产物。MSE/MAE 对训练集尺度标准化、但未裁剪的测试真值计算。
监督模型的 ± 是训练随机种子的样本标准差，不是时间点独立假设下的置信区间。监督模型按数据集分别训练；零样本模型不进行本任务训练。持久预测是固定规则，其 checkpoint 种子标签不构成固定规则的独立重新训练。
监督套件在验证集选择预声明候选，再按既定种子训练；具体选择尺度列在下面的协议表，不能把所有套件都说成有界 MSE 选模。零样本方法使用外部预训练权重，不进行本任务训练，其预训练预算和数据重叠风险另列。一次预测评分 t+D 的一个向量。训练步数与候选范围较小，不能据此宣称完整论文基线复现或 SOTA。
比较范围：`forecast_task`。同一任务已核验数据哈希、列顺序、划分边界、训练 mean/std、未裁剪标准化/原始真值及全部起点、目标索引和目标日期一致。
`forecast_task` 允许不同历史窗口、裁剪、结构基和外部预训练。这是同一预测任务的性能比较，不是隔离架构影响的因果实验；不得从此表声称输入信息或总训练预算相等。

| 数据集 | 提前量 D | 执行方式/模型 | 种子数 | MSE（均值±标准差） | MAE |
|---|---:|---|---:|---:|---:|
| etth2 | 4 | Chronos2ZS_native_raw512 | 1 | 0.07365 ± — | 0.17467 |
| etth2 | 4 | Control/adaptive | 3 | 0.08437 ± 0.00045 | 0.20151 |
| etth2 | 4 | Control/base | 3 | 0.08381 ± 0.00000 | 0.20125 |
| etth2 | 4 | Control/full_retain | 3 | 0.08436 ± 0.00045 | 0.20148 |
| etth2 | 4 | Control/persistence_raw | 3 | 0.13882 ± 0.00000 | 0.25724 |
| etth2 | 4 | Control/uniform_16 | 3 | 0.08435 ± 0.00045 | 0.20148 |
| etth2 | 4 | Control/uniform_4 | 3 | 0.08428 ± 0.00037 | 0.20135 |
| etth2 | 4 | DLinear | 3 | 0.08983 ± 0.00032 | 0.20570 |
| etth2 | 4 | PatchTST | 3 | 0.08517 ± 0.00021 | 0.19785 |
| etth2 | 4 | Refined/adaptive | 3 | 0.08578 ± 0.00069 | 0.20376 |
| etth2 | 4 | Refined/base | 3 | 0.08381 ± 0.00000 | 0.20125 |
| etth2 | 4 | Refined/full_retain | 3 | 0.08547 ± 0.00053 | 0.20375 |
| etth2 | 4 | Refined/persistence_raw | 3 | 0.13882 ± 0.00000 | 0.25724 |
| etth2 | 4 | Refined/uniform_16 | 3 | 0.08547 ± 0.00054 | 0.20373 |
| etth2 | 4 | Refined/uniform_4 | 3 | 0.08578 ± 0.00073 | 0.20385 |
| etth2 | 4 | TSMixer | 3 | 0.08997 ± 0.00142 | 0.20655 |
| etth2 | 4 | TimeMixer | 3 | 0.08669 ± 0.00082 | 0.20028 |
| etth2 | 4 | iTransformer | 3 | 0.08791 ± 0.00155 | 0.20226 |

## 各运行的输入、结构与训练协议

`lookback`/`checkpoint_lookback` 是数据构造与来源 checkpoint 的窗口记录，实际上下文单独列出；例如 native_raw512 可与 lookback=32 并存。持久预测只读当前一个观测，实际上下文为 1，无历史补齐。clip 是有界审计标签的阈值；原单位持久预测的 input_clip 为无，不能把来源标签阈值误称为输入裁剪。
`persistence_raw` 与 `FullBasis/persistence_raw` 是同一个未裁剪最后值规则，两个标签仅保留不同来源 checkpoint 的归档身份，不是两个独立预测方法；basis 对固定规则不适用，来源基另列。none_fixed_rule 表示固定规则没有神经参数选模；来源 checkpoint 的选择尺度保留在逐运行 CSV 中，不能移植成该规则的训练过程。
同一行列出的种子共享所披露协议；原始逐运行记录全部保留在 run_metrics.csv。zero-shot=true 表示本任务无训练，不表示从未预训练或已排除数据污染。重复零样本种子不是独立重新训练。

| 数据集 / D | 模型 | 种子 | 来源 lookback | 实际上下文 | 审计标签 clip / 输入 clip | 输入尺度 / 补齐 | 实际 basis / 来源 basis | 固定规则 | zero-shot | 预测器选择尺度 |
|---|---|---|---:|---:|---|---|---|---|---|---|
| etth2 / 4 | Chronos2ZS_native_raw512 | 20261127 | 64 | 512 | 6 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| etth2 / 4 | Control/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Control/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Control/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Control/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| etth2 / 4 | Control/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Control/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | DLinear | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | PatchTST | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Refined/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Refined/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Refined/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Refined/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| etth2 / 4 | Refined/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | Refined/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | TSMixer | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | TimeMixer | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | standardized_unclipped_mse |
| etth2 / 4 | iTransformer | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | standardized_unclipped_mse |

零样本预训练披露：
- Chronos2ZS_native_raw512：Unresolved for individual evaluation series; real-world Chronos and GiftEvalPretrain data plus synthetic data. Not certified contamination-free.；预训练预算不与监督训练步数相等。

## 同一 checkpoint 的完整标量费用比较

下表总目标 = 有界模型尺度的累计平方误差 + 存储字时租金 + 声明的工作量代理费用；包含控制器及反馈档案。它不是美元、物理 RAM 或真实 FLOPs。
比值小于 1 才表示在当前明示价格下更低；参数/数据/种子严格配对。这里只比较原 adaptive 与其同 checkpoint 执行对照，不将 FullBasis 或不同裁剪标签的有界总目标与原模型混排。现代神经基线没有校准同一成本核，因此不填零费用。
单运行 CSV 保留 total_objective 供审计；它不是跨 clip 的可比指标。forecast_task 汇总 CSV 不输出 objective_mean。

| 数据集 | 自适应 / 全驻留总目标 | 自适应 / 统一4步回放总目标 | 自适应 / 统一16步回放总目标 |
|---|---:|---:|---:|
| etth2 (D=4) | — | — | — |

## 审计边界

- `run_metrics.csv` 保留每一项成绩和原始产物路径，`aggregate_metrics.csv` 保留汇总。
- `evidence_manifest.json` 保存指标文件哈希、重载核对和诊断结果。
- 公开卫生 ILI 不是患者级临床数据；不声称临床有效性。
- 系统理论依赖有界预测任务、冻结权重、外生观测、规范恢复协议及精确算术；当前 float64 数值检查不是形式化证明。
- 调试开启会影响实测速度；批处理基线吞吐不与逐起点在线延迟混为同一个指标。
