# 已完成运行结果（不代表整个预设套件已经完成）

展示排除：['weather']；共 38 个运行目录，其中 33 个 benchmark 仍完成审计。理由：User-requested -9999 missing-value correction; original Weather retained only as audit evidence, replaced by weather_clean in primary results.
这只是最终展示范围，未修改或删除原指标。完整排除源路径与哈希见 evidence_manifest.json。

本表自动读取真实运行产物。MSE/MAE 对训练集尺度标准化、但未裁剪的测试真值计算。
监督模型的 ± 是训练随机种子的样本标准差，不是时间点独立假设下的置信区间。监督模型按数据集分别训练；零样本模型不进行本任务训练。持久预测是固定规则，其 checkpoint 种子标签不构成固定规则的独立重新训练。
监督套件在验证集选择预声明候选，再按既定种子训练；具体选择尺度列在下面的协议表，不能把所有套件都说成有界 MSE 选模。零样本方法使用外部预训练权重，不进行本任务训练，其预训练预算和数据重叠风险另列。一次预测评分 t+D 的一个向量。训练步数与候选范围较小，不能据此宣称完整论文基线复现或 SOTA。
比较范围：`forecast_task`。同一任务已核验数据哈希、列顺序、划分边界、训练 mean/std、未裁剪标准化/原始真值及全部起点、目标索引和目标日期一致。
`forecast_task` 允许不同历史窗口、裁剪、结构基和外部预训练。这是同一预测任务的性能比较，不是隔离架构影响的因果实验；不得从此表声称输入信息或总训练预算相等。

| 数据集 | 提前量 D | 执行方式/模型 | 种子数 | MSE（均值±标准差） | MAE |
|---|---:|---|---:|---:|---:|
| ecb_fx8 | 4 | Chronos2ZS_matched32 | 1 | 0.50647 ± — | 0.31540 |
| ecb_fx8 | 4 | Chronos2ZS_native_raw512 | 1 | 0.01272 ± — | 0.07733 |
| ecb_fx8 | 4 | DLinear | 3 | 0.51246 ± 0.00781 | 0.31652 |
| ecb_fx8 | 4 | FullBasis/adaptive | 3 | 0.02709 ± 0.00015 | 0.11386 |
| ecb_fx8 | 4 | FullBasis/adaptive_tuned | 3 | 0.02709 ± 0.00015 | 0.11385 |
| ecb_fx8 | 4 | FullBasis/base | 3 | 0.02716 ± 0.00000 | 0.11376 |
| ecb_fx8 | 4 | FullBasis/full_retain | 3 | 0.02686 ± 0.00006 | 0.11312 |
| ecb_fx8 | 4 | FullBasis/persistence_raw | 3 | 0.01212 ± 0.00000 | 0.07533 |
| ecb_fx8 | 4 | FullBasis/uniform_16 | 3 | 0.02686 ± 0.00006 | 0.11312 |
| ecb_fx8 | 4 | FullBasis/uniform_4 | 3 | 0.02689 ± 0.00005 | 0.11314 |
| ecb_fx8 | 4 | PatchTST | 3 | 0.50489 ± 0.00091 | 0.31220 |
| ecb_fx8 | 4 | TSMixer | 3 | 0.51368 ± 0.05271 | 0.38521 |
| ecb_fx8 | 4 | TimeMixer | 3 | 0.50340 ± 0.00030 | 0.31180 |
| ecb_fx8 | 4 | adaptive | 3 | 0.68742 ± 0.30468 | 0.51011 |
| ecb_fx8 | 4 | adaptive_tuned | 3 | 0.68436 ± 0.32955 | 0.51759 |
| ecb_fx8 | 4 | base | 3 | 0.49564 ± 0.00000 | 0.31375 |
| ecb_fx8 | 4 | full_retain | 3 | 0.47067 ± 0.02777 | 0.34102 |
| ecb_fx8 | 4 | iTransformer | 3 | 0.50570 ± 0.00058 | 0.31319 |
| ecb_fx8 | 4 | persistence | 3 | 0.50370 ± 0.00000 | 0.31097 |
| ecb_fx8 | 4 | persistence_raw | 3 | 0.01212 ± 0.00000 | 0.07533 |
| ecb_fx8 | 4 | uniform_16 | 3 | 0.46526 ± 0.04015 | 0.33707 |
| ecb_fx8 | 4 | uniform_4 | 3 | 0.75048 ± 0.49182 | 0.61723 |
| etth1 | 1 | DLinear | 1 | 0.15960 ± — | 0.25549 |
| etth1 | 1 | adaptive | 1 | 0.54825 ± — | 0.53723 |
| etth1 | 1 | base | 1 | 0.15233 ± — | 0.24583 |
| etth1 | 1 | full_retain | 1 | 0.15928 ± — | 0.26100 |
| etth1 | 1 | persistence | 1 | 0.21588 ± — | 0.28593 |
| etth1 | 1 | persistence_raw | 1 | 0.21414 ± — | 0.28421 |
| etth1 | 1 | uniform_16 | 1 | 0.16051 ± — | 0.26354 |
| etth1 | 1 | uniform_4 | 1 | 0.58782 ± — | 0.66046 |
| etth1 | 4 | Chronos2ZS_matched32 | 1 | 0.37653 ± — | 0.38358 |
| etth1 | 4 | Chronos2ZS_native_raw512 | 1 | 0.23795 ± — | 0.29460 |
| etth1 | 4 | DLinear | 3 | 0.35274 ± 0.00211 | 0.39846 |
| etth1 | 4 | FullBasis/adaptive | 3 | 0.29878 ± 0.00036 | 0.36552 |
| etth1 | 4 | FullBasis/adaptive_tuned | 3 | 0.29877 ± 0.00035 | 0.36553 |
| etth1 | 4 | FullBasis/base | 3 | 0.29906 ± 0.00000 | 0.36591 |
| etth1 | 4 | FullBasis/full_retain | 3 | 0.29859 ± 0.00070 | 0.36538 |
| etth1 | 4 | FullBasis/persistence_raw | 3 | 1.05253 ± 0.00000 | 0.65954 |
| etth1 | 4 | FullBasis/uniform_16 | 3 | 0.29859 ± 0.00069 | 0.36538 |
| etth1 | 4 | FullBasis/uniform_4 | 3 | 0.29859 ± 0.00057 | 0.36535 |
| etth1 | 4 | PatchTST | 3 | 0.32498 ± 0.00026 | 0.37570 |
| etth1 | 4 | TSMixer | 3 | 0.34301 ± 0.00715 | 0.39714 |
| etth1 | 4 | TimeMixer | 3 | 0.33487 ± 0.00423 | 0.38487 |
| etth1 | 4 | adaptive | 3 | 1.03063 ± 0.71598 | 0.72300 |
| etth1 | 4 | adaptive_tuned | 3 | 1.02238 ± 0.71805 | 0.72266 |
| etth1 | 4 | base | 3 | 0.35268 ± 0.00000 | 0.40087 |
| etth1 | 4 | full_retain | 3 | 0.37236 ± 0.01542 | 0.42247 |
| etth1 | 4 | iTransformer | 3 | 0.32638 ± 0.00814 | 0.38173 |
| etth1 | 4 | persistence | 3 | 1.00396 ± 0.00000 | 0.64876 |
| etth1 | 4 | persistence_raw | 3 | 1.05253 ± 0.00000 | 0.65954 |
| etth1 | 4 | uniform_16 | 3 | 0.37537 ± 0.01760 | 0.42627 |
| etth1 | 4 | uniform_4 | 3 | 1.11047 ± 0.78128 | 0.84469 |
| etth1 | 12 | DLinear | 1 | 0.41105 ± — | 0.42595 |
| etth1 | 12 | adaptive | 1 | 0.86049 ± — | 0.69378 |
| etth1 | 12 | base | 1 | 0.43357 ± — | 0.45160 |
| etth1 | 12 | full_retain | 1 | 0.44339 ± — | 0.46151 |
| etth1 | 12 | persistence | 1 | 2.14112 ± — | 1.01718 |
| etth1 | 12 | persistence_raw | 1 | 2.24143 ± — | 1.02933 |
| etth1 | 12 | uniform_16 | 1 | 0.44510 ± — | 0.46299 |
| etth1 | 12 | uniform_4 | 1 | 0.91206 ± — | 0.80836 |
| exchange_rate | 4 | Chronos2ZS_matched32 | 1 | 0.02200 ± — | 0.08305 |
| exchange_rate | 4 | Chronos2ZS_native_raw512 | 1 | 0.00893 ± — | 0.06016 |
| exchange_rate | 4 | DLinear | 3 | 0.01986 ± 0.00128 | 0.08302 |
| exchange_rate | 4 | FullBasis/adaptive | 3 | 0.02707 ± 0.00016 | 0.10287 |
| exchange_rate | 4 | FullBasis/adaptive_tuned | 3 | 0.02708 ± 0.00016 | 0.10288 |
| exchange_rate | 4 | FullBasis/base | 3 | 0.02698 ± 0.00000 | 0.10278 |
| exchange_rate | 4 | FullBasis/full_retain | 3 | 0.02698 ± 0.00027 | 0.10257 |
| exchange_rate | 4 | FullBasis/persistence_raw | 3 | 0.00924 ± 0.00000 | 0.05880 |
| exchange_rate | 4 | FullBasis/uniform_16 | 3 | 0.02698 ± 0.00027 | 0.10257 |
| exchange_rate | 4 | FullBasis/uniform_4 | 3 | 0.02701 ± 0.00023 | 0.10267 |
| exchange_rate | 4 | PatchTST | 3 | 0.01817 ± 0.00011 | 0.07971 |
| exchange_rate | 4 | TSMixer | 3 | 0.06022 ± 0.01037 | 0.17309 |
| exchange_rate | 4 | TimeMixer | 3 | 0.01796 ± 0.00023 | 0.08033 |
| exchange_rate | 4 | adaptive | 3 | 0.38915 ± 0.31974 | 0.38616 |
| exchange_rate | 4 | adaptive_tuned | 3 | 0.35527 ± 0.26623 | 0.39087 |
| exchange_rate | 4 | base | 3 | 0.01973 ± 0.00000 | 0.08603 |
| exchange_rate | 4 | full_retain | 3 | 0.04327 ± 0.02056 | 0.14489 |
| exchange_rate | 4 | iTransformer | 3 | 0.01836 ± 0.00025 | 0.08088 |
| exchange_rate | 4 | persistence | 3 | 0.01748 ± 0.00000 | 0.07797 |
| exchange_rate | 4 | persistence_raw | 3 | 0.00924 ± 0.00000 | 0.05880 |
| exchange_rate | 4 | uniform_16 | 3 | 0.04541 ± 0.02311 | 0.14978 |
| exchange_rate | 4 | uniform_4 | 3 | 0.58701 ± 0.49513 | 0.57221 |
| illness | 4 | Chronos2ZS_matched32 | 1 | 1.52590 ± — | 0.70285 |
| illness | 4 | Chronos2ZS_native_raw512 | 1 | 1.05468 ± — | 0.55314 |
| illness | 4 | DLinear | 3 | 2.06433 ± 0.02546 | 0.86325 |
| illness | 4 | FullBasis/adaptive | 3 | 1.81322 ± 0.00300 | 0.82606 |
| illness | 4 | FullBasis/adaptive_tuned | 3 | 1.81322 ± 0.00300 | 0.82606 |
| illness | 4 | FullBasis/base | 3 | 1.81511 ± 0.00000 | 0.82696 |
| illness | 4 | FullBasis/full_retain | 3 | 1.81234 ± 0.00245 | 0.82520 |
| illness | 4 | FullBasis/persistence_raw | 3 | 1.55458 ± 0.00000 | 0.72849 |
| illness | 4 | FullBasis/uniform_16 | 3 | 1.81235 ± 0.00245 | 0.82522 |
| illness | 4 | FullBasis/uniform_4 | 3 | 1.81316 ± 0.00214 | 0.82609 |
| illness | 4 | PatchTST | 3 | 1.46113 ± 0.11818 | 0.69454 |
| illness | 4 | TSMixer | 3 | 2.51973 ± 0.08914 | 0.98619 |
| illness | 4 | TimeMixer | 3 | 1.33499 ± 0.04766 | 0.68183 |
| illness | 4 | adaptive | 3 | 2.22794 ± 0.29892 | 1.01284 |
| illness | 4 | adaptive_tuned | 3 | 2.37753 ± 0.67194 | 1.04317 |
| illness | 4 | base | 3 | 1.87415 ± 0.00000 | 0.83940 |
| illness | 4 | full_retain | 3 | 1.96654 ± 0.08355 | 0.89243 |
| illness | 4 | iTransformer | 3 | 1.52813 ± 0.15464 | 0.72561 |
| illness | 4 | persistence | 3 | 1.65296 ± 0.00000 | 0.77737 |
| illness | 4 | persistence_raw | 3 | 1.55458 ± 0.00000 | 0.72849 |
| illness | 4 | uniform_16 | 3 | 1.95921 ± 0.07646 | 0.88937 |
| illness | 4 | uniform_4 | 3 | 2.41316 ± 0.60081 | 1.10135 |
| weather_clean | 4 | Chronos2ZS_matched32 | 1 | 0.08994 ± — | 0.10049 |
| weather_clean | 4 | Chronos2ZS_native_raw512 | 1 | 0.08456 ± — | 0.08860 |
| weather_clean | 4 | DLinear | 3 | 0.08274 ± 0.00041 | 0.12438 |
| weather_clean | 4 | FullBasis/adaptive | 3 | 0.07702 ± 0.00002 | 0.12331 |
| weather_clean | 4 | FullBasis/adaptive_tuned | 3 | 0.07702 ± 0.00002 | 0.12331 |
| weather_clean | 4 | FullBasis/base | 3 | 0.07700 ± 0.00000 | 0.12313 |
| weather_clean | 4 | FullBasis/full_retain | 3 | 0.07694 ± 0.00004 | 0.12323 |
| weather_clean | 4 | FullBasis/persistence_raw | 3 | 0.09560 ± 0.00000 | 0.10153 |
| weather_clean | 4 | FullBasis/uniform_16 | 3 | 0.07694 ± 0.00004 | 0.12322 |
| weather_clean | 4 | FullBasis/uniform_4 | 3 | 0.07695 ± 0.00003 | 0.12313 |
| weather_clean | 4 | PatchTST | 3 | 0.07883 ± 0.00048 | 0.10125 |
| weather_clean | 4 | TSMixer | 3 | 0.08208 ± 0.00157 | 0.12706 |
| weather_clean | 4 | TimeMixer | 3 | 0.07900 ± 0.00058 | 0.10174 |
| weather_clean | 4 | adaptive | 3 | 0.32428 ± 0.11596 | 0.32867 |
| weather_clean | 4 | adaptive_tuned | 3 | 0.33096 ± 0.11533 | 0.33291 |
| weather_clean | 4 | base | 3 | 0.07821 ± 0.00000 | 0.11357 |
| weather_clean | 4 | full_retain | 3 | 0.10784 ± 0.02258 | 0.19218 |
| weather_clean | 4 | iTransformer | 3 | 0.07944 ± 0.00023 | 0.10190 |
| weather_clean | 4 | persistence | 3 | 0.08852 ± 0.00000 | 0.10224 |
| weather_clean | 4 | persistence_raw | 3 | 0.09560 ± 0.00000 | 0.10153 |
| weather_clean | 4 | uniform_16 | 3 | 0.11027 ± 0.02624 | 0.19378 |
| weather_clean | 4 | uniform_4 | 3 | 1.65133 ± 1.43838 | 0.98936 |

## 各运行的输入、结构与训练协议

`lookback`/`checkpoint_lookback` 是数据构造与来源 checkpoint 的窗口记录，实际上下文单独列出；例如 native_raw512 可与 lookback=32 并存。持久预测只读当前一个观测，实际上下文为 1，无历史补齐。clip 是有界审计标签的阈值；原单位持久预测的 input_clip 为无，不能把来源标签阈值误称为输入裁剪。
`persistence_raw` 与 `FullBasis/persistence_raw` 是同一个未裁剪最后值规则，两个标签仅保留不同来源 checkpoint 的归档身份，不是两个独立预测方法；basis 对固定规则不适用，来源基另列。none_fixed_rule 表示固定规则没有神经参数选模；来源 checkpoint 的选择尺度保留在逐运行 CSV 中，不能移植成该规则的训练过程。
同一行列出的种子共享所披露协议；原始逐运行记录全部保留在 run_metrics.csv。zero-shot=true 表示本任务无训练，不表示从未预训练或已排除数据污染。重复零样本种子不是独立重新训练。

| 数据集 / D | 模型 | 种子 | 来源 lookback | 实际上下文 | 审计标签 clip / 输入 clip | 输入尺度 / 补齐 | 实际 basis / 来源 basis | 固定规则 | zero-shot | 预测器选择尺度 |
|---|---|---|---:|---:|---|---|---|---|---|---|
| ecb_fx8 / 4 | Chronos2ZS_matched32 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| ecb_fx8 / 4 | Chronos2ZS_native_raw512 | 20261127 | 32 | 512 | 3 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| ecb_fx8 / 4 | DLinear | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | FullBasis/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | FullBasis/adaptive_tuned | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | FullBasis/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | FullBasis/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | FullBasis/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| ecb_fx8 / 4 | FullBasis/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | FullBasis/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| ecb_fx8 / 4 | PatchTST | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | TSMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | TimeMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | iTransformer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | persistence | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| ecb_fx8 / 4 | persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| ecb_fx8 / 4 | uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| ecb_fx8 / 4 | uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 1 | DLinear | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 1 | adaptive | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 1 | base | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 1 | full_retain | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 1 | persistence | 20261127 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| etth1 / 1 | persistence_raw | 20261127 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| etth1 / 1 | uniform_16 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 1 | uniform_4 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | Chronos2ZS_matched32 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| etth1 / 4 | Chronos2ZS_native_raw512 | 20261127 | 32 | 512 | 3 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| etth1 / 4 | DLinear | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 4 | FullBasis/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | FullBasis/adaptive_tuned | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | FullBasis/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | FullBasis/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | FullBasis/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| etth1 / 4 | FullBasis/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | FullBasis/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| etth1 / 4 | PatchTST | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 4 | TSMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 4 | TimeMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 4 | adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | iTransformer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 4 | persistence | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| etth1 / 4 | persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| etth1 / 4 | uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 4 | uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 12 | DLinear | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| etth1 / 12 | adaptive | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 12 | base | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 12 | full_retain | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 12 | persistence | 20261127 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| etth1 / 12 | persistence_raw | 20261127 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| etth1 / 12 | uniform_16 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| etth1 / 12 | uniform_4 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | Chronos2ZS_matched32 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| exchange_rate / 4 | Chronos2ZS_native_raw512 | 20261127 | 32 | 512 | 3 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| exchange_rate / 4 | DLinear | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | FullBasis/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | FullBasis/adaptive_tuned | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | FullBasis/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | FullBasis/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | FullBasis/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| exchange_rate / 4 | FullBasis/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | FullBasis/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| exchange_rate / 4 | PatchTST | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | TSMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | TimeMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | iTransformer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | persistence | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| exchange_rate / 4 | persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| exchange_rate / 4 | uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| exchange_rate / 4 | uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | Chronos2ZS_matched32 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| illness / 4 | Chronos2ZS_native_raw512 | 20261127 | 32 | 512 | 3 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| illness / 4 | DLinear | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| illness / 4 | FullBasis/adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | FullBasis/adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | FullBasis/base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | FullBasis/full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | FullBasis/persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| illness / 4 | FullBasis/uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | FullBasis/uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| illness / 4 | PatchTST | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| illness / 4 | TSMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| illness / 4 | TimeMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| illness / 4 | adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | iTransformer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| illness / 4 | persistence | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| illness / 4 | persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| illness / 4 | uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| illness / 4 | uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | Chronos2ZS_matched32 | 20261127 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| weather_clean / 4 | Chronos2ZS_native_raw512 | 20261127 | 32 | 512 | 3 / 无 | raw / observed_only_no_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | true | none_zero_shot |
| weather_clean / 4 | DLinear | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| weather_clean / 4 | FullBasis/adaptive | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | FullBasis/adaptive_tuned | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | FullBasis/base | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | FullBasis/full_retain | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | FullBasis/persistence_raw | 20261127, 20261128, 20261129 | 64 | 1 | 6 / 无 | raw / none_current_observation | not_applicable_fixed_rule / complete | last_raw_observation | false | none_fixed_rule |
| weather_clean / 4 | FullBasis/uniform_16 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | FullBasis/uniform_4 | 20261127, 20261128, 20261129 | 64 | 64 | 6 / 6 | bounded / left_zero_padding | complete / complete | not_fixed_rule | false | standardized_unclipped_mse |
| weather_clean / 4 | PatchTST | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| weather_clean / 4 | TSMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| weather_clean / 4 | TimeMixer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| weather_clean / 4 | adaptive | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | adaptive_tuned | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | base | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | full_retain | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | iTransformer | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | not_applicable_or_unrecorded / not_applicable_or_unrecorded | not_fixed_rule | false | model_scale |
| weather_clean / 4 | persistence | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 3 | bounded / none_current_observation | not_applicable_fixed_rule / contrast | last_bounded_observation | false | none_fixed_rule |
| weather_clean / 4 | persistence_raw | 20261127, 20261128, 20261129 | 32 | 1 | 3 / 无 | raw / none_current_observation | not_applicable_fixed_rule / contrast | last_raw_observation | false | none_fixed_rule |
| weather_clean / 4 | uniform_16 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |
| weather_clean / 4 | uniform_4 | 20261127, 20261128, 20261129 | 32 | 32 | 3 / 3 | bounded / left_zero_padding | contrast / contrast | not_fixed_rule | false | model_scale |

零样本预训练披露：
- Chronos2ZS_matched32：Unresolved for individual evaluation series; real-world Chronos and GiftEvalPretrain data plus synthetic data. Not certified contamination-free.；预训练预算不与监督训练步数相等。
- Chronos2ZS_native_raw512：Unresolved for individual evaluation series; real-world Chronos and GiftEvalPretrain data plus synthetic data. Not certified contamination-free.；预训练预算不与监督训练步数相等。

## 同一 checkpoint 的完整标量费用比较

下表总目标 = 有界模型尺度的累计平方误差 + 存储字时租金 + 声明的工作量代理费用；包含控制器及反馈档案。它不是美元、物理 RAM 或真实 FLOPs。
比值小于 1 才表示在当前明示价格下更低；参数/数据/种子严格配对。这里只比较原 adaptive 与其同 checkpoint 执行对照，不将 FullBasis 或不同裁剪标签的有界总目标与原模型混排。现代神经基线没有校准同一成本核，因此不填零费用。
单运行 CSV 保留 total_objective 供审计；它不是跨 clip 的可比指标。forecast_task 汇总 CSV 不输出 objective_mean。

| 数据集 | 自适应 / 全驻留总目标 | 自适应 / 统一4步回放总目标 | 自适应 / 统一16步回放总目标 |
|---|---:|---:|---:|
| ecb_fx8 (D=4) | 9.3778 | 0.6726 | 8.4499 |
| etth1 (D=1) | 3.5609 | 0.9340 | 3.4726 |
| etth1 (D=4) | 2.8269 | 0.9324 | 2.7777 |
| etth1 (D=12) | 1.9977 | 0.9433 | 1.9773 |
| exchange_rate (D=4) | 8.3864 | 0.6687 | 7.3980 |
| illness (D=4) | 1.4140 | 0.8075 | 1.4113 |
| weather_clean (D=4) | 2.9809 | 0.2755 | 2.7061 |

## 审计边界

- `run_metrics.csv` 保留每一项成绩和原始产物路径，`aggregate_metrics.csv` 保留汇总。
- `evidence_manifest.json` 保存指标文件哈希、重载核对和诊断结果。
- 公开卫生 ILI 不是患者级临床数据；不声称临床有效性。
- 系统理论依赖有界预测任务、冻结权重、外生观测、规范恢复协议及精确算术；当前 float64 数值检查不是形式化证明。
- 调试开启会影响实测速度；批处理基线吞吐不与逐起点在线延迟混为同一个指标。
