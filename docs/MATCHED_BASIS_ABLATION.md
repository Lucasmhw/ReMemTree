# FullBasis 的配对结构消融

`scripts/run_matched_basis.py` 用于回答：在沿用 FullBasis 验证集选中的训练设置时，将输出基改回原 contrast 定义，结果会怎样。它是独立训练模型之间的结构消融，不是同一 checkpoint 的执行策略消融。

## 固定与改变的内容

每个数据集、每个预测跨度，只取来源 suite 的第一个预声明随机种子。脚本读取已经完成且通过严格验收的 FullBasis registry 与 selection，从该任务的获胜 checkpoint 复制全部 `training_config`。

训练语义中只改 `basis: complete` 为 `basis: contrast`；另外把行政标签 `suite_role` 改为 `ablation`。随机种子、训练步数、采样片段、零读出初始化、clip、参考半径、修正半径、ridge、学习率、窗口长度、特征维数、状态维数、正则项、验证频率与验证选择指标均保留。重新从头训练，不加载来源 FullBasis 的学习权重。仍按同一个未裁剪标准化验证 MSE 选择 checkpoint。

必须承认基定义自带的变化：节点数 N 从 p 变为 p−1；每节点幅度 `B=R_c/√N` 改变；均值根消失；深度、归一化位置编码及同预算下的有效容量改变。共享参数中的深度系数数量随树变化。相同 seed 也不表示两个不同计算图的梯度或最终权重相同。

这组设置由 FullBasis 选择，没有为 contrast 重新搜索超参数，所以结果不能被解释为“最优 FullBasis 胜过最优 contrast”，也不能把差异完全归因于一个孤立的均值读出参数。它提供的是**在被选设置下，完整基定义与对比基定义的配对实验**。

## 运行命令

从仓库根目录运行：

```powershell
python scripts/run_matched_basis.py --suite results/full_basis_cpu --output results/matched_basis
```

原五任务的正式来源是 `results/full_basis_cpu`；旧 GPU `results/full_basis` 已由 `suite_superseded.json` 标为被替代的执行试验，不可混入或充当正式来源。请显式给出 `--suite`，不要依赖旧默认值。

清洗气象必须采用独立训练/选模来源：

```powershell
python scripts/run_matched_basis.py --suite results/weather_clean/full_basis --output results/weather_clean/matched_basis
```

原 CPU 五任务来源若产生原 `weather` 消融，它也只属于历史档案，不进入最终清洗任务主报告；不能把它改名为 `weather_clean`。该脚本当前按来源注册表处理所有任务，不提供按数据集过滤参数。

来源必须有完整的 `training_complete.json`、registry、全部候选训练证据及选择记录。无需来源已经产生测试分数；脚本不读取来源测试指标，也不据此决定训练或评估配置。输出目录必须与来源分离，不能嵌套在来源目录中，也不能包含来源目录。

每个任务只训练一次 contrast 模型，并评估两个固定执行方式：`full_retain` 和 `adaptive`。显示名称分别为 `ContrastMatched/full_retain` 和 `ContrastMatched/adaptive`，所有训练与评估角色为 `ablation`。来源 suite 的显式 controller overrides 同样复制，避免无意改变资源控制设置。原始 FullBasis 目录保持不变。

## 产物和验收

- `matched_basis_design.json`：在训练前冻结来源配置、registry/selection/checkpoint 哈希、全部配对设置、结构变化说明及相关实现文件哈希。
- `<dataset>_D<horizon>_s<seed>/source_pair.json`：该任务的来源 checkpoint、selection 与设计哈希。
- `.../training/`：新 checkpoint、完整训练日志、验证记录、独立载入验证、训练摘要与运行状态。
- `.../evaluations/full_retain/`、`.../evaluations/adaptive/`：真实测试预测、成本与状态日志、独立重新载入后的逐预测核验、指标与 provenance。
- `matched_basis_summary.csv`：两个执行方案的真实指标、选择值、匹配超参数、N/B、来源哈希与产物路径。此表只列新 contrast 结果，不悄悄读取或筛选来源的测试成绩。
- `matched_basis_complete.json`：所有训练/评估验收记录、逐预测核验数量以及 CSV 哈希。

脚本复用 `run_suite.validate_registry`、`validate_training`、`completed_job` 和 `verify_evaluation`。完成标记本身不足以证明完成，重跑会重新核验实际文件和预测。源数据变化、来源选择哈希变化、残缺训练日志、错误角色、未覆盖整个测试段的重载证据或已完成产物丢失都会报错。失败/部分输出保留，不能静默重训覆盖；需要检查并使用新的输出目录。

## 结果应怎样配对

将此 CSV 与对应 FullBasis 首种子的同数据集、同跨度、同 clip/标准化、同预测起点与同执行方式结果配对。原始来源 checkpoint 哈希和 selection 哈希已保留，两个模型自身的 checkpoint 哈希必然不同。若来源评估尚未完成，应等待完整证据，不能只选取已经看到的有利任务。

不要将这些记录塞进 F43 的“同一 checkpoint 执行消融”：这里重新学习了参数、改变了基。可以独立展示配对结构误差差值、参数/节点数和声明资源成本；需要更多种子时应另行预声明扩展，不要把当前单个匹配种子当成可靠置信区间。

由于每对模型使用同一个 clip 和同一预处理，模型尺度误差与原 total_objective 在对内具有相同目标语义。不同数据集或不同配对设置的成本仍需按声明价格和实现范围解释；该结果不能证明完整硬件成本优势或方法达到 SOTA。

`tests/test_matched_basis.py` 的微型 CPU 合成夹具测试用于软件验证，不是正式真实数据成绩。实际服务器执行与完成状态以独立产物和最终报告为准；本文不预报完成或结果方向。测试覆盖真实小规模从头训练、首 seed 限制、配置匹配、来源保持不变、完整重载验收、完成作业复用和哈希/缺失证据拒绝。
