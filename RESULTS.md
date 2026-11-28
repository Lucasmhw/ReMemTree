# 实验结果入口

正式实验仍在进行，尚未形成完整成绩表。不要把软件测试、20步设备速度探测或未完成训练当作模型预测成绩。

当前冻结的正式范围为五个真实数据集、四类应用领域；监督基线包括 DLinear、PatchTST、iTransformer、TSMixer、TimeMixer，另有固定两个输入协议的官方 Chronos-2 零样本比较。原始 ReMemTree、FullBasis、配对结构消融和执行策略对照分别保存。完整设置见 [README](README.md) 与 [实验方案](docs/EXPERIMENT_PLAN.md)。

最终主表由 `scripts/summarize_results.py --comparison-scope forecast_task` 在检查点、预测、标签、时间索引与重载核验通过后生成，保存至 `reports/RESULTS.md`。同检查点费用配对由 `scripts/compare_execution_costs.py` 单独生成，不能用不同裁剪目标的总费用直接排名。

原 GPU FullBasis 探索因严格调试下的同步开销而在正式测试前终止，旧记录留在 `results/full_basis`；正式配置是 `configs/full_basis_cpu_suite.yaml`，结果目录为 `results/full_basis_cpu`。此切换仅依据训练吞吐，不依据测试成绩。所有正式模型仍从头按固定候选完整训练。

完成后的本页将记录真实覆盖、结果及失败情形；当前没有 SOTA 或完整硬件费用优势结论。
