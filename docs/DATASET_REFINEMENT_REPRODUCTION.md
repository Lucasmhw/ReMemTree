# 第三阶段复现教程

完整设置在 [DATASET_REFINEMENT_PROTOCOL.md](DATASET_REFINEMENT_PROTOCOL.md)，推导与动机在 [REFERENCE_OBJECTIVE_RATIONALE.md](REFERENCE_OBJECTIVE_RATIONALE.md)。本轮有限候选在训练前固定；候选只用验证数据选择。此前六任务的测试结果已经用于研究判断，因此本轮是后续探索。

## 1. 准备三个互不覆盖的目录

本地实际目录分别为 ReMemTree（第一阶段）、ReMemTree-next（第二阶段）、ReMemTree-dataset（本阶段）。服务器分别在 /root/autodl-tmp/ 下。Git保留源码、配置与聚合报告；权重和原始运行档案需要从已提供的本地/服务器归档恢复，或者按前两阶段教程从头训练。

若从Git重新检出，第一阶段使用标签 phase1-2026-11-28，第二阶段使用 phase2-2026-11-29，本阶段使用 research/dataset-refinement。不要在正在使用的旧结果目录上覆盖新模型。第二阶段教程是 [REFINEMENT_REPRODUCTION.md](REFINEMENT_REPRODUCTION.md)，其源码需在第二阶段检出中执行，避免把第三阶段源码误称为原冻结实现。

在本阶段根目录安装README依赖。可以共享原始data/及third_party/；正式本轮均CPU、debug开启、线程1。现有venv如果editable指向原目录，明确设置：

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

PowerShell用 `$env:PYTHONPATH = Join-Path (Get-Location) 'src'`。缺少来源权重、数据或身份记录时停止，不根据文件名猜测替代来源。

## 2. 训练与验证选择，共36次

六个任务各自四个候选：原水平ridge/持久先验ridge，与MSE/固定混合损失的2×2。各任务继承来源配置与预算，旧五任务300步、ETTh2为1000步；不额外改学习率或窗口。

来源冻结模型的完整验证预测先提供两个固定归一化尺度。每个训练检查点最小化MSE相对比与MAE相对比中的较大者。四候选完成后，只接受验证两项都不劣于本轮候选0的方案；否则保留控制。选定后另外训练两个固定种子，共每任务六次训练、六任务36次。

Linux下：

```bash
for dataset in etth1 exchange_rate illness ecb_fx8 weather_clean etth2; do
  python scripts/run_dataset_refinement.py --phase2-results ../ReMemTree-next/results --datasets "$dataset" --output "results/dataset_refinement/$dataset" --stage train
done
```

PowerShell下：

```powershell
foreach ($dataset in @('etth1','exchange_rate','illness','ecb_fx8','weather_clean','etth2')) {
  python scripts/run_dataset_refinement.py --phase2-results ../ReMemTree-next/results --datasets $dataset --output "results/dataset_refinement/$dataset" --stage train
  if ($LASTEXITCODE -ne 0) { throw "Training failed: $dataset" }
}
```

运行前可把stage改为plan检查不可变设计；已完成后可用report只读核验并生成缺少的汇总。独立数据集可以并行训练；每个结果根只允许一个写入者。测试前必须等全部训练结束。

每个研究目录内保存来源哈希、完整normalizer验证预测及重载、四候选日志、候选Pareto表、选择记录、额外种子权重和checkpoint_registry。训练目录checkpoint.pt是选中步的权重，不等于最后一步；完整训练步数与所有验证点仍必须保留。

## 3. 冻结后统一评估，共54项

```bash
python scripts/run_dataset_evaluation.py --studies results/dataset_refinement --output results/dataset_evaluation --stage all
```

入口在任何测试前复核全部36次训练、六项验证选择、来源尺度与权重，冻结源码、数据和所有选中checkpoint。之后串行生成每数据三种子×三策略，共54项：full_retain、base、persistence_raw。主要预测模型固定full_retain，base用于识别参考预测的贡献，原值持久预测是一个固定规则。

完成标志是results/dataset_evaluation/dataset_evaluation_complete.json。每个测试必须通过真实数据标签、起点与目标时间、checkpoint身份及独立重载预测核验；没有原始标签、完整日志或重载证明的目录不能算已完成。可以将阶段拆为freeze/evaluate/report，但不能在源码或配置改变后悄悄复用旧冻结记录。

本轮没有用测试选择执行策略，也不再搜索控制器价格。在线反馈仍用原平方误差；混合损失只用于离线神经权重训练，避免改变原系统推导的假设。

## 4. 图、检查与保存

```bash
python scripts/plot_dataset_refinement.py --studies results/dataset_refinement --results results/dataset_evaluation --output figures/dataset_refinement
python -m pytest -q
python scripts/package_results.py --output /root/autodl-tmp/ReMemTree-dataset-artifacts.tar.gz
```

输出图目录必须新建或为空。四种图分别展示六任务验证Pareto选择、完整测试MSE/MAE、记忆修正相对参考预测的贡献、所有候选验证曲线；每种保存PNG/PDF和文件哈希。第一阶段50种图与第二阶段6种图仍在原归档，不因新增实验覆盖。

与旧基线比较时需要查看逐任务协议：旧五任务的基线来自第一阶段，窗口/裁剪/研发预算可能不同；ETTh2基线来自第二阶段。新的结果表必须说明这些差别，不能把追加自有模型研发当成等预算的排行榜成绩。任何小幅提升均按真实值报告，同时保留另一指标退步、种子波动及不利任务。

完整权重、日志、验证预测与测试预测保存在本地和服务器。跨机器核验使用显式路径前缀映射，保留原JSON路径与哈希；见 [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md)。不要通过重写原证据来适配新路径。

