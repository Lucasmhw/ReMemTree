# 第二阶段复现：表示改进与 ETTh2 确认

第二阶段使用独立分支 `research/validation-refinement`。本地目录是 `ReMemTree-next`，服务器目录是 `/root/autodl-tmp/ReMemTree-next`；第一阶段 `ReMemTree` 目录与结果不被覆盖。正式设置见已冻结的 [REFINEMENT_PROTOCOL.md](REFINEMENT_PROTOCOL.md)。本文是操作说明，不修改该协议。

## 1. 环境和输入

在本分支根目录安装 README 所述依赖、固定版本 Time-Series-Library 与 Chronos-2 资产。本轮自有模型使用 CPU，五个监督基线和 Chronos 使用 CUDA。debug 开启，线程为 1。现有虚拟环境若以 editable 方式指向第一阶段，务必显式设置本分支的 src：

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
```

PowerShell 对应导入设置为 `$env:PYTHONPATH = Join-Path (Get-Location) 'src'`。CPU 可复核模型逻辑及已训练权重；严格重复本轮正式确认设置需要 CUDA，不能改变设备后继续声称与原冻结配置一致。

实际两个仓库共享 data/ 和 third_party/ 目录，Linux 使用符号链接、Windows 使用目录连接。自行复现也可以分别下载；不要删除连接所指向的原始数据。下载遵循 src/rememtree/data.py 的固定来源。Weather 使用 weather_clean，保留原始 CSV 和来源摘要。确认任务使用 ETTh2 全部 7 个变量、70/10/20 时间划分、64 步历史、提前量 4，输出单个未来观测向量。

## 2. 表示研究与共同机制选择

第一阶段已归档时，可独立重跑只访问训练／验证段的诊断：

```bash
python scripts/probe_phase1_representations.py --phase1-root ../ReMemTree --output reports/phase1_representation_diagnosis.json
```

机制研究为五个任务各四项候选、每项 300 步、固定首种子；只读取第一阶段选模记录决定基准配置，从头训练，不使用第一阶段权重继续训练。以下 Bash 命令构造与正式归档相同的目录布局：

```bash
for dataset in etth1 exchange_rate illness ecb_fx8 weather_clean; do
  python scripts/run_representation_study.py --phase1-results ../ReMemTree/results --datasets "$dataset" --output "results/representation_study/$dataset" --stage all
done
python scripts/select_representation.py --studies results/representation_study
```

以上操作应在新结果目录执行；已封存的研究目录拒绝不同来源、配置或证据的覆盖。同分按预声明候选编号选择。全局标准是五个任务的验证 MSE 相对各自原机制的比值的等权平均；不是测试排名。

configs/confirmation_refined.yaml 是本次真实选择的已绑定配置。若完整从头重跑，由于路径、源码或训练平台不同，全局证据的 SHA256 可能不同。先在**新的复现检出目录**中将历史配置另存，保留原文件，再生成绑定自己证据的配置；不要修改原实验结果：

```bash
mv configs/confirmation_refined.yaml configs/confirmation_refined_historical.yaml
python scripts/materialize_confirmation_config.py --studies results/representation_study --output configs/confirmation_refined.yaml
```

生成工具严格核验全部 20 次训练和选择记录，已有不同配置时拒绝覆盖。若共同选择仍为原机制，则拒绝制造重复的 Refined 方法；这意味着实际复现未重现本轮机制选择，应该如实报告，而不是强行沿用有利结果。

## 3. 42 次监督训练

下面三个命令均只训练、做验证和验证重载，不执行测试。每个模型四个学习率候选（0.0001、0.0003、0.001、0.003），验证选择后再增加两个种子；共 7×6=42 次、每次完整 1000 步，最终 21 个选中检查点。

```bash
python scripts/run_suite.py --config configs/confirmation_control.yaml --output results/confirmation/control --stage train
python scripts/run_suite.py --config configs/confirmation_refined.yaml --output results/confirmation/refined --stage train
python scripts/run_suite.py --config configs/confirmation_baselines.yaml --output results/confirmation/baselines --stage train
```

可以并行训练互不覆盖的套件，但正式测试时须等待全部训练结束。保留命令标准输出及错误输出。本轮日志位于 logs/confirmation_control_training.log、logs/confirmation_refined_training.log、logs/confirmation_baselines_training.log；逐步监督与验证指标在每个训练目录的 train_log.csv。选择注册表为各套件的 checkpoint_registry.json。

两类模型每步均监督 256 个目标向量；这不等于参数量、上下文访问或计算量相等。各自训练损失按配置明确记录，共用未裁剪标准化验证 MSE 选择检查点。测试使用保存后的选中权重，并独立重载检查预测一致性。

## 4. 先冻结，再统一测试与核验

只在上面全部训练成功后运行：

```bash
python scripts/run_confirmation_evaluation.py --stage all --include-foundation --dependency-root third_party/foundation-deps-linux
```

也可以分开执行 --stage freeze、--stage evaluate、--stage report，三次保持相同 foundation 参数。第一次先生成 results/confirmation/pretest_freeze.json 和 pretest_source_snapshot.json，绑定源码、协议、42 次训练、验证选择、选中权重、ETTh2 CSV、官方基线源码及 Chronos 资产。未冻结就已有测试产物时拒绝追认。冻结后源码、配置或权重改变时拒绝继续；错误退出的工件保留供排查。

固定核验 51 条监督或固定规则评估，以及 1 条外部预训练 Chronos 原值 512 上下文补充，共 52 条。自有模型的主要精度比较固定为 full_retain，六种执行策略全部保留；不选择测试最好的策略冒充主模型。Chronos 的预训练及上下文预算不同，单独解释。

完成标志为 results/confirmation/confirmation_complete.json；它要求完整预测与标签身份核验，另有 18 个同检查点费用配对、6 个完整三种子组。主汇总在 reports/confirmation/，费用比较在 reports/confirmation_execution_costs/。固定持久预测没有独立重新训练，其来源种子不能当成随机重复。

## 5. 六种新增图、测试与归档

```bash
python scripts/plot_refinement.py --results results/confirmation --studies results/representation_study --output figures/refinement
python -m pytest -q
python scripts/package_results.py --output /root/autodl-tmp/ReMemTree-refinement-artifacts.tar.gz
```

作图输出必须是新的空目录，不覆盖已有图。R01/R02 展示全部五任务四机制的验证结果；R03 展示固定方法顺序的测试 MSE/MAE 与三种子标准差；R04 为同检查点执行策略的误差与完整费用；R05 展示七种监督方法全部学习率验证曲线；R06 展示全部七变量的测试 MAE。每种有 PNG/PDF，来源及图文件哈希记录在 manifest。三种子标准差不是时间独立置信区间，单种子 Chronos 和固定持久规则不画伪造的种子方差。

第一阶段已有 50 种真实数据图，保留在第一阶段目录；第二阶段 6 种是新增图，不用改绘旧图制造新结果。资源图使用已声明的数值载荷与运算代理，不冒称测得的硬件 FLOPs 或整机内存。

归档包含 results/、logs/、reports/、figures/ 及逐文件 SHA256；源码、原始数据和外部预训练资产有各自固定身份。完整模型权重与日志保留在本地和服务器，不提交进 Git。搬迁原工件时保留其 JSON 原始路径，用 [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md) 的前缀映射核验，不能通过改写证据文件来伪造原环境路径。

