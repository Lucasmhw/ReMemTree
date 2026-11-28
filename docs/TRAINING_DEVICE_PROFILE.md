# 一个固定配置的 CPU／CUDA 与 debug 开关计时

本工具回答：**当前实现中，固定 ETTh1 FullBasis candidate0 的完整短训练工作流，在这台机器上使用 CPU 或 CUDA、开启或关闭 debug，分别耗时多少。**它不回答所有模型规模、所有数据集、线上预测或论文整体资源效率的问题，也不把 TimeMixer 的不同实验耗时作为比较基准。

必须等正式实验流水线结束后运行。脚本按顺序启动子进程，绝不并发安排这些计时任务；每次训练前后检查已知本仓库实验入口进程和 NVIDIA compute 进程，发现其他作业即失败。检查覆盖范围写入报告；系统服务、磁盘缓存、温度、CPU 调度及两次检查之间的活动仍可能影响时间，因此结果不能称为完全隔离的整机性能测量。

```bash
python scripts/profile_training_device.py --data-root data --output results/device_profile --steps 20 --repeats 3
```

也允许预先选择 `--steps 30`，所有条件采用同一个步数。不能根据结果选择20或30中有利的一组。已有非空输出目录一律拒绝覆盖；失败后保留所有日志与部分工件，调查后用新的输出目录重做完整比较。

## 固定内容与实际比较的内容

- 数据：固定官方 ETTh1 CSV，SHA256 为 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`，按原 ratio 划分，预测距离 D=4。
- 模型：FullBasis，L=32、特征维数8、状态维数32、clip=3、Rb=3、Rc=1、ridge=0.1、学习率0.001、初始readout为0。
- 训练：burn-in=32、score_length=16、batch_size=16、L2=0.00001、验证间隔25；保持原训练函数第1步、每25步和最后一步验证的规则。以训练标准化但未截断的验证MSE选checkpoint。
- 四个条件：CPU/debug开、CUDA/debug开、CPU/debug关、CUDA/debug关。每个条件默认重复3次，所有重复使用同一个种子20261127，完整重置模型和优化器；这不是三个独立统计种子。
- Python/PyTorch/BLAS线程固定1，PyTorch inter-op线程也固定1；环境变量在新子进程导入PyTorch前设置。
- `debug=True` 对应异常梯度检测与 `CUDA_LAUNCH_BLOCKING=1`；`debug=False` 对应关闭异常梯度检测、显式设置 `CUDA_LAUNCH_BLOCKING=0`，避免继承终端旧值。两者都继续使用确定性算法、cuDNN确定性及同一CUBLAS工作空间配置。因此“debug关”不等于解除全部确定性约束。
- 第 r 次重复将四条件列表轮转 r−1 位，形成预先固定的顺序以分散部分次序效应；默认3次并不是完全平衡的硬件实验设计。

现有数据加载器会读取完整CSV、构造三个划分并检查掩码。因此不能声称没有读取测试文件中的字节。工具只调用原 `train()`：不进行测试预测，不计算测试损失，不使用测试表现选参数或checkpoint。

## 时间的含义

主指标是 **`process_wall_seconds`**：从启动一个全新Python子进程到其退出的总墙钟时间。包括导入依赖、读取和缩放数据、Ridge拟合、初始化、优化步骤、验证、保存checkpoint、加载两个新的模型并验证验证集预测一致。它不是纯GPU内核时间，也不是稳态吞吐量。

`train_call_wall_seconds` 是调用现有训练函数及最后设备同步的时间，排除子进程导入开销，但仍包含Ridge、验证、保存和重新加载。现有验证/重载预测走NumPy CPU实现，即使训练神经网络位于CUDA，该完整工作流也包含CPU阶段。

另附 `step_interval_estimate`，仅作辅助：训练日志的累计秒数在当前步验证之前取值，因此相邻差值可能包含**上一**步验证。脚本检查字段、连续步数和时间单调性，排除前3个训练步以及任一端带验证记录的区间，再报告剩余差值及中位数。这些区间仍含Python、优化器、传输与日志开销，绝不能称为GPU内核吞吐或线上延迟。

## 保存和读取结果

`profile_manifest.json` 保存固定配置、源码哈希、数据哈希、硬件信息、CUDA可用性、调度顺序及检查边界。`profile_runs.csv` 和 `profile_summary.json` 列出每次总时间、每条件三次的中位数和辅助时间。无CUDA或CUDA能力探测失败的条件明确记录 `skipped`、原因和空时间，不生成伪造结果或改用CPU替代。CUDA被发现但进程占用查询不可用时拒绝开始。

每个 `runs/repeatXX_<device>_debug_<on|off>/` 内保存请求配置、启动环境、完整stdout/stderr、前后空闲快照、进程时间与工作函数时间；`training/` 内保留原训练的配置、数据清单、环境、逐步日志、checkpoint、验证重载检查和训练汇总。完成前严格验证训练步数、验证选模证据、checkpoint哈希和debug/线程设置。发现源码或数据在比较期间改变，则不发布完成报告。

比较时首先报告四条件的每次值和中位数，并说明机器、步数及上述工作流范围。即使某条件CPU更快，也只能说明这一配置与实现的短训练工作流耗时较低；不能据此证明模型在GPU上普遍更慢，更不能用它推断NumPy线上执行器的GPU性能或论文中的总资源优势。
