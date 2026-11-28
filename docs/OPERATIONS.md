# 本地与服务器操作记录

本仓库通过 GitHub Desktop 新建并发布到 `https://github.com/Lucasmhw/ReMemTree`，创建时保持私有。源码、配置、测试、理论对应说明和小型结果汇总保存在 Git 中。原始数据、已训练权重、逐起点预测、完整执行日志和图片保存在本地及服务器目录，不依赖 Git LFS。

## 环境与目录

- Windows 本地仓库：`C:/Users/homa0245/Documents/Codex/2026-11-27/hello-nested-learning-moe-baseline-6/ReMemTree`。
- 服务器数据盘仓库：`/root/autodl-tmp/ReMemTree`。
- 服务器独立虚拟环境：`/root/autodl-tmp/rememtree-venv`，使用服务器已有 PyTorch/CUDA。
- 运行目录采用相对路径；请先进入仓库根目录再运行 README 命令。
- 本地 CPU 与服务器 CUDA 环境快照分别保存在 `requirements-local.lock.txt` 和 `requirements-server.lock.txt`。它们是观察记录，不能把 Windows CPU 的 PyTorch 安装行原样当作所有 CUDA 服务器安装命令。

登录使用用户自己的 SSH 认证；仓库不保存密码或私钥。首次服务器部署采用本地下载后 SFTP 传输，因为该服务器直连部分数据托管站超时。数据仍保留官方来源、固定版本和 SHA256，未替换为模拟数据。

## 长实验与恢复

```bash
cd /root/autodl-tmp/ReMemTree
source /root/autodl-tmp/rememtree-venv/bin/activate
python scripts/run_suite.py --config configs/suite.yaml --output results/main --stage train
python scripts/run_suite.py --config configs/suite.yaml --output results/main --stage evaluate --exclude-evaluation-datasets weather
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb --stage train
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb --stage evaluate
```

原主套件的原始 Weather 已完整评估并保留；上面的后续评估范围不再重跑它。训练注册表仍包含全部原候选，不能编辑配置删除 Weather 后复用旧注册表。范围过滤另存包含 scope 哈希的设计与 `complete_requested_scope` 完成信息，不把“所请求范围完成”冒充原完整设计全部完成。需要精确复现旧 Weather 档案时可单独采用原无过滤命令，结果只作历史报告。

用户指定的清洗气象独立运行：

```bash
python -m rememtree.data --datasets weather_clean --root data
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

清洗原 ReMemTree/FullBasis 使用 CPU，五个监督基线与 Chronos 使用 GPU；来源、掩码、尺度与预算见 [WEATHER_CLEAN_PROTOCOL.md](WEATHER_CLEAN_PROTOCOL.md)。CPU 正式 FullBasis 来源为 `results/full_basis_cpu`，清洗版本来源为 `results/weather_clean/full_basis`，二者注册表不互换。

后台运行可在自己管理的 tmux 会话中执行，或使用 shell 的 `nohup COMMAND > logs/NAME.log 2>&1 < /dev/null &`，随后检查进程与日志。不能仅凭启动命令成功就认为训练完成。

套件会重新核验已经完成的任务并复用；失败或部分训练目录被保留，不覆盖检查点，也不从不完整状态假装精确续训。需要重试失败任务时，先读 `failure.json` 和 `stdout.log`，修复原因，再使用新的输出根目录。`--stage evaluate` 要求完整且身份正确的选定检查点注册表。

## 完整性与结果入口

```bash
python scripts/verify_artifacts.py --results results
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
python -m rememtree.plots --results results --output figures --exclude-datasets weather --strict
python scripts/build_gallery.py --figures figures
python scripts/source_snapshot.py --output reports/source_manifest.json
```

这些汇总与作图命令假定完整根目录确实含原 `weather` 档案，并显式将它移出最终主表/主图，以 `weather_clean` 替代；排除数量、源路径/摘要和原因会写入报告。未知排除名会报错；仅清洗根目录不应使用该排除项。`verify_artifacts.py` 的完整性检查不排除旧 Weather，保留其原有证据；迁移到本地时使用 [ARTIFACT_MIGRATION.md](ARTIFACT_MIGRATION.md) 的路径映射，不改写原 JSON。原始快照单独报告可用 `python scripts/summarize_results.py --results results/main --output reports/raw_snapshot_main --comparison-scope forecast_task`。原套件含只读当前 1 个观测的持久预测和未裁剪原单位参考，与神经模型实际输入不同，默认 `matched_inputs` 会正确拒绝；显式模式仍严格核验相同目标、日期及训练尺度。

`figures/gallery.html` 可直接在浏览器离线打开；没有服务器程序或第三方脚本。每张图保留 PNG、矢量 PDF 和证据清单。汇总表不把不同任务、不同配置或调参记录混成随机种子重复。

每次正式评估都从存盘检查点构造新实例。ReMemTree 另用第二次独立载入、零初始状态和已发行配置重放全部测试起点；这验证模型持久化与推理身份，不等于再次独立运行完整控制器。上游骨干则独立载入两次并核对整个测试预测数组。

## 性能测量范围

调试实验开启数值断言、确定性算法、梯度异常检测及 CUDA 同步调试。训练可能由多个套件并行使用同一 GPU，训练日志时间因此不是模型间公平吞吐排名。正式推理阶段应在训练结束后顺序执行；真实调度信息以交付报告为准。

正式 FullBasis、TimeMixer 的原任务配置分别位于 `configs/full_basis_cpu_suite.yaml`、`configs/timemixer_suite.yaml`。Chronos 当前使用 `configs/foundation_nonweather_suite.yaml` 加独立清洗配置，原 `configs/foundation_suite.yaml` 仅保留原五任务设计身份；清洗版各方法的独立配置见上面的命令。FullBasis 的旧 GPU 探索保留在 `results/full_basis` 并标记 superseded；CPU 正式套件从头训练，保存在 `results/full_basis_cpu`。必须保留独立输出目录与方法名，不能覆盖原版结果。完整比较使用上面的 `forecast_task` 显式模式；只有实际输入及原有审计协议均匹配的子集才可用默认严格输入模式；含持久预测的原版完整套件仍用 `forecast_task`。

本地与服务器之间复制 checkpoint 后，可直接使用 `python -m rememtree.evaluate --checkpoint <本地checkpoint路径> --output <新的本地输出目录> --variant full_retain` 在 Windows CPU 上推理；先进入本地仓库根目录，保持同哈希数据。GPU训练的权重无需重新训练即可按CPU入口加载。这里检验的是每台主机内部的独立重载一致性，不保证两台主机预测逐位相同。已有完整运行的来源路径和哈希记录不应为了迁移而被静默改写；新推理另存新的目录。

数值载荷与声明的工作单位、进程 RSS、GPU 显存和真实墙钟时间分别记录。磁盘读写、框架反序列化及 Python 对象开销未被校准成同一个资源价格，不能把数值总目标称为整个服务器的账单。测试预测和理论诊断属于研究记录；它们的存储不应被隐藏成部署算法的免费内存。
