# 官方 Chronos-2：独立的预训练零样本比较

本入口直接运行 Amazon 官方 Chronos-2，未重写其网络。它有 119,477,664 个参数；固定公开权重为 477,930,472 字节的 safetensors 文件。这里的“零样本”指本仓库不对该网络做任务特定梯度训练，不表示没有使用过大规模预训练数据，也不表示预训练与测试数据已经证明完全不重叠。[官方模型卡](https://huggingface.co/amazon/chronos-2/tree/29ec3766d36d6f73f0696f85560a422f50e8498c)

官方论文报告其在若干预训练时序基准上的强结果；本仓库不会把这些结果移植为自己的 SOTA 结论。我们的提前量、数据分段和指标需要独立实测。[Chronos-2 技术报告](https://arxiv.org/html/2510.15821v1)

## 固定资产

| 内容 | 固定身份 |
|---|---|
| 官方源码 | `amazon-science/chronos-forecasting` |
| 源码 commit | `1224fafa91e1ecd6674f5204066b159e40b5e4a1` |
| 模型仓库 | `amazon/chronos-2` |
| 模型 revision | `29ec3766d36d6f73f0696f85560a422f50e8498c` |
| 权重 SHA256 | `ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42` |
| 本地源码位置 | `third_party/chronos-forecasting/` |
| 本地权重位置 | `third_party/chronos-2/` |

`fetch_foundation.py` 固定上述版本，核对官方 Git blob 身份、完整权重 SHA256 和文件长度；下载后推理只从本地加载。源码与模型卡的许可证和归属保留。源码 Python 文件、许可证、项目定义均记录哈希，加载前再次检查。没有公开访问所需的 token，不读取私人 Hugging Face 凭据。Git 不提交这些大型资产。

## 两个协议必须分开报告

| 参数名 | 显示名称 | 输入 | 比较解释 |
|---|---|---|---|
| `matched32` | `Chronos2ZS_matched32` | 同训练段均值/标准差，裁剪后除以 `sqrt(p)`；32 个历史位置；段首左侧补零 | 与原监督套件的窗口值对齐，但预训练预算并不相同 |
| `native_raw512` | `Chronos2ZS_native_raw512` | 当前分段内截至预测起点最多512个真实历史值；不外部标准化、不裁剪、不补虚构的零历史 | 更长、未裁剪上下文的独立零样本协议；不是相同输入下的架构对照 |

`p` 是变量数。两者都沿用本仓库分段重置约定；测试起点不借用前一个分段的输入或隐藏状态。这里的 native 表示直接使用原始观测，不表示已经复现官方所有基准设置。Chronos-2 内部自带尺度处理，代码保持官方实现。

每个起点都提供一个形状为 `[p, 已知历史长度]` 的数组。数组中的变量共享同一预测起点，允许模型利用变量间关系。不同起点对应不同 attention group（注意力组，即允许互相交换信息的变量集合），明确设置 `cross_learning=False`。官方数据装载器为不同数组分配不同 group ID，模型据此屏蔽跨组注意力。因此不能为了加速而把所有预测起点当作一个组。[固定版本的数据装载器](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/dataset.py)、[固定版本的分组注意力实现](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/model.py)

模型从这些历史一次生成第1至第D步的分位数预测，只取第D步计分。没有未来协变量，没有把真实中间未来值递给模型。点预测固定为0.5分位数，即中位数。官方 `predict_quantiles` 虽将一个返回变量命名为 `mean`，源码实际上也返回中位数；本适配器不会误称它是条件均值。[固定版本预测管线](https://github.com/amazon-science/chronos-forecasting/blob/1224fafa91e1ecd6674f5204066b159e40b5e4a1/src/chronos/chronos2/pipeline.py)

## 环境与运行

不要在正在训练的服务器环境中升级 torch、numpy 或 transformers。可使用单独环境继承现有兼容基础包；以下示例假设基础环境已经有本仓库依赖，包括 torch、numpy、pandas、requests、psutil、packaging、filelock、fsspec、PyYAML。

```bash
python -m venv --system-site-packages /root/autodl-tmp/rememtree-foundation-env
/root/autodl-tmp/rememtree-foundation-env/bin/python -m pip install --no-deps -r docs/foundation-requirements.txt
/root/autodl-tmp/rememtree-foundation-env/bin/python -m pip install --no-deps -e .
```

若基础解释器本身是另一个虚拟环境，`--system-site-packages` 不保证继承那个虚拟环境的所有包，必须在新环境单独检查依赖。依赖文件不会要求升级已有 torch；官方源码要求 torch>=2.2,<3、numpy<3。服务器 PyTorch2.8/NumPy2.3 满足声明范围，但仍需实际 GPU 冒烟测试确认运行组合。

下载使用普通基础 Python 即可，不需要先导入 transformers：

```bash
python scripts/fetch_foundation.py
```

可以在本地下载后原样复制 `third_party/chronos-forecasting` 和 `third_party/chronos-2` 到服务器相同仓库目录；服务器推理不联网。

然后使用明确的数据集配置。配置中的 `steps/lr` 等监督训练参数不被 foundation 入口使用，不生成虚假的训练日志。

```bash
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol matched32 --output results/foundation/matched32
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol native_raw512 --output results/foundation/native_raw512
```

GPU配置使用 `device: cuda`，建议先用 `foundation_dtype: float32`、`foundation_batch_origins: 8`、`foundation_max_batch_series: 128`。实际起点批量自动限制为不超过128条变量序列（单个多元组不拆散）；显存峰值会记录。BF16是可选的另外一个明示设置，不应在测试成绩出现后悄悄切换数值协议。

本地的可选隔离依赖目录方案如下，不修改原环境包：

```bash
python -m pip install --no-deps --target third_party/foundation-deps -r docs/foundation-requirements.txt
python -m rememtree.evaluate_foundation --config configs/debug_cpu.yaml --protocol matched32 --output results/foundation/matched32 --dependency-root third_party/foundation-deps
```

Windows的 `foundation-deps` 包含平台相关扩展，不能直接复制给Linux；源码和 safetensors 权重可以跨平台复制。

## 工件、重载与计分

`checkpoint.pt` 是本次零样本运行的描述文件，记录固定权重版本、协议与数据身份；真正的模型权重保存在上述官方 safetensors 中，不在每个数据集目录重复复制478MB。评估首先从描述文件构建官方模型，预测完整分段；随后销毁实例，重新从磁盘加载模型，重复全部预测与21个分位数，要求逐元素完全一致。`reload_check.json` 记录实际核对的起点数、权重哈希与描述文件哈希。

主要 MSE/MAE 使用训练尺度标准化、但不裁剪的真实标签；`model_*` 是与本仓库有界标签对应的诊断尺度；`raw_*` 是原始单位。native预测映射回这些评价尺度时不裁剪预测值。`predictions.npz` 另存21个分位数的预测，可用于校准检查；不保证其在当前数据上已经校准。

批次时间包含因果窗口构建、推理、传输和输出转换；模型加载与第二次重载核验分别报告。批次均摊吞吐不能冒充单起点在线延迟。未校准统一费用核，因此 `resource_cost/total_objective` 为 null，不填0。默认 `suite_role=foundation` 单独保存；若明确希望进入跨模型主表，可在配置中设 `suite_role: benchmark`，但两种名字与预算差异必须保留，不能只挑较好的测试协议发表。

## 预训练重叠边界

模型卡和论文说明预训练包含真实数据与合成数据。论文附录明确列出 Electricity 等真实数据源，因此后续新增该家族任务时应优先审计来源与时间段。当前每一个任务是否与预训练逐序列、逐时间戳重叠，尚未完成身份核查；“测试晚于某个模型卡日期”也不自动证明完整测试段无污染。相关不确定性写入每个运行的 metrics 和资产 manifest。[官方预训练数据说明](https://arxiv.org/html/2510.15821v1#A1)、[Chronos 数据集卡](https://huggingface.co/datasets/autogluon/chronos_datasets)、[GIFT-Eval 预训练数据集卡](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)

该比较说明近期官方预训练模型在本任务下的实际表现；单独胜过或输给它，均不能替代完整的最新方法、预算与数据污染审计。
