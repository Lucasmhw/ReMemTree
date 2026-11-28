# ReMemTree：可恢复记忆树的时间序列预测

**ReMemTree（Recoverable Memory Tree，可恢复记忆树）**把多变量预测的修正量分解到固定正交方向，再在线决定哪些方向的记忆驻留、哪些删除、哪些从共同历史特征的短后缀恢复。目标是在预测误差之外，显式计入存储、恢复重算、结构控制和延迟反馈档案的费用。

这是一个可检查、可重新训练的研究实现。实际完成的实验、执行环境和成绩见 [RESULTS.md](RESULTS.md)；计划中的数据集或比较方法不能当作已完成结果。理论诊断图是有限数值检查，不是定理证明，也不意味着取得某种会议接收等级。

本分支 `research/dataset-refinement` 是第三阶段：逐数据集验证选择参考正则先验与离线训练损失，兼顾 MSE 和 MAE。第一阶段归档标签为 `phase1-2026-11-28`，第二阶段标签为 `phase2-2026-11-29`，全部旧结果保留。第三阶段是在看过六个任务既有测试结果后的后续探索，不是新的独立确认。运行入口见 [DATASET_REFINEMENT_REPRODUCTION.md](docs/DATASET_REFINEMENT_REPRODUCTION.md)，实际结果见 [RESULTS.md](RESULTS.md)。

## 1. 先看清这个实现做什么

- **监督训练**：离线使用历史输入和真实未来标签，训练共享非线性编码、状态写入、门控读出等参数。训练完成后保存 checkpoint（模型参数与必要元数据的文件），以验证集选择的 checkpoint 重新构造模型。
- **部署预测**：网络权重冻结，只随真实新观测更新被选择的记忆状态。之后真实标签到达，才更新结构控制器的统计量。没有后台更新已删除的状态，也没有部署时反向传播。
- **预测任务**：在已观察到时刻 `t` 时，使用截至 `t` 的历史，直接预测单个未来时刻 `t + D` 的全部变量。`D` 是提前量。输出不是未来 `D` 个时刻的完整轨迹。
- **比较对象**：同一 checkpoint 的自适应执行、全部驻留、统一后缀回放、参考预测和持久预测；另有固定源码版本的 DLinear、PatchTST、iTransformer、TSMixer、TimesNet、TimeMixer 适配器，以及单独标注协议的官方 Chronos-2 零样本入口。
- **实现边界**：当前模型要求至少两个目标变量；节点不是患者、时刻或任意专家网络，而是一个固定输出修正方向及其独立状态。跨域分别训练说明跨域适用性，不等同于零样本泛化。

### 1.1 架构与真实数据流

```mermaid
flowchart TD
    A[截至 t 的真实观测窗口] --> B[已训练的参考预测器]
    A --> C[共享非线性编码器]
    C --> D[公共历史特征环形缓冲]
    C --> E[被选节点的记忆执行器]
    D -->|删除后需要恢复时：顺序回放后缀| E
    H[结构与资源控制器] -->|节点、驻留/临时模式、恢复长度| E
    E --> F[每个被选节点的修正系数]
    F --> G[固定 Haar 方向重构修正向量]
    B --> I[参考预测 + 修正向量]
    G --> I
    I --> J[在 t 发出对 t+D 的预测]
    J -->|每块抽样保留原预测记录及原概率| K[有界延迟审计档案]
    L[t+D 的真实观测到达] --> M[计算原预测的监督误差]
    K --> M
    M -->|标签成熟且本块账单完整之后| H
    E -->|实际驻留、更新、恢复费用| H
```

`Haar 方向`指一组预先固定、互相正交的向量：每个方向在一组变量的左半部分取正常数、右半部分取负常数，并归一化。正交表示任意两个不同方向的内积为零。树按输入 CSV 的变量顺序平衡二分，支持非二次幂变量数，不根据测试相关性重排变量。

一个节点包括：方向的编号与支持区间、固定节点编码、自己的状态向量，以及当前执行模式。不同节点共享网络权重，但持有不同状态。节点编码参与共享状态更新和读出，使同一个网络可以对不同方向产生不同系数。**节点关联输出方向；它的编码器仍读取整个输入窗口，并不是把输入变量硬切开各自建模。**

**原始 ReMemTree（`basis=contrast`）**中，`p` 表示目标变量数，全部 `p` 个变量对应 `p-1` 个零和修正方向。修正向量各分量之和为零，共同均值方向只能由参考预测器承担。这是原始版本明确保留的表达能力限制；原始 checkpoint、结果身份和适用于它的 F49 误差下界均不改写。

**ReMemTree-FullBasis（`basis=complete`）**是另行命名的扩展：显式增加单位长度的共同常数方向作为树根，共 `p` 个正交方向，因而可以修正共同均值。上图的执行流程仍相同，但其 G 框使用包含常数根的完整基。扩展通过独立配置、重新训练和 `FullBasis/…` 结果名称记录，没有暗中替换原版零和模型；零和误差下界不适用于这个完整基版本。

第二阶段的 `Control/` 使用完整基与原 `legacy/shared` 表示；`Refined/` 使用验证研究选出的 `unit_norm/directional` 表示。`unit_norm` 改变编码权重的初始尺度，避免已经按维度归一化的输入被再次过度缩小；`directional` 为各固定方向提供单独的有界读出权重，使不同方向可以从同一特征与各自状态中读出不同规律。它没有增加独立编码器，也没有改变收缩状态更新。新增权重、范数归一化与读取复制均计入费用；这项表示改进不自动解决控制器开销。原配置默认值和旧检查点行为保持一致，依据见 [表示诊断](docs/REPRESENTATION_DIAGNOSIS.md) 与 [控制成本诊断](docs/CONTROLLER_COST_DIAGNOSIS.md)。

### 1.2 “收缩”为什么允许回放短后缀

令 `s` 表示一个节点的状态向量，`f` 表示同一个当前输入特征，`F(s,f)` 表示一次状态更新。模型的参数化保证：对于任意两份旧状态 `s` 与 `s'`，在接收相同 `f` 后，欧氏距离满足

\[
\|F(s,f)-F(s',f)\|_2\leq\rho\|s-s'\|_2,\qquad 0<\rho<1.
\]

这里 `||·||₂` 是欧氏长度，`ρ` 是该节点的收缩上界。它描述“两个不同起点经过相同新信息后逐渐接近”，并不是让输入特征的数值变小。连续回放 `w` 个相同特征后，旧起点造成的误差至多乘以 `ρ^w`；`w` 是实际回放步数。状态各坐标有界，从零恢复时的误差上界在 `executor.py` 中明确计算。

因此缓冲保存较长历史供选择使用，但每次恢复不必全部重算。短回放便宜但有误差；长回放更接近全历史状态但更贵。驻留模式恢复一次后连续更新；临时模式每次需要输出时从零回放并释放。若收缩很慢、数据要求长期精确信息、或控制成本太高，该机制可能不如全部驻留；实验必须允许出现这种结果。

## 2. 安装：本地与 Linux 服务器

建议使用 **Python 3.12**，在仓库根目录执行以下命令。包的最低版本要求见 [pyproject.toml](pyproject.toml)。CUDA 是 NVIDIA GPU 的计算运行环境；无 GPU 时可把配置的 `device` 改为 `cpu`。

Windows PowerShell：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,baselines]"
python -m pytest -q
```

Linux / SSH 服务器：

```bash
cd /root/autodl-tmp/ReMemTree
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev,baselines]'
python -m pytest -q
```

若服务器已有合适的 Python/PyTorch 环境，也可以直接在该隔离环境执行安装。`-e` 是可编辑安装，改动 `src/` 后不必重装。`dev` 安装测试工具，`baselines` 安装所选上游模型的额外导入依赖。服务器的具体 PyTorch/CUDA/驱动和 Python 版本以运行目录的 `environment.json` 为准；不同设备不承诺逐位相同，但同设备 checkpoint 重载检查要求逐位一致。

若要在新的同平台环境尽量重现本次 Linux/Python 3.12 依赖，使用 [requirements-server-repro.lock.txt](requirements-server-repro.lock.txt)。它固定本次使用的 57 个相关包及其依赖版本，服务器 PyTorch 为 2.8.0、CUDA wheel 为 cu128。先安装匹配的 PyTorch wheel，再装其余固定版本：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-server-repro.lock.txt
python -m pip install -e '.[dev,baselines]'
```

[requirements-local-repro.lock.txt](requirements-local-repro.lock.txt) 记录本次 Windows CPU 环境的 43 个相关包版本；CPU 环境可使用前面的通用安装流程，或在相同平台使用对应本地 lock。两种 lock 不可跨平台混用。依赖版本相同仍需相同数据/源码快照和匹配硬件才能判断复现程度。

`requirements-server.lock.txt` 是服务器镜像的完整 `pip freeze` 观察记录，含 conda 构建路径，**不能直接当作可安装依赖文件**。如需记录自己的实际相关依赖闭包，可运行 `python scripts/environment_lock.py --output requirements-my-platform-repro.lock.txt`；该工具读取当前环境，不替你安装或改变包版本。

所有实验均应在数据盘目录执行；仓库、数据、日志、checkpoint 和图示都使用相对路径。不要把 SSH 密码、访问令牌、私钥写进配置、Git 或报告。

## 3. 下载真实数据并冻结来源

```bash
python -m rememtree.data --datasets etth1 exchange_rate illness weather --root data
python -m rememtree.data --datasets ecb_fx8 --root data
```

按需要扩展：

```bash
python -m rememtree.data --datasets etth2 electricity traffic --root data
```

`fred_fx8` 是另一个可选扩展，**不属于本次正式五数据集的复现前置步骤**。本服务器访问 FRED 官方端点曾超时，未将该扩展纳入正式结果；需要独立尝试时再运行：

```bash
python -m rememtree.data --datasets fred_fx8 --root data
```

每个数据集保存 `data/<name>.csv` 和 `data/<name>.source.json`。来源文件包含下载 URL、获取时间、CSV 的 SHA256、日期范围、变量列顺序和固定镜像版本。SHA256 是检测文件是否改变的内容摘要；同名文件内容变化时不会静默复用。默认重复下载命令复用哈希验证通过的文件，`--refresh` 明确重新取数，可能得到不同快照。

经典数据从 [Time-Series-Library 的固定 Hugging Face 版本](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a) 下载。数据历史来源和限制见 [实验方案](docs/EXPERIMENT_PLAN.md)。可选的 `fred_fx8` 提供从 FRED 官方 CSV 端点下载八条外汇序列的入口，默认截止日期为 `2026-11-27`；成功获取后的快照也不能当成没有修订的历史实时可见数据。

`ecb_fx8` 使用欧洲中央银行官方日度汇率资料。已取得的固定快照包含 6,887 个观测日，范围为 `2000-01-03` 至 `2026-11-27`，实际文件哈希和变量以 `.source.json` 为准。成功下载不等于模型实验已经完成；该扩展套件的结果仍以完成记录为准。

`illness` 是群体公共卫生监测数据，不是患者级医疗验证。患者级 PhysioNet 的扩展方案写在实验方案中，尚未执行的扩展不会被冒充为已完成实验。`electricity` 如果通过 `max_channels: 16` 使用子集，结果必须明确标成 16 通道子集，并保留实际列清单。

五份原始快照的只读检查见 [数据质量审计](reports/data_quality_audit.json)。它们原文件均无空缺数值或无穷值；Weather 训练段有 81 个精确的 `-9999` 值、一个重复时间戳和一个 100 分钟间隔，验证与测试段没有这些记录。可核验的原气象站说明尚未明确当前快照中 `-9999` 的含义，因此报告保留其官方语义未知的记录。原主套件的 `weather` 已完整评估并保留，但对最终主报告已被用户指定的 `weather_clean` 协议替代；原结果只作为原始快照历史档案另存。这些值影响过其训练尺度，不能将旧成绩冒充清洗结果，也不能删除旧结果来隐藏差异。

### 3.1 用户指定的 Weather 清洗扩展

根据用户明确要求，新增独立 `weather_clean`：只把精确的 `-9999` 作为缺失观测处理，不删任何时间行，不覆盖原数据。当前派生文件保留全部 52,696 行，81 个缺失坐标全在训练段。尺度只由训练段真实有效值拟合；输入按时间向前填补，监督使用原始观测掩码，填补值不作为真实标签。验证/测试原单位真值不变且必须完整可见。具体损失归一化、整批无标签时的优化器行为、文件哈希和理论边界见 [WEATHER_CLEAN_PROTOCOL.md](docs/WEATHER_CLEAN_PROTOCOL.md)。

```bash
python -m rememtree.data --datasets weather_clean --root data
python scripts/run_suite.py --config configs/weather_clean_suite.yaml --output results/weather_clean/main
python scripts/run_suite.py --config configs/weather_clean_baselines_suite.yaml --output results/weather_clean/baselines
python scripts/run_suite.py --config configs/weather_clean_full_basis_suite.yaml --output results/weather_clean/full_basis
python scripts/run_foundation_suite.py --config configs/weather_clean_foundation_suite.yaml --output results/weather_clean/foundation --dependency-root third_party/foundation-deps-linux
```

清洗套件完整训练与选模验收后，控制器选择、同 checkpoint 执行消融和配对结构消融也使用清洗来源，分别保存在独立目录：

```bash
python scripts/run_control_selection.py --suite results/weather_clean/main --output results/weather_clean/control_main
python scripts/run_control_selection.py --suite results/weather_clean/full_basis --output results/weather_clean/control_full_basis
python scripts/run_ablations.py --suite results/weather_clean/main --output results/weather_clean/ablations
python scripts/run_matched_basis.py --suite results/weather_clean/full_basis --output results/weather_clean/matched_basis
```

原 ReMemTree 清洗套件用 CPU，五个监督基线用 GPU；各方法仍是两个首种子学习率候选、三个训练种子、每次 300 步，合计 24 次训练。FullBasis 清洗套件仍使用原 CPU 四候选方案；Chronos 在 GPU 上执行两个固定零样本协议。它们分别保存结果，不覆写旧 Weather，命令存在也不表示这些新实验已经完成。设备拆分依据此前 debug 吞吐检查，不改变搜索规则；旧原版 Weather 用 GPU、新原版清洗用 CPU 的差异应保留披露。

清洗会改变训练均值/标准差，因此新旧标准化 MSE 不可直接求改善百分比，不能混在同一排名或当作两份独立领域证据。清洗版主表比较清洗协议内部的方法；原快照另存历史记录。只有在核对相同日期、目标索引、列顺序和原单位真值后，才能另作旧新 `raw_mse` 对照，而且它反映的是清洗、重新拟合尺度、重训、重新选模及设备设置合在一起的变化，不是单独隔离清洗作用的因果实验。

如果最终报告根目录同时包含旧 `weather` 与新 `weather_clean`，性能汇总、资源报告和主图应显式使用 `--exclude-datasets weather`。该过滤只决定展示范围，保留源路径、排除数量和用户指定清洗原因，不改写任何指标，也不按测试分数自动挑选数据版本：

```bash
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
python -m rememtree.plots --results results --output figures/final --exclude-datasets weather --strict
```

默认排除名单为空，保留旧调用行为；未知数据集名会报错，防止拼写错误静默漏报。`--exclusion-reason` 可记录更具体的明确协议理由。验证与资源汇总仍审计被排除的 benchmark，独立 `verify_artifacts.py` 也继续全量核验旧档案；旧原快照的独立报告另存。如果输入根目录本来只含 `weather_clean`，无需也不应传入不存在的 `weather` 排除名。

## 4. 从一次 debug 训练到保存、重载、测试

先查看 [configs/debug.yaml](configs/debug.yaml)。它只训练少量步数，目的在于检查完整路径。`debug: true` 打开异常梯度检测、有限数检查、确定性算法及同步 CUDA 调试；完整基准同样可以保留 debug 设置，耗时相应增加。`device: cuda` 要求可用的 CUDA PyTorch；没有 GPU 时先改为 `cpu`。

```bash
python -m rememtree.train --config configs/debug.yaml --output results/debug/etth1_train
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_adaptive --variant adaptive
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_full --variant full_retain
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_uniform8 --variant uniform_8
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_base --variant base
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_persistence --variant persistence
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_persistence_raw --variant persistence_raw
```

训练程序先用训练段拟合岭回归参考预测器，再训练非线性修正。它只按验证误差保存最优 `checkpoint.pt`，保存模型配置、参数、训练配置、数据哈希、训练尺度及优化器状态。训练结束后从磁盘构造两个新模型，对验证段的预测做逐位一致检查，生成 `reload_check.json`。`evaluate` 在独立调用里再次从磁盘加载 checkpoint，重置状态，在测试段按时间顺序预测；不会用最后一个训练步留在内存中的权重代替已选择 checkpoint。

已完成一项实际本地可移植性核验：把服务器训练并由验证集选中的 ETTh1 checkpoint 载入 Windows，使用 `full_retain` 对完整 3,480 个测试起点预测，再独立重载并重复，Windows 两次结果逐元素一致。记录位于 `results/local_portability/etth1_full_retain`，角色为 `debug`，不混入主成绩或额外种子。这里核验的是同一服务器来源 checkpoint 在本地的完整加载与重复推理，不把它扩大为任意 CPU/GPU 组合逐位一致的承诺。

以上各输出目录必须不同。已有 checkpoint 或已完成指标的目录会拒绝覆盖，避免无意抹掉实验。需要重新实验时指定新的目录。调参应对验证段执行：

```bash
python -m rememtree.evaluate --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_validation --variant adaptive --split val
```

`--overrides` 可接收配置 JSON，但只应用于预先定义并在验证段选择的执行设置；不要在看过测试分数后继续修改参数再声称独立测试。主实验通过 suite 配置统一管理这些选择，避免命令行字符串转义和遗漏。

### 4.1 最重要的配置参数

| 字段 | 含义 | 训练/固定属性 |
|---|---|---|
| `lookback` | 每个输入窗口的历史长度 | 固定超参数，在验证集选择 |
| `horizon` | 目标时刻与当前时刻的间隔 `D` | 任务定义 |
| `feature_dim` | 共享编码后的特征维数 | 固定容量 |
| `state_dim` | 每个节点状态向量的维数 | 固定容量 |
| `kappa` | 状态映射矩阵的范数上界，必须严格位于 0 与 1 之间 | 固定约束常量 |
| `alpha_min`, `alpha_max` | 各层更新时间系数的允许区间 | 固定边界；区间内系数可学习 |
| `clip` | 输入/训练目标标准化后的逐坐标裁剪阈值 | 固定有界性参数 |
| `r_b`, `r_c` | 参考输出与总修正的幅度预算 | 固定约束；`r_c <= clip + r_b` |
| `K` | 同时选择节点数的最大值 | 执行预算；必须允许覆盖最长祖先链 |
| `W` | 公共后缀最大长度，候选回放长度含二次幂和上限 | 固定最大容量，实际长度由控制器选择 |
| `H` | 一个结构配置保持不变的预测起点数 | 块长；主实现要求 `H >= D` |
| `epoch_blocks` | 时间分段统计重启周期的块数 | 预先固定，不能使用未来变化次数 |
| `eta`, `epsilon` | 控制器学习率和探索概率 | 默认由已知实验长度设定；可在验证集选 |
| `lambda_M`, `lambda_C` | 每个 8 字节存储单位每步、每个声明计算单位的价格 | 成本目标的定义；比较时一致 |
| `burn_in`, `score_length` | 训练小序列前导状态建立长度和计损长度 | 训练设置；前导段建立状态，不直接计监督损失 |
| `steps`, `batch_size`, `lr`, `l2`, `ridge` | 梯度步数、批量、学习率、自由参数正则、参考拟合正则 | 优化设置 |

可学习网络参数见 [model.py](src/rememtree/model.py) 的 `ReMemTree`。树方向、节点编号、输出重构规则、幅度边界不通过测试数据学习。在线控制器更新的是选择统计，不是这些网络参数。`K/W/H` 等变化不允许绕过模型的形状、时序和预算断言。

## 5. 运行固定方案的真实数据套件

原始套件的配置和档案身份保留如下；其中 `weather` 仅用于复现原始快照历史结果。最终主比较采用第 3.1 节的 `weather_clean` 独立训练，不能修改原套件的配置后复用旧注册表。

```bash
python scripts/run_suite.py --config configs/suite.yaml --output results/main
python scripts/run_suite.py --config configs/ecb_suite.yaml --output results/ecb
```

该命令的工作清单由 [configs/suite.yaml](configs/suite.yaml) 给出，具体训练步数、种子、提前量、控制配置和比较方法均应先阅读配置。套件的真实完成情况以日志和 `metrics.json` 为准；命令存在不代表其中所有任务已经完成。结果汇总见 [RESULTS.md](RESULTS.md)。

每个结果记录 `suite_role`：`debug` 是管线检查；`benchmark` 是主比较；`sensitivity` 是超参数敏感性；`ablation` 是明确标注的组件对照。主比较图只聚合 `benchmark`，不会把调参和 debug 结果充当额外随机种子。相同数据、任务、方法和种子有重复结果时图程序拒绝静默平均，要求先区分实验身份。

完成运行后可生成经产物审计的 CSV 和中文结果表。默认 `matched_inputs` 要求共同任务的输入窗口、实际上下文和裁剪一致；若将 FullBasis 的不同裁剪设置或 Chronos 的原始 512 步上下文放入同一性能表，必须显式使用 `forecast_task`。下面的目录应替换为实际套件输出目录；第二个命令的根目录应包含待比较的完整套件：

```bash
python scripts/summarize_results.py --results results/main --output reports/raw_snapshot_main --comparison-scope forecast_task
python scripts/summarize_results.py --results results --output reports/final --comparison-scope forecast_task --exclude-datasets weather
```

原主套件也含实际上下文为 1 的固定持久预测及未裁剪原单位参考，因此即使没有 FullBasis/Chronos，整套历史报告仍显式使用 `forecast_task`；默认 `matched_inputs` 严格拒绝其与多步有界神经输入的混合。两种模式都核验相同数据哈希、变量顺序、划分边界、训练均值/标准差、未裁剪的原始与标准化真值、预测起点、目标索引及目标日期。`forecast_task` 只放宽输入协议；报告逐项披露窗口、实际上下文、输入/标签裁剪、结构基与零样本预训练状态，因此是**预测任务性能比较，不是单独隔离架构影响的因果结论**。不同 clip 的有界 `total_objective` 只保留单运行审计值，不进入该模式的跨模型汇总；费用比只允许原 adaptive 与同 checkpoint、同配置、完整种子配对的执行对照。

原版与 FullBasis 的 `adaptive/adaptive_tuned` 完整资源对照另用专门报告，分别配对各自同 checkpoint 的 `full_retain/uniform_4/uniform_16`：

```bash
python scripts/compare_execution_costs.py --results results --output reports/final_execution_costs --exclude-datasets weather
```

默认要求完整种子集合 `20261127 20261128 20261129`；其他预声明集合用 `--expected-seeds` 显式给出。程序逐文件核验真实预测、身份与账单，导出 `execution_cost_pairs.csv`、`execution_cost_report.json` 和 `EXECUTION_COSTS.md`。缺少任一种子或成本证据时保留原因，整组不做部分种子均值；不同 clip 不合并。控制器周期、学习率等执行策略设置允许不同，数据/标签、checkpoint、价格和计费定义必须相同。账单是完整声明范围内的数值代理，仍不是整机硬件成本。

当前主套件的选择规则是：每个数据/提前量/方法仅在首个种子上比较两个学习率，以有界模型尺度验证 MSE 选胜者；首种子直接复用胜者 checkpoint，其他种子用选定学习率独立训练。这不是每个种子重新独立调参。选择报告保存全部候选和胜者；测试分数不参与选择。

完成相应套件训练后，可执行预先声明的控制器验证选择和执行消融；其中 FullBasis 控制命令需先完成本节下方的 CPU FullBasis 训练。以下 `--suite` 指向原套件的注册表；原始 Weather 已有完整历史评估，后续执行范围显式排除它，并在独立清洗套件上补充对应实验。该排除只跳过指定数据集的执行，不修改原训练注册表、候选选择或已有产物：

```bash
python scripts/run_control_selection.py --suite results/main --output results/control_main --exclude-datasets weather
python scripts/run_control_selection.py --suite results/ecb --output results/control_ecb
python scripts/run_control_selection.py --suite results/full_basis_cpu --output results/control_full_basis --exclude-datasets weather
python scripts/run_ablations.py --suite results/main --output results/ablations_main --exclude-datasets weather
python scripts/run_ablations.py --suite results/ecb --output results/ablations_ecb
python scripts/run_suite.py --config configs/horizon_suite.yaml --output results/horizon
```

控制器候选固定为统计周期 `E ∈ {8,128}` 与结构学习率 `eta ∈ {0.01,0.05}` 的四种组合，探索概率固定为 `0.1`。只使用每任务首种子的验证集完整数值代理总目标选取，随后对所有测试种子固定同一设置。结果另命名 `adaptive_tuned`，原 `adaptive` 保留。这给 ReMemTree 增加了控制器选择预算，而独立神经骨干仍只有两个学习率候选，因此**不能声称各方法的总调参预算完全相等**。默认固定 `E=8` 会不断重启先验，原理论界并不自动保证渐近次线性完整成本。

消融共享同一 checkpoint，比较自适应、固定祖先闭合驻留子树、全驻留、统一回放和无修正参考；这是执行机制消融，不是每个变体重新训练。补充提前量配置对 ETTh1 的 `D=1/12` 采用预声明方法与种子，实际是否完成仍看结果档案。

FullBasis 的四组搭配搜索与 TimeMixer 的两个学习率搜索并不等预算；窗口、clip、初始化、容量、验证尺度和控制器设置也可能不同。各自每次训练 300 步不能证明相同总算力。准确的预算表、三个种子的统计限制和允许结论见 [实验公平性审查](docs/EXPERIMENT_PLAN.md)。最终五个任务为 ETTh1、Exchange Rate、ILI、weather_clean 和 ECB FX8，实际覆盖四类广义领域；原 Weather 不额外计为第六个任务。监督模型逐数据集重新训练，不是同一模型跨域零样本迁移。

FullBasis 正式运行现采用 [configs/full_basis_cpu_suite.yaml](configs/full_basis_cpu_suite.yaml)，独立从头输出到 `results/full_basis_cpu`。它与原 GPU 配置保持相同四候选、300 步和验证选择规则，仅改变执行设备与行政名称：

```bash
python scripts/run_suite.py --config configs/full_basis_cpu_suite.yaml --output results/full_basis_cpu --stage train
python scripts/run_suite.py --config configs/full_basis_cpu_suite.yaml --output results/full_basis_cpu --stage evaluate --exclude-evaluation-datasets weather
```

该设备调整仅依据开启 debug 后的吞吐测试决定，未依据测试误差。旧 GPU 的未完成试验保存在 `results/full_basis`，并以 `suite_superseded.json` 标注；不得与 CPU 正式运行混合，也不当成额外随机种子。原主套件与 TimeMixer 的 GPU 运行保持各自身份。不同设备的训练耗时须连同硬件与 debug 设置解释，不能直接归因于模型速度优势。

要检查完整基与原对比基在同一所选训练设置下的差异，可另运行匹配结构消融；它复制 FullBasis 首种子验证选中的设置，仅改变基定义后从头训练，角色为 `ablation`，不与同 checkpoint 执行消融混合：

```bash
python scripts/run_matched_basis.py --suite results/full_basis_cpu --output results/matched_basis
```

该命令是原五任务 CPU 套件的结构消融，若含原 `weather`，该部分也只归档而不进入最终主比较。清洗版本应另以 `--suite results/weather_clean/full_basis --output results/weather_clean/matched_basis` 运行，不能借用旧 Weather 的选模记录。来源必须先通过完整训练与选模产物验收，但不要求先查看来源测试成绩。节点数、深度和幅度归一化会随基改变，因此这也不是孤立一个均值参数的实验；具体限制和配对字段见 [MATCHED_BASIS_ABLATION.md](docs/MATCHED_BASIS_ABLATION.md)。

正式论文建议每任务至少三个、优选五个独立种子，在相同时间索引上做成对比较。当前完成种子数、参数搜索量和数据覆盖由结果报告明确列出，不预先声称完成大规模验证。需要追加实验时另存配置版本，并保留旧结果身份和日志。

## 6. 代表性预测基线

先取得固定 commit 的上游源码：

```bash
python scripts/fetch_baselines.py
python -m rememtree.baselines --config configs/debug.yaml --baseline DLinear --output results/debug/dlinear_train
python -m rememtree.baselines --config configs/debug.yaml --baseline PatchTST --output results/debug/patchtst_train
python -m rememtree.evaluate_baseline --checkpoint results/debug/dlinear_train/checkpoint.pt --output results/debug/dlinear_test --split test
```

可用名字还包括 `iTransformer`、`TSMixer`、`TimesNet`、`TimeMixer`。该训练入口保存 checkpoint 和重载检查；基线测试与主比较由 `run_suite.py` 统一执行。源码放在不提交 Git 的 `third_party/Time-Series-Library/`，保留上游许可证，并验证完整 Python 文件集合及哈希。当前固定源码 commit 为 `4e938a1767106324dd753b2a44832bf870a0252e`。

适配器使用上游网络，不把本地简化网络冠以原论文模型名。但是输入预处理、直接提前量任务、小规模超参数和训练预算是本仓库自己的共同协议，**不能称为复现原论文全部 benchmark**。TSMixer 使用 TSLib 的实现，并非 Google 原作者仓库。TimesNet 的上游频率选择依赖批内统计，测试时逐起点处理，避免一个预测借用未来起点窗口。训练步数相同也不等于总训练样本数或 FLOPs 相同，报告中另记录参数量、样本量和时间。

用户追加的 **TimeMixer** 已接入同一固定 TSLib 源码，采用上游支持的移动平均分解 `moving_avg` 和平均下采样 `avg`，不修改上游网络。三层下采样、窗口 2 将 32 个观测形成 32/16/8/4 四个尺度；`channel_independence=1` 表示同一时间混合网络分别处理各变量，`use_norm=1` 表示只用当前输入窗口计算每个样本的归一化统计。这里不启用固定源码中的 DFT 分解，因为它的阈值依赖同批其他起点；也不启用其 `conv` 下采样，因为该分支每次前向新建未注册卷积权重，不能由保存的 checkpoint 确定。选用这些原生配置不等于复现原论文全部训练协议。[论文](https://arxiv.org/abs/2405.14616)与[固定源码](https://github.com/thuml/Time-Series-Library/blob/4e938a1767106324dd753b2a44832bf870a0252e/models/TimeMixer.py)可核查具体机制。

```bash
python -m pytest tests/test_timemixer.py -q
python scripts/run_suite.py --config configs/timemixer_suite.yaml --output results/timemixer --stage train
python scripts/run_suite.py --config configs/timemixer_suite.yaml --output results/timemixer --stage evaluate --exclude-evaluation-datasets weather
```

该原始追加套件覆盖 ETTh1、Exchange Rate、ILI、原 Weather、ECB FX8，每任务三个种子、两个首种子学习率候选、每次训练 300 步。最终气象比较采用 `configs/weather_clean_baselines_suite.yaml` 内的 TimeMixer 独立训练；原 Weather 记录仅归档，不能与清洗结果混合。以验证集选择学习率，之后沿用选定值训练其余种子；保留原套件配置与结果。前后向、不同批次起点隔离和 checkpoint 重载的单元检查使用明确标注的合成测试数据，**不代表真实数据的 TimeMixer 成绩已经完成**；实际训练与测试完成状态以套件日志、重载证据和 [RESULTS.md](RESULTS.md) 为准。

PADRE、AURA 等位于 [完整文献比较计划](docs/RELATED_BASELINES.md)，不在当前已支持入口里的方法不能当成已运行。最近邻适配需要独立验证，普通 SGD 不能冒充这些方法。

官方 Chronos-2 另设固定权重的零样本比较，分别保留 `Chronos2ZS_matched32` 与 `Chronos2ZS_native_raw512` 两个名称。后者拥有更长、未经外部裁剪的原始上下文；两个协议都固定用中位数点预测，并不声称这是 MSE 最优的条件均值。外部预训练预算不等同于本任务 300 步训练，逐序列数据污染尚未排除。独立依赖、资产校验、单次入口及新增套件编排以 [FOUNDATION.md](docs/FOUNDATION.md) 为准；运行入口存在不表示两个协议的真实成绩已完成。

在该文档所述的 Linux 隔离依赖已安装后，当前编排将四个非气象任务与独立清洗任务分开保存。下面执行四数据集 × 两协议；第 3.1 节的清洗配置再执行两个协议，合计仍为五任务、十项推理。仅用一个推理种子，不生成虚构训练重复：

```bash
python scripts/run_foundation_suite.py --config configs/foundation_nonweather_suite.yaml --output results/foundation_nonweather --dependency-root third_party/foundation-deps-linux
```

原 `configs/foundation_suite.yaml` 的五任务设计保留用于追溯，其中原 Weather 已被清洗协议替代；不能把同一非气象任务的重复评估当成额外随机种子，也不要将不同配置指向已绑定另一配置的输出注册表。

## 7. 训练损失、评估尺度和资源账本

以下公式适用于目标坐标全部实际观测到的训练样本；`weather_clean` 的缺失坐标不参与监督，其有效坐标归一化与整批无标签规则见第 3.1 节和 [清洗协议](docs/WEATHER_CLEAN_PROTOCOL.md)。`p` 是目标变量数，`y` 是标准化、裁剪后再除以 `sqrt(p)` 的训练标签，`ŷ` 是同尺度的预测，`θ` 是参与正则化的自由网络参数。完整目标时训练最小化

\[
\mathcal L_{\mathrm{train}}=\operatorname{mean}_{\mathrm{batch,time}}\!\left[\sum_{j=1}^{p}(\hat y_j-y_j)^2\right]+\lambda_2\|\theta\|_2^2.
\]

`j` 是变量坐标；`λ₂` 对应配置 `l2`；平均只遍历训练小序列计损段及批内样本。参考岭回归先在训练段单独拟合，之后固定。`train_loss` 是上述平方误差和加正则，`train_mse` 是每坐标均方误差；两者单位和数值不能直接比较。独立上游基线使用显式记录的每坐标 MSE 训练准则。

| 字段 | 正确解释 |
|---|---|
| `metrics.mse`, `metrics.mae` | 标准化但**未裁剪真实标签**上的主要测试误差；预测映射回标准化尺度 |
| `metrics.raw_mse`, `metrics.raw_mae` | 未裁剪原始真实值上的误差；跨不同单位变量求和需谨慎 |
| `metrics.model_mse`, `metrics.model_sse_sum` | 有界模型尺度上的坐标均方误差与总平方误差和，用于理论和成本目标 |
| `predictions.y_true/y_pred` | 与主要测试指标一致的标准化尺度 |
| `predictions.model_y_true/model_y_pred` | 理论有界尺度 |
| `predictions.raw_y_true/raw_y_pred` | 原始单位尺度 |
| `trace.loss` | 控制账本使用的有界向量平方误差和 |
| `trace.standardized_loss` | 主指标尺度的逐起点坐标均方误差 |

`persistence` 沿用有界预处理后的最后观测，`persistence_raw` 使用不裁剪的原始最后观测。两者实际都只读当前 1 个观测，无需 checkpoint 记录的 32/64 步训练窗口；报告分别披露来源 `lookback` 与实际 `context_length=1`，原单位版本 `input_clip=None`，固定规则的选择指标为 `none_fixed_rule`。`persistence_raw` 与 `FullBasis/persistence_raw` 是同一固定规则的两种来源档案标签，不是两个独立方法，也不因 checkpoint 种子不同而形成独立训练重复。金融比较尤其应同时报告两者。`clipping_fraction` 给出数据被裁剪的比例；不能只报告裁剪标签上的有利误差。未裁剪的外部对照不自动继承有界模型的理论假设。

资源目标中，`M_t` 表示时刻 `t` 的已计费数值载荷，以一个 8 字节单位计；`C_t` 表示该时刻声明的标量运算代理数量。两者不是测得的整机 RAM 或真实硬件 FLOPs。总目标为

\[
\sum_t\|\hat y_t-y_t\|_2^2+\lambda_M\sum_t M_t+\lambda_C\sum_t C_t+\text{初始化与收尾费用}.
\]

`λ_M/λ_C` 分别是配置里的存储和计算单价。账本包含共享权重、特征缓冲、状态、控制统计、动态规划工作区、待反馈档案、更新/读出/删除工作，以及初始化和最后反馈收尾。`node_resource_cost` 只包含节点相关部分；真正比较总成本要用 `resource_cost` 和 `total_objective`，不能只看节点费用。全部驻留组不承担它不需要的控制器费用。

实际缓存容量以 `effective_buffer_W` 为准；`requested_config_W` 是请求配置的候选最大长度。`uniform_4` 仅保留 4 个特征，`uniform_16` 仅保留 16 个；全驻留/固定驻留只需 1 个。不能把自适应最大缓冲容量强加给不需要它的基线来制造节约。

此外记录进程常驻内存峰值 `peak_process_rss_bytes`、实际墙钟时间、控制器时间和日志写入时间。Python 对象、库内部工作内存和研究评测数组不等于理论载荷，二者分别报告。离线诊断的全历史影子状态及反事实回放也单独收费，不能悄悄作为免费在线预测步骤。

共同初始化和控制初始化的工作代理分别计费，checkpoint 磁盘加载耗时与字节量单列，磁盘 I/O 未校准为同一标量价格。对没有一致完整费用核的上游骨干，`resource_cost` 留空而不是写零；费用前沿图明确省略这些方法，精度比较仍包含其真实结果。

### 7.1 CPU／GPU 训练速度对照

此前用于选择执行设备的并发速度探测不是公平硬件基准。需要在正式实验全部结束后，用同一个固定 ETTh1 FullBasis 小规模配置，串行比较 CPU/CUDA 与 debug 开关，各重复三次：

```bash
python scripts/profile_training_device.py --data-root data --output results/device_profile --steps 20 --repeats 3
```

结果保存至 `results/device_profile/profile_summary.json` 和 `profile_runs.csv`，每次的配置、日志、checkpoint 与验证重载证据一并保留。主时间包含完整新进程工作流；辅助训练步间隔不等于 GPU 内核时间。当前线上记忆执行器是 NumPy CPU 实现，这项对照不能证明其 GPU 版本更慢，也不能推出普遍的能耗、内存或总体资源优势。范围、占用检查和 debug 定义见 [设备计时说明](docs/TRAINING_DEVICE_PROFILE.md)。

## 8. 数值理论诊断与 50 种图示

在已完成预测的目录添加诊断文件，便于绘图关联同一个 checkpoint 和数据：

```bash
python -m rememtree.diagnostics --checkpoint results/debug/etth1_train/checkpoint.pt --output results/debug/etth1_adaptive --split test --sample-origins 12
python -m rememtree.plots --results results --output figures --exclude-datasets weather --strict
python -m rememtree.plots --results results --output figures_selected --only F11 F26 F37 F47 F48 F49 F50 --exclude-datasets weather --strict
```

诊断输出 `theory_checks.csv`、`contraction_checks.csv`、`basis_checks.json` 和 `diagnostics_summary.json`。检查包括：固定方向的正交性与零和性、共同输入下的一步收缩、后缀恢复的状态误差、读出误差和改变单个节点时损失变化的数学上界。检查点按时间均匀选取，不按结果挑选。数学界基于实数算术，浮点检查使用明确容差；当前未做区间算术的计算机认证。

完整图目录见 [FIGURE_CATALOG.md](docs/FIGURE_CATALOG.md)。50 种图不是同一折线换颜色：包含任务误差地图、匹配排名、种子分布、提前量响应、误差费用前沿、优化轨迹、残差相关/频谱、成对时间块 bootstrap、延迟执行资源轨迹、节点驻留与回放热图、模式转移、恢复误差与收缩界检查等。F49 检查固定零和修正无法改变的共同方向误差下界；F50 在严格配对和账本核验后，显示已实现动作轨迹相对全驻留/统一回放的价格盈亏区域。

F49 的架构下界不是精度成功保证。F50 只是给保存的真实动作轨迹重新定价；改变价格后重新运行控制器可能选择不同动作，不能把此图当成那些新策略的实验结果。两图缺少所需证据时仍明确跳过。

每张图输出 PNG 与 PDF，并在 `figures/figure_manifest.json` 中保存使用的文件路径、SHA256、数据选择规则、解释限制及生成状态；`figures/INDEX.md` 是入口。缺少必要实验时明确跳过并说明原因，绝不补造数据。**有 50 个作图函数不表示已有 50 种真实结果图**，实际生成数量以 manifest 为准。

图的默认代表运行优先选择主比较里的 ReMemTree，再按路径排序；不用测试分数挑最漂亮样本。依赖时间块 bootstrap 的区间是固定已训练模型下的经验稳定性分析，不能保证任意非平稳过程下的严格覆盖率。缺失证据不是失败结果的借口，真实不利结果同样需要保留。

## 9. 文件布局与如何复核

```text
configs/                  固定训练与套件配置
src/rememtree/
  data.py                 固定来源、时间分段、训练尺度、合法目标
  tree.py                 平衡 Haar 方向与快速投影/重构
  model.py                共享监督模型、受限参数化、NumPy 部署导出
  executor.py             真删除、驻留、临时后缀恢复、操作计数
  controller.py           树预算分布、抽样、延迟统计、时间分段加权
  train.py                监督训练、验证选择、checkpoint 保存/重载
  evaluate.py             因果测试、原预测审计、完整成本与预测档案
  baselines.py            固定源码版本的共同任务适配
  diagnostics.py          与预测路径分离的数值理论检查
  plots.py                50 种证据驱动的科学图示
scripts/                  上游源码获取、套件执行与报告工具
tests/                    模型、执行器、控制器、数据和适配检查
docs/                     实验方案、文献来源、图目录、控制器审计
data/                     本地真实数据和来源文件，不提交 Git
third_party/              固定上游源码及许可证，不提交 Git
results/                  训练、预测、统计、日志、模型与诊断档案
figures/                  实际结果图与来源 manifest
```

一次训练至少应有 `config.json`、`data_manifest.json`、`environment.json`、`train_log.csv`、`training_summary.json`、`checkpoint.pt` 和 `reload_check.json`。一次完成的在线评测应有 `metrics.json`、`predictions.npz`、`trace.csv`、`selected.csv`、`feedback.csv` 等；独立骨干不伪造没有的节点控制文件。套件日志保留标准输出和异常，任何未完成实验不能仅凭目录存在算成功。

训练目录的 `reload_check.json` 验证验证段重载；ReMemTree 评测目录的同名文件验证新实例重载后的真实测试预测；独立上游基线的真实测试重载证据是 `evaluation_reload_check.json`，其 `reload_check.json` 是训练验证报告副本。查看 `verified_on`/`split`，不能把验证重载混称为测试重载。

Git 保存代码、配置、文档和聚合报告；默认不提交大体积原始数据、checkpoint、完整预测档案、原始运行日志和图文件，这些仍保留在本地与服务器。克隆仓库后按来源重新下载、按配置训练，或通过明确提供的结果归档取得原始运行工件。只克隆 Git 历史并不自动获得已训练权重与全部训练日志。复现实验时保存当前 commit、环境版本、数据摘要和上游 commit 四者。

服务器产物下载后不要改写原始 JSON 中的绝对路径。按 [ARTIFACT_MIGRATION.md](docs/ARTIFACT_MIGRATION.md) 提供前缀映射；通过环境变量 `REMEMTREE_ARTIFACT_PATH_MAP` 可让验证、性能汇总和上述资源报告继承同一映射，同时强制核验本地源 CSV 与 checkpoint 的哈希。

## 10. 能保证什么，哪些必须靠证据

代码要求输入因果、训练尺度固定、标签不跨分段、删除状态不后台更新、原预测不被重算覆盖、原抽样概率归档、预算和祖先闭合合法。测试对小树枚举检查动态规划和边际概率，并核对监督模型与冻结执行器数值一致性。更多控制器对应关系见 [controller_audit.md](docs/controller_audit.md)。

这些保证不意味着任意数据上更准、更便宜，也不意味着完整统计定理已经由一次实验自动验证。低维预测中控制器开销可能超过节约；固定变量次序和原始 contrast 版本的零和修正可能限制表达；极端漂移与长延迟可能使过去反馈价值变低。只有在真实误差、完整成本、置信分析和失败案例都公开后，才能描述具体在哪些任务和价格区间优于全保留或统一回放。

更多研究设计与最近邻定位：[完整实验方案](docs/EXPERIMENT_PLAN.md)、[方法来源与比较边界](docs/RELATED_BASELINES.md)、[图示清单](docs/FIGURE_CATALOG.md)。

原公式到源码的逐项对应及原始推导来源：[MODEL_IMPLEMENTATION.md](docs/MODEL_IMPLEMENTATION.md)、[未经修改的理论源码](docs/theory_source/README.md)。

本地与服务器操作、归档及恢复：[OPERATIONS.md](docs/OPERATIONS.md)。独立审查记录：[REVIEW_NOTES.md](docs/REVIEW_NOTES.md)。生成正式图后运行 `python scripts/build_gallery.py --figures figures`，可离线打开 `figures/gallery.html` 检索全部 PNG/PDF。
