# 图示目录与证据约定

本模块包含 50 种不同问题驱动的图示。全部从已保存实验文件读取数据；缺失证据时写明 `skipped`，不伪造曲线。每张成功图输出 PNG 与 PDF，并记录输入文件 SHA256。图示支持理论假设和执行机制的经验检查，不替代定理证明。

## 运行

```bash
python -m rememtree.plots --results results --output figures --strict
python -m rememtree.plots --results results --output figures_selected --only F11 F21 F37 F38 F39
```

查看 `figure_manifest.json` 的 `generated/skipped/error` 状态及 notes，再看 `INDEX.md`。`--strict` 对非预期绘图错误返回失败；缺少可选实验数据仍保留明确跳过记录。默认代表性轨迹先按角色优先主比较，再优先 ReMemTree（`adaptive`），随后按目录名字顺序选择；不按测试分数选择最好案例。F01–F06 在存在 `suite_role` 时只聚合 `benchmark`，拒绝重复任务/方法/种子；旧档案没有角色时明确提示需要人工检查。F41 特意展示最差事件，并在标题明确说明。

## 50 类图示

| ID | 图示 | 要回答的问题 | 所需真实记录 |
|---|---|---|---|
| F01 | Forecast error across tasks | Which methods perform well on matched tasks? | metrics.json: mse |
| F02 | Skill relative to the saved reference | Does the correction improve its own reference prediction? | predictions.npz: baseline |
| F03 | Matched-task rank map | Are results consistent across tasks? | metrics.json: >=2 models on common tasks |
| F04 | Seed sensitivity | How much does initialization affect results? | metrics.json: >=2 seeds per group |
| F05 | Horizon response | How does difficulty change with prediction lead? | metrics.json: >=2 horizons |
| F06 | Error-cost tradeoff | Is lower error worth its complete accounted cost? | metrics.json: resource_cost,mse |
| F07 | Training and validation trajectories | Did optimization stabilize before selection? | train_log.csv: train_loss,val_mse |
| F08 | Optimization-validation phase portrait | Does fitting training data continue to improve validation? | train_log.csv: train_loss,val_mse |
| F09 | Gradient norm trace | Were gradients finite and stable? | train_log.csv: grad_norm |
| F10 | Learning-rate schedule | Which optimization schedule was actually used? | train_log.csv: lr |
| F11 | Prediction and truth overlay | What does a fixed unselected test interval look like? | predictions.npz |
| F12 | Signed residual timeline | When are predictions systematically high or low? | predictions.npz |
| F13 | Residual distribution | Are errors asymmetric or heavy-tailed? | predictions.npz |
| F14 | Prediction-truth joint density | Are scale and extreme values represented correctly? | predictions.npz |
| F15 | Binned regression reliability | Do predicted levels correspond to observed average levels? | predictions.npz |
| F16 | Per-variable error | Which variables benefit or suffer? | predictions.npz |
| F17 | Residual dependence map | Does unexplained cross-variable structure remain? | predictions.npz: >=2 variables |
| F18 | Residual autocorrelation | Is temporal dependence left in prediction errors? | predictions.npz |
| F19 | Residual frequency spectrum | Which error timescales remain? | predictions.npz |
| F20 | Absolute-error ECDF | How frequent are large point errors? | predictions.npz |
| F21 | Cumulative gain ledger | When does the model accumulate improvement over reference? | predictions.npz: baseline |
| F22 | Rolling prediction error | How does performance change across the stream? | predictions.npz |
| F23 | Error by target-change magnitude | Are abrupt changes associated with forecast failures? | predictions.npz |
| F24 | Latency tail distribution | What do typical and tail prediction costs look like? | trace.csv: wall_ms |
| F25 | Latency versus actual updates | Does work count explain runtime? | trace.csv: update_calls,wall_ms |
| F26 | Memory component ledger | Do controller and archive dominate node storage? | trace.csv: memory_bytes,controller_bytes,archive_bytes |
| F27 | Controller overhead share | How much runtime is spent choosing structures? | trace.csv: controller_ms,wall_ms |
| F28 | Active versus resident nodes | How much selected computation is kept in memory? | trace.csv: active_nodes,resident_nodes |
| F29 | Replay work ledger | When is computation spent reconstructing memory? | trace.csv: update_calls,replayed_steps |
| F30 | Selected-node activity raster | Which output tasks receive resources over time? | selected.csv: block,node; trace.csv: block |
| F31 | Replay precision map | Does the controller allocate different recovery lengths? | selected.csv: block,node,w; trace.csv: block |
| F32 | Selection-probability distribution | Are rare sampled choices producing large inverse weights? | selected.csv: pi |
| F33 | Correction-coefficient raster | How do selected tasks modify predictions? | selected.csv: node,coefficient,origin or block |
| F34 | Node duty-cycle profile | Which residual directions are used most often? | selected.csv: block,node; trace.csv: block |
| F35 | Resident/replay mode composition | How does execution policy change over blocks? | selected.csv: block,node,mode; trace.csv: block |
| F36 | Memory-age distribution | Are old summaries actually retained? | selected.csv: age,mode |
| F37 | Recovery certificate audit | Do measured state errors stay below the claimed bound? | theory_checks.csv: state_error,state_bound,w |
| F38 | Recovery-length response | How tight is the exponential restoration bound? | theory_checks.csv: w,state_error,state_bound |
| F39 | Prediction sensitivity audit | Does restoration error propagate to outputs as bounded? | theory_checks.csv: coefficient_error,coefficient_bound,w |
| F40 | Paired temporal bootstrap gain | Is the observed gain stable to resampling time blocks? | predictions.npz: baseline; sufficiently long test stream |
| F41 | Worst-error event profile | Which failures dominate aggregate error? | predictions.npz |
| F42 | Configuration sensitivity | Does a conclusion survive different resource budgets? | metrics.json: varying config K or W, same task/model |
| F43 | Paired execution ablation | Which implemented execution changes alter performance for the same trained predictor? | metrics.json: ablation,seed,checkpoint_sha256,data_sha256 |
| F44 | Artifact evidence coverage | Which claimed experiments have auditable evidence? | metrics.json run directories |
| F45 | Train-validation MSE gap | Does supervised fitting generalize to the held-out validation period? | train_log.csv: train_mse,val_mse |
| F46 | Node mode-switch transitions | How often does structure actually split, close or change execution? | selected.csv: block,node,mode; trace.csv: block |
| F47 | One-step contraction audit | Do two initial states move closer under the same new input? | contraction_checks.csv: before_distance,after_distance,contraction_bound,node |
| F48 | Recovery-to-loss bound audit | Does the one-direction forecast-loss change fit the propagated bound? | theory_checks.csv: loss_difference,loss_bound,w |
| F49 | Uncorrectable common-direction floor | 固定零和修正无法消除多少共同方向误差？ | graph_zero_sum=true；predictions.npz: y_true,y_pred,baseline；全部起点零和检查通过 |
| F50 | Frozen-trajectory break-even regions | 已保存的自适应动作轨迹在哪些正价格下比全驻留或统一回放总费用更低？ | benchmark 的 adaptive/full_retain/uniform_16，同 checkpoint/数据/任务/种子/预测索引，完整费用账 |

## 输入协议与解释限制

- `metrics.json`：`dataset/model/seed/horizon/suite_role/mse/mae/resource_cost/config`；主结果 MSE 对照标准化但未经裁剪的标签。`config` 的 K、W、H、kappa 等标量用于敏感性图。方法、提前量、数据子集不同不能混作同一任务。上游方法 `resource_cost=null` 时只从费用图排除，并明确记录原因，不赋值为零。
- `predictions.npz`：至少 `y_true/y_pred`，二维 `[预测起点数,变量数]`；建议同时有 `baseline/persistence/origin/target_index`。这些主数组使用标准化尺度，`model_*` 是有界理论尺度，`raw_*` 是原单位。不合形状或非有限值是错误，不能静默删除来美化结果。
- `train_log.csv`：`step/epoch/train_loss/train_mse/val_mse/lr/grad_norm/seconds`。未到验证时刻的 `val_mse` 可以为空。训练目标含正则且按向量平方和时，F07 使用独立纵轴；F45 只比较相同坐标 MSE 口径。
- `trace.csv`：`origin/block/loss/active_nodes/resident_nodes/update_calls/replayed_steps/memory_bytes/controller_bytes/archive_bytes/wall_ms/controller_ms`。`memory_bytes` 是总数，控制器/档案可能已经包含在内，F26 不把它们再重复叠加。`wall_ms` 应包含控制器时间，否则 F27 比例不可解释。
- `selected.csv`：`block/node/mode/w/coefficient/pi/age`，有 `origin` 更好。应包含每个块全部被选节点；否则 F30/F34 的“不在表内”不能解释为未选择。空配置块要保留在 `trace.csv`，分母不能只统计非空块。
- `theory_checks.csv`：至少 `node/w/state_error/state_bound/coefficient_error/coefficient_bound`。必须来自真实冻结模型与同输入参考轨迹的计算，不能只画理论公式并将其标作实测恢复误差。
- `contraction_checks.csv`：`node/before_distance/after_distance/contraction_bound`；两份初态必须接受相同当前输入。F48 另需 `theory_checks.csv` 的 `loss_difference/loss_bound/w`，对应保持其他系数为全历史、只改变一个节点的损失检查。
- `reload_check.json`：载入验证报告，可含 `max_abs_diff/atol/rtol/passed/checkpoint_sha256`。F44 只检查文件是否存在，不把存在直接当验证通过。

图形用英文标签避免服务器缺少中文字体；配套文档是中文。PNG 用于浏览，PDF 保留文字和线条便于论文排版。长时间热图只减少显示的轴标签，不删除用于着色的数据。

## 哪些图不能用来宣称什么

1. F15 是点预测的分箱均值核对，不是概率预测校准或临床诊断准确率。
2. F21 的累计误差差值是实际对照差，不是系统定理中的最坏情形 regret 上界。
3. F23 用已实现的目标变化做事后诊断，不向在线模型提供未来变化强度。
4. F37-F39、F47-F48 是有限数值审计，既不能替代证明，也不能把浮点实验说成所有实数输入下的形式化认证。
5. F40 的时间块 bootstrap 固定了已训练模型；它不涵盖训练种子全部不确定性，任意非平稳序列上没有自动的覆盖保证。
6. F42 的观测范围带是样本最小/最大范围，不是置信区间；程序匹配已记录的其他执行/容量参数，仍应检查未记录混杂因素。F43 只解释同种子、同 checkpoint 哈希、同数据哈希的执行消融；不同训练骨干不能冒充这一配对。
7. F44 是审计材料覆盖图，不是精度或资源优势图，不应计入“50 个性能提升证据”。超过 32 个运行时按角色与方法显示文件可用比例，逐运行的完整存在性记录留在 manifest 的 `evidence_records`，不会因缩图而丢失清单。

## F49：共同方向的架构误差下界

`p` 为变量数，`t` 为预测起点，`Y_t` 为标准化但未裁剪的真实目标，`b_t` 为已经发出的参考预测，`ŷ_t` 为最终预测。令修正 `r_t = ŷ_t - b_t`，共同残差 `μ_t = mean(Y_t - b_t)`，其中 `mean` 只对变量维求平均。固定零和方向意味着 `sum(r_t)=0`。因此误差向量的平均值必为 `-μ_t`。

令 `1_p` 表示全部坐标为一的长度 `p` 向量，`v_t = ŷ_t - Y_t + μ_t 1_p` 是去掉共同均值后的误差，故它与 `1_p` 正交。每起点的坐标均方误差满足：

\[
\mathrm{MSE}_t=\frac1p\|\hat y_t-Y_t\|_2^2
=\mu_t^2+\frac1p\|v_t\|_2^2\ge\mu_t^2.
\]

程序逐起点验证保存预测的修正和接近零，并检查 MSE 没有在数值容差外低于该下界。上图显示实际 MSE 与下界；下图显示 `累计 μ_t² / 累计 MSE_t`，分母为零时不定义。所有起点都参与验证；过长轨迹仅按固定步长减少绘制点数，不挑低误差片段。

只选择明确记录 `graph_zero_sum=true` 的运行。包含共同均值方向的完整基不满足本图前提，应跳过或使用保留的原对比基运行；不适用不等于该模型失败。候选新版本只有完成实际训练、验证选择和测试之后，才能出现于正式结果。

这是**固定参考预测与零和修正架构**的表达限制，不是数据噪声的不可约下界，也不是预测成功保证。允许修改共同均值方向的其他架构不受同一个限制。界不要求标签被裁剪，但它不能代替其他有界系统定理的假设。有限浮点核对不是区间算术认证。

这里的共同均值是训练标准化坐标中的平均，不等于不同原单位变量的物理平均值；这一区别在混合金融、气象或生理变量时尤其需要保留。

## F50：固定已实现轨迹的费用盈亏区域

这里比较首个按数据集、提前量、种子排序的主比较任务；不根据测试误差换一个更有利任务。必须同时找到同 checkpoint、同数据、同任务、同种子和相同预测/标签时间索引的 `adaptive`、`full_retain`、`uniform_16`。缺少配对证据就跳过，账本不一致则报错。

对任意一个已完成运行，`L` 是保存预测的有界模型尺度总平方误差，`M` 是数值载荷的累计“8 字节字 × 预测/等待时间”，`C` 是声明的累计标量工作代理。程序使用：

\[
M=\sum_t\frac{\texttt{memory\_bytes}_t}{8}
+\texttt{cleanup\_retained\_payload\_word\_steps},\qquad
C=\texttt{total\_operation\_units}.
\]

总工作数包含已声明的初始化与尾部清算。程序重新核验实际 `model_sse_sum` 与保存预测相符，并检查原 `resource_cost = λ_M M + λ_C C`。`λ_M` 和 `λ_C` 分别是每字时间和每运算代理的非负价格，三个配对运行的原价格必须相同。

令 `ΔL`、`ΔM`、`ΔC` 分别为自适应运行减比较运行的这三项差值。对于固定的两条已经发生的轨迹，正价格平面上，自适应总目标更低的精确代数条件是：

\[
\Delta L+\lambda_M\Delta M+\lambda_C\Delta C<0.
\]

两幅面板分别与全驻留、统一 16 步回放比较，标出盈亏区域、可能存在的等价边界和原价格位置。价格显示范围预先定为以原正价格为中心的上下各三数量级；原价格为零时，仅为显示采用固定正锚点 `10^-6`（存储）或 `10^-8`（工作），不按得分挑范围。数值差值与账本核验误差保存在 manifest。

**它只重新定价已实现的动作轨迹。** 新价格通常会改变控制器选出的节点、模式和回放长度，因此该图不是在新价格下重新训练或重新运行策略的实验，也不是所有轨迹或期望成本上的普遍优越性证明。磁盘 I/O 的未定价成本、物理 RAM、GPU FLOPs 和墙钟不能被偷换成这里的数值代理。

每个绘图函数解决不同的诊断问题；图数不能代替实验质量。正式论文应选择少数最能解释结论的主图，其余作为补充材料，保留失败案例和完整源数据。
