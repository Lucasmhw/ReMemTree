# 同 checkpoint 的执行费用配对报告

展示排除：['weather']；38 个运行目录，含 33 个仍已核验的 benchmark。理由：User-requested -9999 missing-value correction; original Weather retained only as audit evidence, replaced by weather_clean in primary results.
原数据与指标不修改；完整排除路径和哈希保留在 execution_cost_report.json。

本报告只读取并核验已完成的 benchmark 预测，不重跑控制器、不调参，也不重新选择有利价格。
总目标 = 有界模型尺度累计平方误差 + 存储字时账单 + 声明工作量账单。
存储按 sum(trace.memory_bytes/8) 加反馈尾部载荷计；工作量取含初始化/收尾的 total_operation_units。逐文件核验 resource_cost = λM×存储字时 + λC×工作量。
这些是数值载荷与标量工作代理，不是完整硬件 RAM、真实 FLOPs、能耗或美元；未定价磁盘 I/O、Python/框架开销仍按运行 caveat 解释。
预先要求的完整种子集合：[20261127, 20261128, 20261129]。均值只在两侧恰好拥有完整集合、每个配对有效且目标/clip/计费定义一致时计算；缺失不能通过种子交集平均绕过。
模型分别按原始与 FullBasis 名称配对，不能跨基或跨 clip 混合。E/eta 等控制参数是被比较的执行策略，允许不同，具体配置保留在逐配对 CSV。G 是审计归一化常量，另列而不冒充计费单位。
比值是各种子 model/reference 的算术均值，不是先合并全体账单再求比；小于 1 表示该已实现轨迹在当前声明价格下总目标更低。零分母比值留空，负的差值表示模型一侧更低。
三个种子的标准差不等于 95% 置信区间；本报告没有显著性保证。缺失或冲突原因全部保留在 JSON 和逐配对 CSV。

| 数据 / D | 模型 | 参考 | 完整种子 | clip | 平均有界损失差 | 平均存储账单差 | 平均工作账单差 | 平均资源比 | 平均总目标比 | 状态 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ecb_fx8 / 4 | FullBasis/adaptive | FullBasis/full_retain | 3 | 6 | 0.313236 | 2.69176 | 1.7477 | 1.15738 | 1.0731 | 完整配对 |
| ecb_fx8 / 4 | FullBasis/adaptive | FullBasis/uniform_4 | 3 | 6 | 0.27237 | 3.36914 | -2.03507 | 1.0426 | 1.02357 | 完整配对 |
| ecb_fx8 / 4 | FullBasis/adaptive | FullBasis/uniform_16 | 3 | 6 | 0.312738 | 3.08885 | -17.0834 | 0.699957 | 0.836048 | 完整配对 |
| ecb_fx8 / 4 | FullBasis/adaptive_tuned | FullBasis/full_retain | 3 | 6 | 0.31058 | 1.78634 | 1.71098 | 1.12398 | 1.05857 | 完整配对 |
| ecb_fx8 / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_4 | 3 | 6 | 0.269714 | 2.46373 | -2.07179 | 1.01252 | 1.00971 | 完整配对 |
| ecb_fx8 / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_16 | 3 | 6 | 0.310082 | 2.18343 | -17.1202 | 0.679758 | 0.824726 | 完整配对 |
| ecb_fx8 / 4 | adaptive | full_retain | 3 | 3 | 421.501 | 1.5971 | 0.386806 | 1.21528 | 9.37781 | 完整配对 |
| ecb_fx8 / 4 | adaptive | uniform_4 | 3 | 3 | -209.827 | 1.90625 | -0.535178 | 1.1395 | 0.672626 | 完整配对 |
| ecb_fx8 / 4 | adaptive | uniform_16 | 3 | 3 | 420.567 | 1.75785 | -4.20295 | 0.820799 | 8.4499 | 完整配对 |
| ecb_fx8 / 4 | adaptive_tuned | full_retain | 3 | 3 | 383.172 | 1.64776 | 0.477533 | 1.23062 | 8.71077 | 完整配对 |
| ecb_fx8 / 4 | adaptive_tuned | uniform_4 | 3 | 3 | -248.156 | 1.95691 | -0.444451 | 1.15389 | 0.681273 | 完整配对 |
| ecb_fx8 / 4 | adaptive_tuned | uniform_16 | 3 | 3 | 382.237 | 1.80852 | -4.11223 | 0.831162 | 7.86056 | 完整配对 |
| etth1 / 1 | adaptive | full_retain | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 1 | adaptive | uniform_4 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 1 | adaptive | uniform_16 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 1 | adaptive_tuned | full_retain | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| etth1 / 1 | adaptive_tuned | uniform_4 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| etth1 / 1 | adaptive_tuned | uniform_16 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| etth1 / 4 | FullBasis/adaptive | FullBasis/full_retain | 3 | 6 | 0.63855 | 6.59069 | 1.4963 | 1.17146 | 1.00803 | 完整配对 |
| etth1 / 4 | FullBasis/adaptive | FullBasis/uniform_4 | 3 | 6 | 0.639615 | 7.29017 | -1.21487 | 1.12354 | 1.00617 | 完整配对 |
| etth1 / 4 | FullBasis/adaptive | FullBasis/uniform_16 | 3 | 6 | 0.641132 | 6.58025 | -12.0362 | 0.910131 | 0.995624 | 完整配对 |
| etth1 / 4 | FullBasis/adaptive_tuned | FullBasis/full_retain | 3 | 6 | 0.622727 | 4.58468 | 1.45845 | 1.12812 | 1.00614 | 完整配对 |
| etth1 / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_4 | 3 | 6 | 0.623791 | 5.28416 | -1.25272 | 1.08198 | 1.00428 | 完整配对 |
| etth1 / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_16 | 3 | 6 | 0.625308 | 4.57424 | -12.074 | 0.876465 | 0.993751 | 完整配对 |
| etth1 / 4 | adaptive | full_retain | 3 | 3 | 2275.13 | 3.72031 | 1.31069 | 1.24776 | 2.82694 | 完整配对 |
| etth1 / 4 | adaptive | uniform_4 | 3 | 3 | -266.584 | 4.37803 | -0.692636 | 1.17021 | 0.9324 | 完整配对 |
| etth1 / 4 | adaptive | uniform_16 | 3 | 3 | 2265.82 | 4.00219 | -8.68867 | 0.843908 | 2.7777 | 完整配对 |
| etth1 / 4 | adaptive_tuned | full_retain | 3 | 3 | 2250.48 | 3.73581 | 1.38189 | 1.25203 | 2.80669 | 完整配对 |
| etth1 / 4 | adaptive_tuned | uniform_4 | 3 | 3 | -291.23 | 4.39353 | -0.621435 | 1.17422 | 0.92231 | 完整配对 |
| etth1 / 4 | adaptive_tuned | uniform_16 | 3 | 3 | 2241.18 | 4.01769 | -8.61747 | 0.846796 | 2.75775 | 完整配对 |
| etth1 / 12 | adaptive | full_retain | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 12 | adaptive | uniform_4 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 12 | adaptive | uniform_16 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model/reference |
| etth1 / 12 | adaptive_tuned | full_retain | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| etth1 / 12 | adaptive_tuned | uniform_4 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| etth1 / 12 | adaptive_tuned | uniform_16 | 不完整 | — | — | — | — | — | — | available seed sets differ from the full explicitly expected set; missing model; missing model/reference |
| exchange_rate / 4 | FullBasis/adaptive | FullBasis/full_retain | 3 | 6 | 0.140299 | 3.19395 | 0.590846 | 1.15886 | 1.0607 | 完整配对 |
| exchange_rate / 4 | FullBasis/adaptive | FullBasis/uniform_4 | 3 | 6 | 0.0919117 | 3.55276 | -0.756165 | 1.11271 | 1.04396 | 完整配对 |
| exchange_rate / 4 | FullBasis/adaptive | FullBasis/uniform_16 | 3 | 6 | 0.139222 | 3.24391 | -6.11748 | 0.905732 | 0.961672 | 完整配对 |
| exchange_rate / 4 | FullBasis/adaptive_tuned | FullBasis/full_retain | 3 | 6 | 0.146349 | 2.1966 | 0.577031 | 1.11642 | 1.04516 | 完整配对 |
| exchange_rate / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_4 | 3 | 6 | 0.0979616 | 2.55542 | -0.76998 | 1.07196 | 1.02866 | 完整配对 |
| exchange_rate / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_16 | 3 | 6 | 0.145272 | 2.24656 | -6.1313 | 0.872561 | 0.947582 | 完整配对 |
| exchange_rate / 4 | adaptive | full_retain | 3 | 3 | 522.671 | 1.75424 | 0.403128 | 1.21246 | 8.38639 | 完整配对 |
| exchange_rate / 4 | adaptive | uniform_4 | 3 | 3 | -298.478 | 2.09489 | -0.612936 | 1.13684 | 0.668731 | 完整配对 |
| exchange_rate / 4 | adaptive | uniform_16 | 3 | 3 | 519.488 | 1.93138 | -4.65703 | 0.818741 | 7.39796 | 完整配对 |
| exchange_rate / 4 | adaptive_tuned | full_retain | 3 | 3 | 473.472 | 1.80981 | 0.512494 | 1.2287 | 8.12438 | 完整配对 |
| exchange_rate / 4 | adaptive_tuned | uniform_4 | 3 | 3 | -347.678 | 2.15046 | -0.50357 | 1.15207 | 0.680307 | 完整配对 |
| exchange_rate / 4 | adaptive_tuned | uniform_16 | 3 | 3 | 470.288 | 1.98694 | -4.54767 | 0.829709 | 7.19527 | 完整配对 |
| illness / 4 | FullBasis/adaptive | FullBasis/full_retain | 3 | 3 | 0.0903626 | 0.358075 | 0.0431192 | 1.35641 | 1.005 | 完整配对 |
| illness / 4 | FullBasis/adaptive | FullBasis/uniform_4 | 3 | 3 | 0.0201597 | 0.400825 | -0.0832168 | 1.26265 | 1.00343 | 完整配对 |
| illness / 4 | FullBasis/adaptive | FullBasis/uniform_16 | 3 | 3 | 0.08961 | 0.380305 | -0.568401 | 0.890321 | 0.999002 | 完整配对 |
| illness / 4 | FullBasis/adaptive_tuned | FullBasis/full_retain | 3 | 3 | 0.0903626 | 0.246331 | 0.0428504 | 1.2569 | 1.00386 | 完整配对 |
| illness / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_4 | 3 | 3 | 0.0201597 | 0.289081 | -0.0834857 | 1.17002 | 1.00229 | 完整配对 |
| illness / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_16 | 3 | 3 | 0.08961 | 0.268561 | -0.56867 | 0.825005 | 0.99787 | 完整配对 |
| illness / 4 | adaptive | full_retain | 3 | 3 | 55.2465 | 0.20757 | 0.0347319 | 1.21835 | 1.41398 | 完整配对 |
| illness / 4 | adaptive | uniform_4 | 3 | 3 | -61.1672 | 0.24348 | -0.0735561 | 1.14375 | 0.80748 | 完整配对 |
| illness / 4 | adaptive | uniform_16 | 3 | 3 | 55.467 | 0.22296 | -0.489428 | 0.835359 | 1.41131 | 完整配对 |
| illness / 4 | adaptive_tuned | full_retain | 3 | 3 | 88.2953 | 0.223786 | 0.058016 | 1.25394 | 1.64226 | 完整配对 |
| illness / 4 | adaptive_tuned | uniform_4 | 3 | 3 | -28.1184 | 0.259696 | -0.050272 | 1.17716 | 0.885145 | 完整配对 |
| illness / 4 | adaptive_tuned | uniform_16 | 3 | 3 | 88.5157 | 0.239176 | -0.466144 | 0.859765 | 1.64052 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive | FullBasis/full_retain | 3 | 6 | 0.930854 | 47.3376 | -0.68941 | 1.07909 | 1.03398 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive | FullBasis/uniform_4 | 3 | 6 | 0.82868 | 54.7655 | -25.3238 | 1.0485 | 1.02135 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive | FullBasis/uniform_16 | 3 | 6 | 0.929893 | 52.6162 | -123.791 | 0.899423 | 0.953726 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive_tuned | FullBasis/full_retain | 3 | 6 | 0.923794 | 29.4597 | -0.770532 | 1.04864 | 1.02115 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_4 | 3 | 6 | 0.82162 | 36.8876 | -25.4049 | 1.01892 | 1.00868 | 完整配对 |
| weather_clean / 4 | FullBasis/adaptive_tuned | FullBasis/uniform_16 | 3 | 6 | 0.922833 | 34.7383 | -123.872 | 0.874045 | 0.941891 | 完整配对 |
| weather_clean / 4 | adaptive | full_retain | 3 | 3 | 2279.28 | 26.925 | -0.118463 | 1.10612 | 2.98091 | 完整配对 |
| weather_clean / 4 | adaptive | uniform_4 | 3 | 3 | -13986 | 34.2265 | -20.3437 | 1.05228 | 0.275453 | 完整配对 |
| weather_clean / 4 | adaptive | uniform_16 | 3 | 3 | 2254.74 | 33.0886 | -101.187 | 0.804045 | 2.70609 | 完整配对 |
| weather_clean / 4 | adaptive_tuned | full_retain | 3 | 3 | 2330.05 | 26.8788 | -0.288311 | 1.10526 | 3.01176 | 完整配对 |
| weather_clean / 4 | adaptive_tuned | uniform_4 | 3 | 3 | -13935.2 | 34.1803 | -20.5136 | 1.05147 | 0.276738 | 完整配对 |
| weather_clean / 4 | adaptive_tuned | uniform_16 | 3 | 3 | 2305.51 | 33.0424 | -101.357 | 0.803424 | 2.7333 | 完整配对 |

逐配对数据：`execution_cost_pairs.csv`；完整核验与缺失原因：`execution_cost_report.json`。
