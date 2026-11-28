# 实验结果入口

第一阶段的预定真实数据实验已完成。结果只支持局部预测优势与有条件的误差／资源交换，**尚不支持 SOTA 或普遍优于全保留**。随后提出的改进将独立命名、保留本阶段全部结果，并以训练／验证信息选模。

- [第一阶段结果解释](reports/PHASE1_INTERPRETATION.md)：主要成绩、机制贡献、费用收益与失败情形。
- [完整主表](reports/RESULTS.md)：326 项主基准，含逐运行实际输入和选模协议；不是等输入、等总训练预算比较。
- [费用配对报告](reports/execution_costs/EXECUTION_COSTS.md)：相同检查点、数据、价格下的误差与资源比较。
- [Weather 清洗对照](reports/weather_cleaning/WEATHER_CLEANING.md)：原单位逐变量比较，不混用新旧标准化尺度。
- [CPU／GPU 实测](reports/TRAINING_DEVICE_RESULTS.md)：固定配置、串行重复，不混用并行训练日志。
- [离线图册](figures/gallery.html)：50 类图，各有 PNG、PDF 与证据记录；需本地实验产物。
- [范围完成核验](reports/protocol_completion.json) 与 [软件检查](reports/software_validation.json)。

主版本覆盖 ETTh1、ExchangeRate、ILI、Weather_clean、ECB_FX8，共四类应用领域。376 项测试运行包括326主基准、15敏感性、35消融；另保留38项旧Weather记录，共414项。保留194份完整训练产物，其中163份属于主版本，含31份清洗Weather训练。运行数量不是独立统计样本数。

五个实际训练的外部监督基线为 DLinear、PatchTST、iTransformer、TSMixer、TimeMixer；另有官方 Chronos-2 两种明确区分输入的零样本协议。TimesNet目前只有适配器，没有本轮正式成绩；AURA、PADRE没有被冒充成已执行的基线。

Weather 训练段的81个 `-9999` 在独立 `weather_clean` 版本中按缺失值处理：输入只用过去值填充，标签与训练尺度估计排除这些位置。原文件、时间行及旧结果保留。所有正式评估使用保存后的检查点重新加载，原始日志与逐点预测保存在 `results/`。

新增改进不得覆盖本阶段测试记录。现有测试成绩已被查看，因此针对这些任务的后续研发属于探索；新的确认任务需要提前冻结候选、预算、验证选择及测试发布规则。
