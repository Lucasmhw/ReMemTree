# 下载服务器结果后的只读路径映射

服务器工件可能保存绝对 Linux 路径，例如 `/root/autodl-tmp/ReMemTree/results/.../checkpoint.pt`。将完整结果下载到 Windows 后，该来源路径应保留，不能直接改写 `metrics.json`、checkpoint描述或重载记录，否则原有文件哈希和来源证据会改变。

`verify_artifacts.py` 支持显式、可选的路径前缀映射。它只改变审计时从哪里读取 checkpoint 和源 CSV；不会改写原工件。checkpoint SHA256、源CSV SHA256、原始测试标签、日期、预测指标和独立重载证据仍按原规则验证。新审计报告记录原路径、实际读取路径、采用的映射前缀。

## Windows 推荐方式

在本地创建 `artifact-path-map.json`，将下面的目标目录换成实际下载位置。JSON 中使用 `/` 可避免反斜杠转义。

```json
{
  "/root/autodl-tmp/ReMemTree": "C:/Users/homa0245/Documents/Research/ReMemTree",
  "data": "C:/Users/homa0245/Documents/Research/ReMemTree/data"
}
```

第一个映射处理绝对服务器路径；第二个处理元数据中记录为相对 `data` 的数据目录。若在完整本地仓库根目录运行、相对数据路径本来就正确，第二个映射可以省略。

```powershell
python scripts/verify_artifacts.py --results results --path-map-file artifact-path-map.json
```

为了让原有汇总脚本自然继承同一映射，可设置当前终端的环境变量：

```powershell
$env:REMEMTREE_ARTIFACT_PATH_MAP = Get-Content -LiteralPath artifact-path-map.json -Raw
python scripts/verify_artifacts.py --results results
python scripts/summarize_results.py --results results --output reports/copied_audit
Remove-Item Env:REMEMTREE_ARTIFACT_PATH_MAP
```

这些命令只新增通常的审计/汇总报告，不重写被审计的原始JSON、模型、CSV或预测文件。不要把 `data/` 漏掉：启用任何非空映射后，源CSV必须真实存在，且必须通过哈希与标签核对。数据缺失会直接报错，不降级为“仅验证预测文件”。

Linux 也可使用该环境变量，例如 `export REMEMTREE_ARTIFACT_PATH_MAP='{"/old/repo":"/new/repo"}'`。CLI还支持 `--path-map` 直接接收JSON；`--path-map-file` 更不容易受到终端引号规则影响。两项CLI选项互斥，显式CLI映射优先于环境变量。

## 精确匹配规则

- 按完整路径组件匹配：`/server/repo` 不匹配 `/server/repository`。
- 有多个匹配前缀时采用最长的一个，例如可单独把 `/server/repo/data` 指向另一个数据盘。
- Linux绝对路径按POSIX语法解析，Windows运行审计时也不会先将它误当作当前盘根目录。
- Windows盘符/UNC绝对来源路径按Windows语法处理，前缀比较不区分大小写；POSIX绝对路径区分大小写。相对来源前缀区分大小写，支持 `/` 和 `\` 分隔符。
- 目标必须是审计机器上的绝对路径。不搜索basename，不自动扫描其他模型目录，不猜测旧工作目录。
- 拒绝重复或歧义前缀、父目录跳转，以及通过符号链接逃出显式目标前缀的路径。如果数据或权重位于外部目录，请为它添加更具体的显式映射。
- 原JSON中的配置和来源字符串仍按原值核对，映射不会把不同任务或不同checkpoint伪装成同一任务。

未设置映射时行为保持不变：不存在的checkpoint仍报错；缺少源CSV的旧审计会明确记录 `source_targets_verified=false`。设置映射后会加强源CSV存在性要求。环境变量为空或显式空JSON对象 `{}` 表示不启用映射。

Python调用也可传入 `verify_evaluation(..., path_map={"/old/root": "/new/root"})`。不传 `path_map` 时自动读取环境变量，因此 `summarize_results.py` 无须改动。报告中的 `path_resolution` 保存迁移读取位置；`metrics_sha256` 始终是原始指标文件的哈希。

这是审计工具的迁移支持，不是继续训练或重新运行原服务器任务的路径重写器。执行器、训练配置、协议选择和原始记录都不随映射改变。
