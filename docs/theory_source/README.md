# 原中文模型手册源码

此目录保存原 `work/pdf_manual` 中 14 个 `.tex` 文件的逐字节副本，包括主文件与第 0—12 章。没有修改定理、证明、符号或原文结论。`SOURCE_MANIFEST.json` 保存每份原文件的 SHA256，供检查来源一致性；编译缓存、日志、旧 PDF 和质检图片未复制。

原始手册是研究规范与推导材料，保留它不表示当前 Python 实现已获得精确实数定理的计算机认证。实现对应关系、费用口径和已知边界见 [MODEL_IMPLEMENTATION.md](../MODEL_IMPLEMENTATION.md)。

`main.tex` 使用 XeLaTeX、`ctexbook`、TikZ 与明确指定的 Windows 字体（SimSun、Microsoft YaHei、Times New Roman、Arial、Consolas）。原配置可以在相应字体已安装的环境编译；服务器没有这些字体时不能直接假定能编译。为保持来源可核对，本目录没有修改字体配置。若需跨平台排版，应在另一个构建副本修改样式，并保留原数学章节与修改记录。

源章节中的文献与原创性论述是当时研究文本，具体的已执行实验和当前实现身份以本仓库的结果与文档为准。不得把文献讨论表转换为没有运行过的性能结果。
