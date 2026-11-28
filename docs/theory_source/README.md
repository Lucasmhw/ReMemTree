# Original Chinese model-manual sources

This directory retains byte-for-byte copies of the 14 `.tex` files from the original `work/pdf_manual`, including the main file and chapters 0–12. Theorems, proofs, notation, and original conclusions have not been modified. `SOURCE_MANIFEST.json` records each original file's SHA256 for provenance checking. Compilation caches, logs, old PDFs, and quality-check images were not copied.

The original manual provides research specifications and derivations. Preserving it does not mean that the current Python implementation has computer-certified guarantees for exact real-arithmetic theorems. See [MODEL_IMPLEMENTATION.md](../MODEL_IMPLEMENTATION.md) for implementation mappings, accounting definitions, and known limitations.

`main.tex` uses XeLaTeX, `ctexbook`, TikZ, and explicitly named Windows fonts (SimSun, Microsoft YaHei, Times New Roman, Arial, Consolas). The original configuration can be compiled where those fonts are installed; compilation cannot be assumed on a server without them. Font settings were not changed so that source provenance remains checkable. For cross-platform typesetting, modify styles in a separate build copy while preserving the original mathematical chapters and a change record.

Literature and originality discussions in the source chapters reflect the research text at that time. Executed experiments and current implementation identities are governed by this repository's results and documentation. Literature-comparison tables must not be converted into performance results for methods that were never run.
