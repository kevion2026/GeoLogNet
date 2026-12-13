---
name: 复现失败 / Reproduction failure
about: 文档中的命令跑不通，或跑出的数字与文档不一致 / A documented command fails, or its numbers disagree with the report
labels: needs-reproduction
---

<!--
中文：请先运行 `python -m unittest discover -s tests -t .`，确认套件本身是绿的。
English: please run `python -m unittest discover -s tests -t .` first and confirm the suite itself is green.
-->

**涉及哪份文档 / Which report**

<!-- 例如 docs/algebra-gln-numeric-20261213.md 的"复现"小节 -->

**完整命令 / Exact command**

```bash

```

**期望结果 / Expected**

<!-- 文档中写明的数字 -->

**实际结果 / Actual**

<!-- 原样粘贴输出，不要手工改写数字 -->

**环境 / Environment**

- OS:
- `python --version`:
- `torch.__version__`:
- 设备 / device: CPU / GPU

**`train_acc`（若与准确率有关，必填）/ train_acc (required for accuracy reports)**

<!-- 没有这个字段就无法判断是否收敛；本项目的结论一律要求收敛后再比 -->
