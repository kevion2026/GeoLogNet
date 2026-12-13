<!--
中文：请删除不适用的小节。涉及神经计算或执行语义的改动，必须回答"实验"一节的全部问题，否则评审会直接停在"缺证据"。
English: delete the sections that do not apply. If the change touches neural computation or execution semantics,
every question in the Experiments section must be answered; otherwise review stops at "missing evidence".
-->

## 变更内容 / What changes

<!-- 一句话说明改了什么、为什么 -->

## 关联 / Related

Closes #

## 是否改变默认行为 / Does it change default behaviour

- [ ] 默认路径逐位不变（新增开关的默认值保持旧行为）/ The default path is bit-identical (new switches default to the old behaviour)
- [ ] 已有检查点在缺少新字段时回落到默认值 / Existing checkpoints fall back to defaults when the new fields are absent
- [ ] 行为有变化，并已更新 README 与 CHANGELOG / Behaviour changes, and README plus CHANGELOG are updated

## 实验 / Experiments（架构改动必填 / required for architecture changes）

| 项目 / item | 回答 / answer |
|---|---|
| 除被考察开关外，两侧条件是否完全相同 / Are the arms identical except for the switch under test | |
| 种子数量 / Seeds run | |
| 两侧 `train_acc` / train_acc on both arms | |
| 留出均值与极差 / Held-out mean and range | |
| 差值是否小于种子极差 / Is the gap inside the seed range | |
| 参数量差 / Parameter delta | |
| 每步耗时与内存 / ms per step and memory | |

- [ ] 测量 JSON 已提交至 `docs/measurements/` / Measurement JSON committed under `docs/measurements/`
- [ ] `docs/README.md` 索引已登记 / Registered in the `docs/README.md` index
- [ ] 若差值在噪声内，报告中写"落在噪声内"而非增益 / Gaps inside noise are reported as such
- [ ] 若撤回旧结论，原报告保留数字并加 ⚠️ 更正块 / Withdrawn claims keep their figures with a ⚠️ correction block

## 检查 / Checks

```bash
python -m unittest discover -s tests -t .
python -m tools.check_static
python -m tools.check_library_contract
```

- [ ] 三条全部通过，输出已粘贴在下方 / All three pass; output pasted below

```text

```

## 影响已发表数字 / Effect on published figures

<!-- 若本改动使文档中某个数字不再成立，请指出是哪一份报告的哪一个数字，并说明处理方式 -->
