# 让反复传播路由到 AND/OR 混合逻辑

日期：2026-12-12。实现：`geolognet/mixed_logic.py`（模型与适配器）、`tools/train_mixed_logic.py`（分阶段训练）、`tools/eval_mixed_logic.py`（难度外推评测）、`tools/infer_mixed_logic.py`（逐例推理）。执行框架 `RecurrentPropagationFramework` 未修改：新增的是第二个领域适配器。

本轮只回答一个问题：把合取/析取规则接进共享循环执行器后，地址路由器能否稳定选到“当前已知集合能点燃的那条规则”。这是 26 个符号上的合成 Horn 规则域，不涉及自然语言、量词、否定或通用数学推理。

## 上一轮混合规则停在 50% 的原因

[四类逻辑压力测试](strong-logic-transformer-20261209.md) 的三个种子宏平均 50.46%，等于平衡常数基线；完整词表准确率与二元标签准确率相同，说明失败不是输出格式。[路由诊断](measurements/strong-logic-routing-diagnosis-20261212.json)显示最终查询处三次读取都指向题面末尾变量，直接读取标注前提源的召回率为 0。失败是四个约束同时成立的结果：

| 环节 | 上一轮做法 | 为什么学不动 |
| --- | --- | --- |
| 工作区状态 | `(主体, 关系, 客体)` 三元组 | `A&B>C` 需要的是“A 与 B 是否都已在手”，即整个已知集合；单一关系槽无法表达，也无法前向链 |
| 前提表示 | token 级原文节点 | 一条规则的条件、方向、结论要从循环压缩状态还原；读到符号不等于读到规则 |
| 路由输入 | 子树只存变量出现次数 | `A&B>C` 与 `C>A&B` 的描述完全相同，子树无法按“能产出什么”区分，路由器没有可跟随的梯度方向 |
| 训练信号 | 答案交叉熵 + 全动作扁平平均，`policy_weight=0` | keep、近期读取等易动作压过查询处的远程定位；规则适用性没有独立监督 |

本轮把四项一起换掉，而不是加大宽度或数据量。

## 现在的结构

```mermaid
flowchart LR
    K[知识集状态 known + goal] --> R[地址 Transformer]
    D1[左子树角色描述子] --> R
    D2[右子树角色描述子] --> R
    R -->|唯一输出：整数地址| G[GLN Horn 核]
    K --> G
    N[完整前提节点 通道 + 结构元数据] --> G
    G -->|适用 + 结论符号| C[提交新状态]
    C --> K
    G -->|比较 / 拒绝连击 / 栈 / 轮数| X[四路控制头]
    X --> K
```

- **状态**：`Knowledge(known: frozenset, goal)`，单调增长，本身就是可哈希的 `state_key`。前向链完全跑在既有执行器上，回退、去重、预算记账沿用公共实现。
- **节点**：`LogicNode(kind, antecedents, consequent)`，`kind ∈ {ATOM, AND_RULE, OR_RULE}`。GLN 每轮读取一个完整节点：`[symbols, 4]` 通道（是否已知、前件一、前件二、后件）加 5 个纯结构元数据（原子上界、与、或、有一元、有二元）。
- **满意度是神经计算**：对每行特征做固定求和得到“已满足的前件数”，再由结构元数据在与/或之间选择阈值。推理路径里不存在 `all(a in known ... )`。
- **描述子按角色分列**：`[symbols, 3]` 依次是前件计数、后件计数、原子计数，因此“能产出 X 的子树”和“消费 X 的子树”不同。`router_roles=1` 把三列合成一列，只用于消融。
- **四个输出头**：`applicable`（该节点此刻能否点燃）、`consequent`（对每个符号打分，读出结论）、`compare`（目标是否已在集合中）、`propagation_control`（continue / proved / backtrack / not_proved）。控制头输入只有比较结果的 softmax 与 6 个可观察标志位（读取失败或重复状态、栈非空、栈深度、连续拒绝数、轮数比例、剩余索引比例）。

## 被测试固定的不变量

29 项测试（`tests/test_mixed_logic.py`）覆盖：

1. **路由器只见地址**。`select_address` 的签名不含 `goal/label/answer/query`；同一组前提把目标从 `C` 换成 `F`，路由器收到的特征张量逐元素相等。
2. **合取是学出来的**。测试里的 `ReferenceKernel` 是接线夹具，只用张量输入算规则语义，用来证明“谁能看见什么、谁被记账、什么会被提交”；真实 GLN 是否学到同样行为只由下面的训练数字回答。
3. **状态键含完整语义**。`state_key` 丢掉知识集或目标时，执行器的重复检测会合并不同逻辑状态，这是[框架文档](propagation-framework.md)警告的失败模式。
4. **判定必须自洽**。控制头宣布完成时，若目标不在模型自己提交的集合里，结果记为 `control_error`，既不算证明也不静默改成 `not_proved`。
5. **职责冻结可验证**。训练脚本在阶段 3 后逐参数断言 GLN 未被路由器训练改动，在阶段 4 后反向断言路由器与 GLN 主体未被控制头训练改动。
6. **预算与轨迹**。`descriptor_reads == 2 × route_actions`；`forced_addresses` 诊断路径下 `route_actions` 与 `descriptor_reads` 均为 0；暂停/续跑与一次跑完的状态、读取数、派生条目完全相等；快照分支互不影响；训练模式、跨模型会话、错误张量形状一律拒绝。

## 接口

```python
from geolognet import AND_RULE, ATOM, OR_RULE, LogicNode, MixedLogicConfig, MixedProofReasoner

def atom(s): return LogicNode(ATOM, (), s)
def rule(k, l, r, c): return LogicNode(k, (l, r), c)

model = MixedProofReasoner.from_pretrained('outputs/mixed-logic-20261212/seed-0')
nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2), atom(3), rule(OR_RULE, 2, 3, 4))
result = model.reason(nodes, 4)
print(result.status, sorted(result.knowledge.known), result.trace.reads)
```

逐轮执行与等式适配器同构：`start_reasoning` / `advance_reasoning(session, rounds=1)` / `session.fork()` / `run_reasoning`。`reason()` 是同一个执行器的完整运行封装，不另开推理专用路径。`prove(nodes, goal)` 只在真正完成证明时返回 `True`。

## 分阶段训练

1. GLN 四个头在固定的 80 道训练题上过拟合，六项指标（与/或可导出、适用、比较、结论、拒绝）全部 ≥98% 才继续。
2. GLN 在全训练池（180 题）上重训，门槛 ≥95%。
3. 冻结 GLN，只训练 707 参数的地址 Transformer：监督标签是“生产性前提优先”的读取顺序，两个子树都合法时只监督教师所选分支；死前提照样在顺序里，让拒绝可学。
4. 冻结路由器与 GLN 主体，只训练控制头。

离线最小不动点标注只在训练工具里，模型模块不导入它。`tools/infer_mixed_logic.py` 只解析形式化语法，不求解答案、不提供读取提示。

## 训练规模与复现

```powershell
../.venv/Scripts/python.exe -m tools.train_mixed_logic --seed 0 --problems 60 --held 80 --output outputs/mixed-logic-20261212 --measurements docs/measurements/mixed-logic-20261212-seed-0.json
../.venv/Scripts/python.exe -m tools.train_mixed_logic --seed 0 --problems 60 --held 80 --ablate-roles --output outputs/mixed-logic-roles-ablation-20261212 --measurements docs/measurements/mixed-logic-roles-ablation-20261212.json
```

每种子每家族 60 训练、80 留出（按题目内容 SHA-256 去重与分区，0 条重复）；GLN 18,121 参数、路由器 707 参数；AdamW 学习率 3e-3、batch 128、CPU 单进程约 45 秒完成全部四阶段。三种子与消融按上表命令重跑，逐行轨迹一致，可作为确定性检查。测量文件：[seed-0](measurements/mixed-logic-20261212-seed-0.json)、[seed-1](measurements/mixed-logic-20261212-seed-1.json)、[seed-2](measurements/mixed-logic-20261212-seed-2.json)、[角色消融](measurements/mixed-logic-roles-ablation-20261212.json)、[难度外推](measurements/mixed-logic-stress-20261212.json)。

## 留出结果（训练难度，每种子 240 题）

| 种子 | GLN 固定集门槛 | GLN 全池门槛 | 路由器 top-1 | 控制头 top-1 | 正例完成率 | 错误证明 | 显式 `not_proved` | 平均读取 | 平均路由动作 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.000 | 0.9994 | 0.9751 | 0.9961 | 120/120 | 0 | 90/120 | 4.55 | 11.76 |
| 1 | 1.000 | 0.9992 | 0.9676 | 0.9961 | 105/105 | 0 | 135/135 | 4.90 | 12.75 |
| 2 | 1.000 | 1.000 | 0.9760 | 0.9941 | 125/125 | 0 | 115/115 | 4.55 | 11.85 |

三个种子的 `strict_success`（正例完成 + 负例未被证明）与 `false_proof_rate` 分别为 1.000 与 0.000；按家族拆分后 AND/OR/混合三类仍是 1.000/0.000。`clean_success`（负例必须给出显式 `not_proved`）种子 0 为 0.875，种子 1、2 为 1.000——种子 0 有 30 个负例是耗尽 128 轮预算才停下的，读取和路由预算都没用完（`exhausted_rounds=30`，`exhausted_reads=0`），属于控制头不停机而不是资源不足。

路由器 top-1 只有 0.97 左右，端到端却仍是满分：选错分支会浪费一次读取，但知识集单调、预算宽松（`max_reads=64`），错误选址不改变最终结论。把预算压到最短证明附近也测不出张力：`max_reads=8`（比需求多 1）时四个检查点仍全部完成且平均读取恰好 7.00，说明这 30 道题上没有发生浪费性选址。因此本域的训练难度还不足以区分 0.97 与 1.00 的选址精度；更长的链上失败也表现为完成判定不自洽或直接放弃，读取与路由预算都没用尽，选址精度的独立贡献仍未被单独量出。

整体平均 4.5 次读取（正负混合计数），按家族拆分：合取族 4.7–5.4，析取族 4.3–4.9，混合族 4.4–4.5。收紧读取预算可以量出真实需求：三跳串行合取链需要 `2n+1 = 7` 次读取（n+1 个原子加 n 条规则），把 `max_reads` 设为 4、5、6 时四个检查点一律 0 道完成、平均读取正好停在预算上（`budget_exhausted=30/30`），设为 8 时 30/30 全部完成、平均 7.00 次读取。析取链可以更少，因为单边即可点燃。

## 角色分离消融

`router_roles=1` 把前件/后件/原子三列压成一列，`A&B>C` 与 `C>A&B` 对路由器完全相同——这正是上一轮诊断出的“子树失明”。同一个种子、同一份数据重训后：

| 指标 | 角色分离（seed 0） | 角色合并（seed 0） |
| --- | ---: | ---: |
| 路由器 top-1 | 0.9751 | 0.9804 |
| 留出 `strict_success` | 1.000 | 1.000 |
| 留出错误证明 | 0 | 0 |
| 平均读取 / 路由动作 | 4.55 / 11.76 | 4.45 / 11.48 |
| 5 跳串行链正例完成率 | 1.000 | 1.000 |
| 7 跳串行链正例完成率 | 0.000 | 0.467 |

**这个消融没有产生预期的退化。** 在本域的难度上，角色分列并不是决定成败的那一项；7 跳上合并角色的检查点反而保留了更多正例（0.467 对 0.000），尽管两边的失败模式都是控制判定不自洽而非推导错误。因此不能把“上一轮失败主要因为描述子不含方向”当作结论。真正起作用的改动更可能是其余三项：完整前提节点（结构和角色以元数据进入 GLN，而不是从压缩 token 还原）、单调知识集状态（使前向链与“已满足前件数”可学）、以及按规则逐步监督 + 分阶段冻结（让 GLN 先学到 100% 的适用性与结论解码，路由器只需解决选址）。角色列可能仍然是有用的归纳偏置，只是当前实现还没有任何测量能把它单独区分出来。

## 难度外推

训练只见过 3–5 条规则、4–8 个前提、链接随机的题目。`tools/eval_mixed_logic.py` 用同一批生成题目（每组 60 题、30 正 30 反，标签由离线最小不动点复核）跑全部检查点，只改数据不改权重：

```powershell
../.venv/Scripts/python.exe -m tools.eval_mixed_logic --count 60 --output docs/measurements/mixed-logic-stress-20261212.json
```

表中三项依次为：正例完成率、`clean_success`（正例完成 + 负例显式 `not_proved`）、自相矛盾的完成判定数（宣布完成但目标不在自己的知识集里）。

| 分组 | seed-0 | seed-1 | seed-2 | 角色合并 | seed-0 平均读取 |
| --- | --- | --- | --- | --- | ---: |
| 训练难度 `base` | 1.00 / 0.80 / 0 | 1.00 / 1.00 / 0 | 1.00 / 1.00 / 0 | 1.00 / 0.80 / 0 | 6.67 |
| 5 跳串行链 | 1.00 / 1.00 / 0 | 0.00 / 0.15 / 51 | 0.50 / 0.75 / 0 | 1.00 / 1.00 / 0 | 10.63 |
| 7 跳串行链 | 0.00 / 0.20 / 48 | 0.00 / 0.00 / 60 | 0.10 / 0.55 / 0 | 0.47 / 0.43 / 34 | 14.00 |
| 4 组无关前提 | 1.00 / 1.00 / 0 | 1.00 / 0.75 / 15 | 1.00 / 1.00 / 0 | 1.00 / 1.00 / 0 | 12.52 |
| 纯析取链（5 跳） | 1.00 / 1.00 / 0 | 0.00 / 0.17 / 50 | 1.00 / 1.00 / 0 | 1.00 / 1.00 / 0 | 10.65 |
| 纯合取链（5 跳） | 1.00 / 1.00 / 0 | 0.00 / 0.17 / 50 | 0.00 / 0.50 / 0 | 1.00 / 1.00 / 0 | 10.67 |

四件事值得注意：

1. **干扰项不是瓶颈**。追加 4 组永远点不燃的前提后，四个检查点的正例完成率仍是 1.00，其中三个的 `clean_success` 也保持满分（seed-1 有 15 道完成判定不自洽）；读取数只从 6.67 涨到 12.5，说明路由器能绕过无用自己的前提。
2. **串行深度是主要失败轴**。5 跳起 seed-1 全线失守，7 跳时四个检查点没有一个保持满分。读取数（14.0）与路由动作（54.7）都还在预算内，失败发生在决策而不是资源。
3. **两种截然不同的失败模式**。seed-0、seed-1 与合并角色模型在长链上大量出现“目标不在自己集合里却宣布完成”，现在计为 `control_error`；seed-2 一次都没有，代价是长链上直接放弃（5 跳完成率 0.50，7 跳 0.10），它的 `clean_success` 几乎全靠负例正确停止撑起来。同一份代码、同一组超参，5 跳成绩从 0.00 到 1.00——种子间方差远大于本轮任何设计差异，说明当前训练量（每家族 60 题、约 45 秒）只够把训练分布拟合，不足以稳定学会长度泛化。
4. **`proved` 的可靠性来自一致性，而不是搜索能力**。要求完成判定与模型自己的知识集一致之后，训练难度留出集 720 题与压力集 1,440 次执行里的错误证明数全部为 0（`false_proof_rate=0.000`）。这不等于“不会误证”：它只意味着模型没有把规则在前提不足时点燃，而“该证的证不出来”（完备性）在 5 跳以上明显失败。

## 人工可核对例子

```powershell
../.venv/Scripts/python.exe -m tools.infer_mixed_logic outputs/mixed-logic-20261212/seed-0 --problem "A;B;A&B>C;?C:" --problem "A;A&B>C;?C:" --problem "A;A|B>C;?C:"
../.venv/Scripts/python.exe -m tools.infer_mixed_logic outputs/mixed-logic-20261212/seed-0 outputs/mixed-logic-20261212/seed-1 outputs/mixed-logic-20261212/seed-2 outputs/mixed-logic-roles-ablation-20261212/seed-0 --problem "A;B;A&B>C;?C:" --problem "A;A&B>C;?C:" --problem "A;A|B>C;?C:" --problem "A;B;A&B>C;C&D>E;?E:" --problem "A;B;A&B>C;C&D>E;E|F>G;?G:" --problem "I;S;N;M;E;K;C;I|S>Q;Q&N>V;V&M>P;P&E>Z;Z&K>F;F|C>U;U&O>D;?D:" --output docs/measurements/mixed-logic-probes-20261212.json
```

前五道题四个检查点判定一致，最后一道 7 跳题把长链缺陷暴露出来。逐题的读取数、拒绝数与派生来源见[示例 JSON](measurements/mixed-logic-probes-20261212.json)：

| 输入 | 判定 | 说明 |
| --- | --- | --- |
| `A; B; A&B>C; ?C:` | `proved` | 依次读 `A`、`B`、规则；AND 的派生条目记录 3 个来源 `[2, 3, 4]`（规则节点 + 两个父推导 ID） |
| `A; A&B>C; ?C:` | `not_proved` | 只知 `A`，合取不满足；该次读取被 GLN 拒绝，知识集停在 `A` |
| `A; A\|B>C; ?C:` | `proved` | 单边即可点燃析取，2 次读取、0 次拒绝、来源 `[1, 2]` |
| `A; B; A&B>C; C&D>E; ?E:` | `not_proved` | 推出 `C` 后 `D` 不在集合里，第二跳不点燃 |
| `A; B; A&B>C; C&D>E; E\|F>G; ?G:` | `not_proved` | 三跳链断在中间，5 次读取、2 次拒绝后干净停止 |
| 7 跳链，目标规则 `U&O>D` 的前件 `O` 无来源 | seed-0/2/合并：`not_proved`；seed-1：`control_error` | seed-1 读了 11 次、推出到 `U` 却宣布完成，正是[难度外推](#难度外推)一节的控制缺陷 |

## 已知边界

- **不是能力声明**。这套实验验证的是“混合规则可以被反复传播路由到”，范围限于 26 符号、二元 Horn 规则的合成域；不含否定、量词、不一致前提、通用命题逻辑或自然语言。
- **未训练字母没有测**。训练与留出共用全部 26 个符号，留出集只保证“新的题目实例”。结论不涉及重命名等变泛化，也不能外推到 `S..Z`。
- **长度外推不可靠**。见[难度外推](#难度外推)一节：5 跳串行链上 seed-1 的正例完成率为 0.00 而 seed-0 与合并角色模型为 1.00；7 跳时四个检查点全部退化，且伴随大量自相矛盾的完成判定（seed-1 有 60/60 道、seed-0 有 48/60）。当前训练长度分布是主因。（已由[控制修复实验](mixed-logic-control-20261212.md)解决：1–8 跳每桶 `clean_success` 1.000、自相矛盾的完成判定归零。）
- **规则形态受限**。每条规则恰好两个前件，`tools/infer_mixed_logic.py` 对 `C>D` 直接报 `invalid premise`；一元规则、三元合取、以及共享中间结论的分叉证明图尚未进入表示。
- **一次读取永久消耗前提**。执行器在 `infer` 之前从索引中移除地址，因此读到一条规则就用掉一次机会；路由器必须给出可用顺序，而不是反复试探同一节点。这是执行机制的既定约定，本轮未改。
- **`not_proved` 不是否定证书**，`budget_exhausted` 是第三种结局且被分开统计。负例“未被证明”不等于“证明为假”。
- **轨迹可审计但未被验证器复核**。`trace.derived` 为 AND 记录三个来源（规则节点 + 两个父推导），`tools/audit_invariants.py` 一类的事后核对尚未针对本模块运行。
- **成本口径**。每查询平均 11–13 次路由动作、22–26 次描述子读取、索引建树 `2N-1` 节点，全部计入预算；单例注意力对固定 26 个符号坐标计算，不对历史 token 全量打分。逐动作 Python 实现仍未优化。

## 下一步（按区分力排序）

> 2026-12-12 补记：第 1、2 条已在[混合逻辑控制修复](mixed-logic-control-20261212.md)里做完——控制标签改为真实执行轨迹上的 on-policy 重标，训练铺开成显式 1–8 跳串行链并按跳数分桶报告，三种子每桶 `clean_success` 1.000、`control_errors` 与 `budget_exhausted` 均为 0。本文 5–7 跳的数字保留为修复前的基线。第 3–5 条未动。

1. **先修控制头的停机与自洽性**：控制标签来自教师链访问到的状态，从不覆盖真实执行中长链上反复拒绝的死循环，因此 5–7 跳上出现 34–60 道“目标不在自己集合里却宣布完成”。改用在真实执行轨迹上重标标签（拒绝序列、无地址返回、重复状态）后训练，再看 `clean_success` 与这些 `control_error` 是否下降。
2. **把训练长度分布铺开**：显式生成 1–8 跳串行链，而不是靠随机链接偶然产生深链；同时报告按跳数分桶的成绩曲线，避免用“宏平均 1.0”掩盖外推失败。
3. **加未训练符号留出**：训练 `A..R`、测试 `S..Z`，把“新题目实例”与“新符号”分开报告。
4. **用紧预算制造区分度**：把 `max_reads` 设在最短证明所需读取数附近，比较角色分离与角色合并、完整节点与压缩表示、逐步监督与扁平动作损失。首轮这样做过但没有区分开——`max_reads=8` 时四个检查点同样 30/30，说明训练难度下的题目本身太容易，需要先在更深的链上重做。
5. **扩展规则形态**：一元规则、大于二元合取、以及共享中间结论的分叉证明图，检验多来源 `trace.origin` 是否真的够用。

## 验证状态

`tools.check_static` 对新增模块 `geolognet/mixed_logic.py`、三个工具与测试文件均报告 clean；`tools.check_library_contract` 输出 `{"exports": [], "readme": [], "signatures": []}` 一致；全库 `python -m unittest discover -s tests -t .` 为 306 项通过、1 项因无 CUDA 跳过，其中本模块 29 项。三种子、角色消融、难度外推与逐例推理按上面的命令串跑重生成过一遍（外加 `python -m tools.eval_mixed_logic --count 60` 与 `tools.infer_mixed_logic` 的四检查点批量调用），逐行训练日志与首轮完全一致，可作为确定性检查。本文所有数字来自上面列出的测量文件与训练日志，未做手工修饰。
