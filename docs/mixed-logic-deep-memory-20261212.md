# 混合逻辑的深度外推：分段续推与引理记忆

日期：2026-12-12，承接[控制头修复](mixed-logic-control-20261212.md)。那篇把 1–8 跳链做到了每桶 1.000，但 8 跳仍是**一次运行**的长度；本轮回答的是“能不能像 CoT 那样理论上无限深”——单次循环只吃任务的一段，下一次传播接着推进，中间结论靠记忆块承载。

一句话结论：**深度上限从符号表搬进了记忆块**。同一个 checkpoint（26 个符号、参数量 18,828 不变、未重训）在 `geolognet/mixed_memory.py` 下把 256 跳串行链（513 个不同符号）证到 `verified True`，耗时 1.26 秒，读取 544 次；把每段的推导预算从 8 降到 1，同一道 48 跳链仍然证出，代价从 6 段涨到 48 段——**深度是加进来的，不是网络在一次前向里长出来的**。默认配置的理论上限是 `capacity × segment_hops = 8192 × 8 = 65536` 跳，实践上限是时间与内存。

## 为什么加预算买不到深度

上一轮修完之后，`--max-reads`/`--max-rounds` 这类预算已经不再是瓶颈（1–8 跳每桶 `budget_exhausted = 0`）。真正的墙是符号表，实测三条：

| 尝试 | 结果 | 含义 |
| --- | --- | --- |
| 64 跳链原样喂给一次 `reason()`（129 个符号） | `ValueError: goal must be an in-range symbol` | 超表的题**连表达都不行**，不是证不出 |
| 把同一道题按 `symbol % 26` 折回字母表 | 10 跳 proved；12/14/16/20/24/30 跳全部 `not_proved` | 折叠会让不同跳共用字母，语义已被改写 |
| 结构上界 | 每段最多装 `⌊(26-1)/2⌋ = 12` 跳二元链 | 与实测吻合：预算 12 时网络已 `not_proved`，16 直接 `too_wide` |

`Knowledge.known` 只增不减、字母只有 26 个，这两条决定了单次前向链的天花板。所以本轮没有动权重，也没有把符号表扩到 128（那会让描述子与路由全部重训）。

## 做法：四步循环，把中间结论放进记忆

```
plan(goal, givens ∪ proven)      # 只看目标依赖的锥，已存的引理当作现成前提
  → batch ≤ segment_hops 条规则  # 本段要完成的推导，必须逐条可点燃
  → rebind 到字母 0..n-1         # 构造成 1–8 跳训练分布里的标准子题
  → model.reason(nodes, letter)  # 现成权重，一次普通执行
  → LemmaLedger.record(...)      # 结论 + 用到的规则 + 前提写进 HierarchicalMemory
  → 下一段把引理当公理读回来      # available = givens ∪ proven，循环直到目标在手里
```

与 CoT 的对应关系是结构性的：CoT 把一次推演摊到多个 token 上、靠上下文携带；这里把一次证明摊到多个执行段上、靠记忆块携带。两者的“无限”都是同一含义——**构造上不封顶，代价是线性的时间**。

`LemmaLedger` 直接复用项目的 `HierarchicalMemory`（`geolognet/memory.py`），没另起存储：每条引理写 6 个叶子 token（kind、两个前提、结论、规则号、段号）再 `commit()`，并追加一条 `lemma:X --proved_by--> "L&R>X"` 关系边。关系是版本化的——同名关系被 `end` 关闭而不是删除，因此 `justification(symbol, position)` 能回答“在第 p 步时这条结论是靠什么证的”。

### 接口契约

| 对象 | 关键字段 | 契约 |
| --- | --- | --- |
| `MixedMemoryConfig` | `segment_hops=8` | 每段要完成的推导数；训练分布是 1–8 跳，>10 实测失效 |
| | `max_depth=0` | 0 = 只受内存与时间限制；>0 时以引理数封顶 |
| | `capacity=8192` | 引理槽位，与 `HierarchicalMemory` 的淘汰阈值同源 |
| | `segment_letters=26` | 不得超过 checkpoint 的 `config.symbols`，否则构造时报错 |
| `DeepProof.status` | `proved` | 段全部成功 **且** `verify_certificate` 复算通过 |
| | `already_given` | 目标已在前提或记忆中，零段 |
| | `segment_failed` | 某段网络没证出，或证书复算被拒 |
| | `no_progress` | 依赖锥里有符号无人供应（报出具体符号） |
| | `too_wide` | 本段需要超过 `segment_letters` 个符号 |
| | `depth_limit` / `memory_full` | 撞到 `max_depth` / 内存写满 |
| `Lemma` | `symbol, kind, premises, rule_id, segment, position` | 一条引理 = 一个可复算的推理步骤 |
| `SegmentReport` | `depth, nodes, letters, reads, rounds, route_actions, backtracks, peak_stack, known` | 每段一次执行的完整记账 |

## 结果

### 深度扫描（`segment_hops=8`，每次全新记忆）

| 跳数 | 符号数 | 状态 | 证书复算 | 段数 | 读取 | 轮数 | 路由动作 | 秒 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 17 | proved | ✓ | 1 | 17 | 18 | 70 | 0.05 |
| 32 | 65 | proved | ✓ | 4 | 68 | 72 | 280 | 0.16 |
| 64 | 129 | proved | ✓ | 8 | 136 | 144 | 560 | 0.33 |
| 128 | 257 | proved | ✓ | 16 | 272 | 288 | 1120 | 0.63 |
| 256 | 513 | proved | ✓ | 32 | 544 | 576 | 2240 | 1.26 |

每 8 跳恒为 17 次读取、18 轮，正是训练时 8 跳链的形状；跳数翻倍，段数与成本同步翻倍——**没有出现超线性膨胀**。513 个符号是符号表容量的 ~20 倍。

### 每段预算扫描（同一道 48 跳链）

| `segment_hops` | 段数 | 读取 | 轮数 | 结果 |
| --- | --- | --- | --- | --- |
| 1 | 48 | 144 | 192 | proved ✓ |
| 2 | 24 | 120 | 144 | proved ✓ |
| 4 | 12 | 108 | 120 | proved ✓ |
| 6 | 8 | 104 | 112 | proved ✓ |
| 8 | 6 | 102 | 108 | proved ✓ |
| 9 | 6 | 102 | 108 | proved ✓ |
| 10 | 5 | 101 | 106 | proved ✓ |
| 12 | 1 | 12 | 14 | `segment_failed`（`not_proved`） |
| 16 | 0 | 0 | 0 | `too_wide`（33 符号 > 26） |

这张表同时给出了两条边界：**16 撞结构墙**（字母装不下），**12 撞学习墙**（网络证不出）。而 1–10 全部可通，说明续推机制对段长不敏感——`segment_hops=1` 时每段只是 3 节点的单元推理，仍能拼出 48 跳。选 8 的理由是成本最省且贴近训练分布。

### 记忆复用与摊销（`segment_hops=6`，同一块记忆连续加长）

| 目标在第 N 跳 | 本次段数 | 本次读取 | 记忆内引理 | 秒 |
| --- | --- | --- | --- | --- |
| 20 | 4 | 44 | 20 | 0.10 |
| 40 | 4 | 44 | 40 | 0.10 |
| 60 | 4 | 44 | 60 | 0.10 |
| 80 | 4 | 44 | 80 | 0.09 |
| 100 | 4 | 44 | 100 | 0.09 |
| 120 | 4 | 44 | 120 | 0.09 |
| 160 | 7 | 87 | 160 | 0.10 |
| 200 | 7 | 87 | 200 | 0.19 |

每多 20 跳固定 4 段 44 读，**边际成本与已有深度无关**——这正是“记忆承载”而不是“每次从头推”的证据；如果引理没被读回来，段数应当随总深度增长。

### 分叉与混合连接词

| 题族 | 规模 | 符号数 | 段数 | 读取 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 平衡 AND 树 | 深度 4 | 31 | 3 | 37 | proved ✓ |
| 平衡 AND 树 | 深度 5 | 63 | 6 | 75 | proved ✓ |
| 平衡 AND 树 | 深度 6 | 127 | 11 | 152 | proved ✓ |
| AND/OR 交替链 | 40 跳 | 81 | 7 | 87 | proved ✓ |
| 纯 OR 链 | 30 跳 | 61 | 4 | 64 | proved ✓ |

依赖锥不只是线性链：树状题里每段取 6 条同层规则，混合链里 `0&2>3`、`3|4>5` 交替出现，证书仍然逐条复算通过。

## 证书：`proved` 不再由模型自报

`verify_certificate(atoms, rules, lemmas, goal)` 是完全符号化的复算器，不看任何网络输出：逐条引理必须（1）`rule_id` 落在题面规则内，（2）`(kind, left, right, consequent)` 与该规则逐位一致，（3）记录时两个前提已在手；最后要求目标可由这条链推出。`DeepProof.proved` 定义为 `status == 'proved' and verified`。

| 负例 | 表现 |
| --- | --- |
| 改掉第 4 条引理的前提为 `(999, 998)` | 验证器拒绝（`False`），同证书原件通过（`True`） |
| 抽掉中间一条引理 | 验证器拒绝 |
| 把引理顺序倒过来 | 验证器拒绝（前提当时不在手） |
| 64 跳链在第 30 跳断链（引入符号 1000030） | `no_progress`，`failures` 直接点名 `symbols [1000030]`，`certified 0` |
| `max_depth=16` 跑 64 跳 | `depth_limit`，只留 16 条引理，`proved False` |
| `capacity=12` 跑 64 跳 | `memory_full`，已证的 12 条仍然有效 |

### ⚠️ 更正（2026-12-15）：引理的来源此前可以绕过网络

上面第（1）（2）（3）条检查的是"这些规则能不能推出目标"，而不是"网络有没有真的推出这些结论"。旧版
`DeepMixedProver.prove` 在每段成功后，对 `batch` 里**每一条**规则无条件按 `(kind, left, right, consequent)`
记一条引理；`commit_predicted=False`（默认）时这不构成问题——该模式下 `infer` 只有在 `derived == node.consequent`
时才提交，所以记下的规则必然是网络实际走过的那条。但 `commit_predicted=True` 的检查点让 GLN 自己命名结论、
从不读 `consequent` 字段，此时只要段末目标字母恰好落在 `report.known` 里，就会有一份"网络从没做过那两步推导"
的证书被签出来，而且 `verify_certificate` 会照常通过（它复算的是规则集，不是轨迹）。

现在引理只在轨迹支持时记录：每条计划的规则必须在 `trace.derived` 里出现一条 `sources[0]` 指向该规则节点、
`added` 含该规则结论字母的提交记录，否则整段判 `segment_failed`、不写任何引理，`failures` 点名缺了哪几条
（"without committing rules [...]"）。判定用节点地址而非符号集合，所以"结论字母对了、但它是从别的节点来的"
同样被拒。

对已发表数字的影响：`mixed-logic-depth-control-20261212/seed-0` 在 48/128/256 跳上改动前后逐项相同
（`proved=True`、`verified=True`、引理 48/128/256、段 6/16/32），因为该检查点是默认的
`commit_predicted=False`。新增 3 项测试钉住闸门，`tests/test_mixed_memory.py` 为 39 项。
| 模型自称 `proved` 但目标不在知识集 | 记为 `segment_failed`，不落引理 |

这补上了上一代文档的缺口：以前是“轨迹可审计，但没有验证器复核”，现在是“对外结论必须过复算器”。

## 本轮踩到并修掉的三个坑

1. **段内自证（会让数字虚高，务必警惕）**：第一版把“本段内部的符号集合”当成已有前提传给重绑定器，于是每段拿到了自己的结论作为 atom——8 跳段的节点数从应有的 17 变成 25，模型几乎白送。修成只传 `givens ∪ proven` 后，节点数回到 `2×depth+1`，也才可能测出上面那张“12 跳失败、16 跳太宽”的边界表。修复前后 256 跳都显示 `proved`，所以**只看端到端结果发现不了这个问题**，是分叉节点的计数对不上才暴露的。
2. **段号重复计数**：段号用“全局已证段数 + 本次已跑段数”计算，共享记忆时每次加 2（出现 0,2,4…）。改为在 `prove()` 入口冻结基数。
3. **计划不认引理**：`plan()` 先查“有没有规则能产出这个符号”，再查“是否已在手”，导致已证的引理仍会往上追一整条锥。调换判断顺序后，锥在引理处截断（48 跳链在第 24 跳有引理时只列后半段规则）。

另外，证书的排序必须按“认证先后”（字典插入顺序），否则跨调用共享记忆时，第二段调用产出的引理会插在前面，复算器会因“前提当时不在手”而拒绝——这是第 96 跳那次跨调用续推第一次报错的真实原因，与网络无关。

## 已知边界

- **网络没有变强**。每段仍是训练分布内的 ≤10 跳子题；深度来自符号编排 + 记忆，不是新的表征能力。把 `segment_hops` 提到 12 立刻失败就是证明。
- **理论无限 ≠ 免费无限**。默认 `capacity=8192` 对应 65536 跳上界；实测 256 跳 1.26 秒，线性外推 65536 跳约 5 分钟量级，且 `HierarchicalMemory` 会按容量淘汰最老叶子——被淘汰的引理在内存里不再可读，`LemmaLedger` 字典仍在，因此长于容量的证明需要显式换块或落盘（当前未做）。
- **残留缺陷仍在上游**：空栈误报 `BACKTRACK` 导致的 `hops1 = 0.867`（见上一文档“已知边界”）没修；分段每段结尾都要靠控制头干净收口，这个缺陷在深链里表现为偶发 `segment_failed`，本轮 256 跳扫描未触发，但不保证。**（2026-12-15 更新：执行器已改为拒绝空栈回退并计 `refused_backtracks`，`hops1` 升到 1.000，48/128/256 跳深链输出与引理数逐项不变；控制头本身仍在该状态判错，见[混合逻辑控制文档的更正](mixed-logic-control-20261212.md#empty-stack-correction)。）**
- 深题的符号是任意整数。`tools/infer_mixed_logic.py` 仍是单字母 `A;A&B>C;?C:` 形式（受 26 字母限制），但 `tools/deep_mixed_logic.py --text` 接受多字符符号名：29 个符号的 14 跳链写作 `P0;Q0;...;Q13;P0&Q0>P1;...;P13&Q13>P14;?P14:`，实测 3 段、31 读、证书通过。文本入口没有否定/量词，规则形态仍是二元前件。

## 复现

```powershell
# 深度扫描，输出 docs\measurements\mixed-logic-deep-memory-20261212.json
python -m tools.deep_mixed_logic --hops 8,32,64,128,256 --json docs\measurements\mixed-logic-deep-memory-20261212.json

# 每段预算扫描（含 12 失败、16 太宽）
python -m tools.deep_mixed_logic --segment-sweep 1,2,4,6,8,9,10,12,16 --hops 48 --json docs\measurements\mixed-logic-deep-segments-20261212.json

# 记忆复用与摊销
python -m tools.deep_mixed_logic --hops 20,40,60,80,100,120,160,200 --segment 6 --reuse-ledger --json docs\measurements\mixed-logic-deep-amortisation-20261212.json

# 分叉树与 AND/OR 混合
python -m tools.deep_mixed_logic --shape tree --hops 2,3,4,5,6 --segment 6 --json docs\measurements\mixed-logic-deep-trees-20261212.json
python -m tools.deep_mixed_logic --shape mixed-chain --hops 40 --segment 6 --walk --json docs\measurements\mixed-logic-deep-mixed-20261212.json
python -m tools.deep_mixed_logic --shape or-chain --hops 30 --segment 8 --json docs\measurements\mixed-logic-deep-or-chain-20261212.json

# 负例：断链、逐段细节
python -m tools.deep_mixed_logic --hops 64 --break-at 30
python -m tools.deep_mixed_logic --hops 24 --segment 8 --walk

# 文本入口（29 个符号的 14 跳链，3 段 31 读 proved+verified）
python -m tools.deep_mixed_logic --text "P0;Q0;Q1;Q2;Q3;Q4;Q5;Q6;Q7;Q8;Q9;Q10;Q11;Q12;Q13;P0&Q0>P1;P1&Q1>P2;P2&Q2>P3;P3&Q3>P4;P4&Q4>P5;P5&Q5>P6;P6&Q6>P7;P7&Q7>P8;P8&Q8>P9;P9&Q9>P10;P10&Q10>P11;P11&Q11>P12;P12&Q12>P13;P13&Q13>P14;?P14:" --segment 6 --walk

# 测试
python -m unittest tests.test_mixed_memory -v
```

| 件 | 位置 |
| --- | --- |
| 模块 | `geolognet/mixed_memory.py` |
| CLI | `tools/deep_mixed_logic.py` |
| 测试 | `tests/test_mixed_memory.py`（36 项） |
| 测量 | `docs/measurements/mixed-logic-deep-{memory,segments,amortisation,trees,mixed}-20261212.json` |
| 权重 | 沿用 `outputs/mixed-logic-depth-control-20261212/seed-0`，未改动 |

## 验证状态

- `tests/test_mixed_memory.py` 39 项通过：配置校验、证书六种拒绝、引理必须由轨迹支持（3 项）、记忆的 position 单调/去重/容量、计划的截断与不可闭、段重绑定、分段与状态词表、跨调用摊销、确定性。
- 全库 `python -m unittest discover -s tests`：**378 项 / 26 error**，与上一轮基线的 26 项完全同类（本机沙箱 `WinError 145` 临时目录清理，非逻辑失败），新增 36 项零失败。
- `tools.check_static` clean；`tools.check_library_contract` 的导出检查通过（`__all__` 61 项全部解析），仍在退出临时目录时被同一 `WinError 145` 打断。
- 本轮所有实验用 `outputs/mixed-logic-depth-control-20261212/seed-0`，未重训、未改 `mixed_logic.py` 与训练脚本。

## 补记

次日接着做的[极小参数与代数变换](algebra-transfer-tiny-20261212.md)把上面的 48/128/256 跳结果在 1,136 个参数（现役的 1/16.6）的 checkpoint 上逐项复现（段数、读取数、耗时完全相同），并确认 762 个参数起分段在第一段即 `segment_failed`——本文的“深度是拼出来的”因此有了参数量维度：**够用的监督 + 记忆块可以把深度成本压到千级参数，但压不穿一条容量阈值**。同篇也给出了 `WinError 145` 的处置方式（只在删除目录上重试的导入垫片，仓库代码未改）。
