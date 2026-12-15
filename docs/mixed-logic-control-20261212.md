# 混合逻辑的控制头修复：按跳数分桶与长链自洽

日期：2026-12-12，承接[混合逻辑路由](mixed-logic-20261212.md)。本轮只做那篇文档“下一步”里排在前两位的事：把控制标签换成真实执行能观察到的状态，把训练长度分布铺开成显式 1–8 跳串行链并按跳数分桶报告。范围仍是 26 个符号上的二元 Horn 规则合成域，不涉及否定、量词或自然语言。

一句话结论：**长链上的失败集中在控制决策，不在读取和路由资源**。修好控制标签后，三个种子在 1–8 跳的 144 道串行链留出题上每桶 `clean_success` 都是 1.000，`control_errors` 与 `budget_exhausted` 全部为 0；上一代在 5–7 跳上 34–60/60 道“目标不在知识集里却宣布完成”的现象消失。

## 上一代留下的数字

数据取自[难度外推测量](measurements/mixed-logic-stress-20261212.json)（每组 60 题，`clean_success` / `control_errors`）：

| 检查点 | 3 跳 base | 5 跳 depth5 | 7 跳 depth7 | 7 跳正例召回 | 7 跳平均轮数 |
| --- | --- | --- | --- | --- | --- |
| seed-0 | 1.000 / 0 | 1.000 / 0 | 0.200 / 48 | 0.00 | 15.2 |
| seed-1 | 1.000 / 0 | 0.150 / 51 | 0.000 / 60 | 0.00 | 11.8 |
| seed-2 | 1.000 / 0 | 0.750 / 0 | 0.550 / 0 | 0.10 | 18.1 |
| 角色合并消融 | 1.000 / 0 | 1.000 / 0 | 0.433 / 34 | 0.47 | 15.0 |

用 `python -m tools.eval_mixed_logic --count 20 --seeds 1`（13.2 秒）复现过同一现象：seed-1 在 5 跳上 `positive_recall` 为 0、`control_errors=16`、`budget_exhausted=0`、平均读取 10 次；而角色合并版在同组是 1.000。同一批题上 `budget_exhausted` 为 0、读取数远低于预算，说明瓶颈不是“找不到规则”或“读不够”，而是找不到规则之后**何时该停**。

## 失败机制

复现之后定位到三层原因，逐层都被实验证实或否证。

**其一，监督张量与执行张量不同源。** 旧版 `MixedProofAdapter.control` 现场拼特征，训练标签来自教师链访问到的状态：那里永远不会出现真实执行中的 `lookup_failed`（路由器返回空地址）和重复状态，教师链的 `rounds`/`stack` 也只是链自己的下标。头在训练里从没见过“真正卡住”的样子，却在执行时被要求判断是否卡住。现在两边都走同一个 `control_features(state, session)`，标签函数 `control_label` 的入参只有头能看到的可观测量（见下文签名），结构上不可能出现标签泄漏未来。

**其二，采样形状决定了“在哪一步停”。** 只做类间均衡时，偶数跳（无干扰项、链上每步都精确耗尽）成批地差最后一步：桶 2/4/6/8 的 `clean_success` 整齐地停在 0.500，而 `rejections=0`、`reads≈nodes-1`、`control_errors=0`，是“提前停”而不是“读错东西”。用探针逐步打印（`.tmp/probe-depth2.py`）能看到原因：已知集合从 5 个前提降到 1 个时，STOP 分支的 logit 从 -1.67 一路上升到 1.57，恰好在还剩 1 个前提处越过 CONTINUE——自然采到的轨迹里“还剩 1 个”出现得远比“剩 0 个”频繁，头于是把停止边界整体往前提一格。两条改法都能把它压回去：把该位换成布尔 `unread>0`，或者按“剩余前提数”给 CONTINUE 行分桶等量采样。后续消融表明**分桶采样才是必要的**：补全标签之后，旧 `ratio` 契约同样拿到 8 桶 1.000（见[归因实验](#归因实验)），所以比率位并非表达不出阈值。

**其三，“读不到新东西就回溯”本身会造出循环。** 换成布尔特征后负例上仍出现 1–3 道 `budget_exhausted`（集中在带干扰项的奇数桶）。动作序列探针（`.tmp/probe-budget.py`）显示是 BACKTRACK 与 CONTINUE 的无限乒乓：一道 11 节点题读到 59–64 次、跑 115–128 轮、回溯 34–46 次、栈峰 8–10，`exhausted_reads` 与 `exhausted_rounds` 同时为真。回溯回去的分支其结论早已在会话里出现过，再往前推只会重演。因此 `control_label` 增加一条：状态键重复即直接 STOP（标签 3），不再回溯。

**其四，宏平均掩盖了长度外推。** 上一代的训练池靠随机链接偶然产生深链，报告里只有一个宏平均。本轮显式生成 1–8 跳串行链，并把留出按跳数分桶打印。

## 控制标签与特征契约

`control_label(known, goal, *, stack_depth, active_leaves, lookup_failed, repeated_state)` 是纯函数，顺序即语义：

1. `goal in known` → **FINISH**（与 `reasoning_result` 判定完成的条件是同一个测试，训练目标与结果映射不再互相对抗）；
2. `repeated_state` → **STOP**（本分支已经见过，继续只是乒乓）；
3. `lookup_failed or active_leaves <= 0` → 栈非空给 **BACKTRACK**，栈空给 **STOP**；
4. 其余 → **CONTINUE**。

负例只能靠“无地址可读/无前提剩/状态重复”退出，这与 `not_proved` 不是否定证书一致：控制头学到的是搜索边界，不是命题为假。

特征契约由 `MixedLogicConfig.control_exhaustion` 控制，默认 `ratio` 以保持旧 checkpoint 的行为：

| 槽位 | `ratio`（旧） | `remaining`（新） |
| --- | --- | --- |
| 0 | `lookup_failed` | `lookup_failed` |
| 1 | `stack > 0` | `stack > 0` |
| 2 | `stack / max_stack` | `unread / nodes` |
| 3 | `min(streak, 8) / 8` | `min(streak, 8) / 8` |
| 4 | `rounds / max_rounds` | `rounds / max_rounds` |
| 5 | `unread / nodes` | `unread > 0`（布尔） |

拼接比较头 softmax 后的 2 维，控制头输入宽度仍是 8，因此旧权重的张量形状不变、加载后数字逐位复现（已验证，见“验证状态”）。`__post_init__` 的整数校验跳过该字段，旧 `mixed_logic_config.json` 缺字段时取默认值。

## 训练与评测改动

- **on-policy 采集**（stage 4，`--control-source on-policy` 为默认）：`onpolicy_control_batch` 走真实执行器，`mode='forced'` 用 `_PersistentAdapter` 把行为策略强制成 CONTINUE——不这么做的话，未训练的头在两轮内就终止大多数 rollout，采到的几乎全是 CONTINUE 行，反而教出它本要消除的乱跑策略；`mode='greedy'` 沿已训练的头再走一遍，统计真实产出的状态。每行在同一时刻调用与执行相同的 `control_features`。
- **分层均衡**（`balance_labels`）：CONTINUE 与终止类约 20:1，先按类中位数复制稀有类，再对 CONTINUE 按“剩余前提数”分桶等量采样，让“耗尽边界”成为比率特征唯一能预测的东西。报告里 `control_collection.stats.forced.balance.continue_buckets` 记录分桶计数。
- **终止类权重**（`--control-proved-weight`，默认 0.5）：FINISH 只能由 `goal in known` 触发，其正确性依赖比较头本身。在“未加重复状态规则”的那版上，权重 1.0 会让比较头的假阳性直接变成负例上的 10 个 `control_error`，0.5 把它压到 0；补全规则后两者等价（见[归因实验](#归因实验)），保留 0.5 是对冲而非必需。
- **串行链课程**（`--depths 1..8 --chain-per-cell 8 --chain-held-per-cell 6 --chain-distractors 2`）：`chain_split` 按（规则族 × 跳数 × 正负）造题，训练池 +192、留出 +144；负例风格在 `NEGATIVE_STYLES = ('drop-rule', 'missing-atom', 'decoy-rule')` 间轮换，避免负例永远是同一种缺口。生成器从 `tools/eval_mixed_logic.py` 原样上收到 `tools/train_mixed_logic.py`（RNG 抽取顺序不变，评测改为 import），因此两边题目构造完全一致。
- **`--resume DIR`**：只重训 stage 4 控制头，固定 GLN 与路由器从目录加载，单次约 50 秒。没有它，上述归因实验（换契约、换权重、改标签规则）每次都要重跑 4–6 分钟，无法逐个变量定位。
- **评测**：新增 `hops1..8` 分桶组（刻意不叫 `depth*`，保留上一代 `depth5/depth7` 组的原始种子使旧数字可复现）、`tight_positives`（在最短证明所需读取数附近截断 `max_reads`）、`dead_needed_reads`（量化“过早读取消耗了必需规则”这一机制，见下），以及 `--extra NAME=DIR` 让任意旧检查点跑同一批题。

## 结果

留出链题每桶 18 道（9 正 / 9 负，覆盖 AND/OR/MIXED 三族），单元格写作 `clean_success / control_errors / budget_exhausted`。三种子从零训练，单种子耗时 226 / 363 / 528 秒（`--problems 40 --held 40 --chain-per-cell 8 --control-events 24`，CPU 4 线程）：

| 跳数 | seed-0 | seed-1 | seed-2 | 平均读取 0/1/2 | 平均轮数 0/1/2 | 未训练头 clean（0/1/2） |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 8.0 / 8.2 / 6.8 | 10.2 / 10.5 / 8.8 | 0.000 / 0.500 / 0.000 |
| 2 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 6.1 / 6.2 / 6.2 | 8.2 / 8.3 / 8.3 | 0.000 / 0.500 / 0.000 |
| 3 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 11.7 / 11.9 / 11.1 | 13.8 / 14.1 / 13.1 | 0.000 / 0.500 / 0.000 |
| 4 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 11.1 / 10.7 / 10.9 | 13.7 / 13.1 / 13.4 | 0.000 / 0.500 / 0.000 |
| 5 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 14.4 / 15.6 / 14.7 | 16.3 / 17.9 / 16.7 | 0.000 / 0.500 / 0.000 |
| 6 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 16.4 / 16.3 / 16.1 | 19.2 / 19.1 / 18.8 | 0.000 / 0.500 / 0.000 |
| 7 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 16.3 / 19.7 / 19.1 | 17.8 / 21.9 / 21.2 | 0.000 / 0.500 / 0.000 |
| 8 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 22.6 / 22.2 / 23.6 | 25.8 / 25.2 / 26.9 | 0.000 / 0.500 / 0.000 |
| **合计 144** | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 1.000 / 0 / 0 | 13.3 / 13.8 / 13.6 | 15.6 / 16.3 / 16.0 | — |

对照上一代同口径（`tools.eval_mixed_logic` 的 `depth5` / `depth7` 组，每组 60 题）：seed-1 的 7 跳 `clean_success` 是 0.000 并带 60 个 `control_errors`，本轮 seed-1 的 7 跳桶是 1.000 / 0。参数量没有变化（GLN 18,121、路由器 707），提升全部来自监督与特征契约。

留出集随机链接部分（每种子 120 题，与上一代同名组可比）三项指标同样全为 1.000 / 0 / 0；seed-0 的逐类明细：AND 8.4 次读取、10.9 轮，OR 5.7 次、7.6 轮，MIXED 6.9 次、9.0 轮，`false_proof_rate` 0.000，`route_actions` 14.8–22.3，`descriptor_reads` 29.6–44.5。控制头 greedy `top1` 分别为 0.983 / 1.000 / 1.000、`false_finish` 0.000、FINISH 召回 1.000，路由器 `top1` 0.981 / 0.980 / 0.983，`fixed_gate` 与 `varied_gate` 六项全 1.0。

最直接的对照是同批链题在**未训练控制头**下的成绩（报告字段 `held_by_depth_untrained_head`，表中最后一列）：题目、路由器、GLN 完全相同，唯一变量是控制头。seed-0 与 seed-2 的随机头每桶 18 题全部判成“完成”而目标并不在集合里（`control_errors=18`、`clean_success` 0.000）；seed-1 的随机头偏保守，正例全部提前停止、负例蒙对，`clean_success` 0.500 而 `control_errors=0`。两种失效形态都说明这一层没有从数据里“顺带”学会，必须显式训练。

### 归因实验

以下都在 seed-0、同一份数据池上跑，每次只改一个变量（“中途件”指当时那版代码的产物，仍在 `.tmp/`、未随仓库提交，代码状态以报告字段为准）：

| 相对最终版的改动 | 桶 1–8 `clean_success` | `control_errors` | `budget_exhausted` | 链题 route_actions | 证据 |
| --- | --- | --- | --- | --- | --- |
| 最终版（on-policy + `remaining` + 权重 0.5 + 重复状态即停） | 全 1.000 | 0 | 0 | 49.4 | `measurements/mixed-logic-depth-control-20261212-seed-0.json` |
| 换回 `ratio` 特征契约 | 全 1.000 | 0 | 0 | 46.3 | `measurements/mixed-logic-onpolicy-ratio-20261212-seed-0.json` |
| 权重改 1.0 | 全 1.000 | 0 | 0 | 49.4 | `measurements/mixed-logic-onpolicy-weight1-20261212-seed-0.json` |
| 两个旋钮同时退回旧值（`--resume`，只重训控制头，GLN 与路由器是最终版同一份权重） | 全 1.000 | 0 | 0 | 47.5 | `measurements/mixed-logic-resume-ratio-w1-20261212-seed-0.json` |
| 教师标签对照 | 1,2,4,6,8 = 1.000；3 = 0.944；5 = 0.833；7 = 0.500 | 0 | 13 | 80.5 | `measurements/mixed-logic-depth-control-teacher-20261212-seed-0.json` |
| CONTINUE 不分剩余前提数分桶（中途全量件） | 奇数桶 1.000，偶数桶全 0.500 | 0 | 0 | — | `measurements/mixed-logic-onpolicy-median-20261212-seed-0.json` |
| 未加“重复状态即停”规则（中途 resume 件，`remaining` + 权重 0.5） | 1 = 0.944；3 = 0.833；5 = 0.889；7 = 0.889；偶数桶 1.000 | 0 | 8 | — | `.tmp/final-probe-seed0.json` |

三条读数：

1. **标签来源是决定性的。** 把标签换回教师链、其余全部保持不变，带干扰项的奇数桶立刻塌下来，且失败形态全变成 `budget_exhausted`（13 道，其中 7 跳桶 9 道）而不是 `control_error`：教师链里没有“重复状态”和“无地址”的行，头在执行中第一次遇到它们就不知道要停，只能把路由预算烧光（`route_actions` 从 49.4 涨到 80.5，`backtracks` 归零——教师标签里根本没有回溯行）。控制头在自己那份分布上的 `top1` 仍是 1.000，是典型的分布偏移。
2. **按剩余前提数分桶采样是偶数桶的前提。** 只做类间均衡时，偶数桶整齐地停在 0.500：正例全部差最后一步，负例全部蒙对，宏平均看不出问题。加入 `continue_buckets` 分层后消失。
3. **布尔耗尽位和类权重不是根因。** 最终配方下把它们分别退回旧值，8 个桶仍是 1.000 / 0 / 0；权重 1.0 那一路的执行统计（读取、轮数、路由动作、回溯）与最终版逐位相同，只有控制头 `top1` 差 0.003。`ratio` 那一路反而更省：8 跳桶 16.7 次读取对 22.6 次。保留 `remaining` 与 0.5 是对冲——它们在标签还不完整的版本里各自堵住一个真实失效形态（表达不出阈值、比较头假阳性被放大），成本可以忽略，收益是少一类偶发失败。


## 同一批题上的新旧对照

`tools.eval_mixed_logic --count 60 --seeds 0 1 2 --extra NAME=DIR` 让上一代检查点与本轮三种子跑**逐字相同**的生成题目（`strict_success / clean_success`，每组 60 题）：

| 组 | 修复后 seed-0 | seed-1 | seed-2 | 修复前 seed-0 | 角色合并消融 |
| --- | --- | --- | --- | --- | --- |
| base（3 跳随机链接） | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.800 | 1.000 / 0.800 |
| depth5 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| depth7 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.200 / 0.200 | 0.433 / 0.433 |
| hops1 | 0.867 / 0.867 | 1.000 / 1.000 | 0.867 / 0.867 | 1.000 / 0.750 | 1.000 / 0.750 |
| hops2 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.817 | 1.000 / 0.817 |
| hops3 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.833 | 1.000 / 0.833 |
| hops4 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 0.800 | 1.000 / 0.800 |
| hops5–6 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| hops7 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.183 / 0.183 | 0.267 / 0.267 |
| hops8 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 0.000 / 0.000 | 0.183 / 0.183 |

三点要如实记下。其一，`hops1`（1 跳、带 2 个干扰项）上 seed-0 与 seed-2 是 0.867：长链控制问题解决后，最短的题反而漏了 8 道，全是负例上的 `control_error`——只有 2–3 个节点时栈常是空的，控制头在这类状态上误报 BACKTRACK，框架按约定返回可见的 `control_error` 而不做手写兜底。这条留作下一步。其二，上一代 `strict_success` 一直 1.000 而 `clean_success` 掉到 0.000–0.833，正是“判定对但自相矛盾”的形态；本轮两组同时为 1.000。其三，本次评测跑到修复后三种子、角色合并消融与修复前 seed-0 后因时间中断，`--extra` 的其余检查点（median / ratio / teacher / no-chain / weight1 / ratio+w1）没有写进 JSON；命令见[复现](#复现)，单模型约 2 分钟。

<a id="empty-stack-correction"></a>

### ⚠️ 更正（2026-12-15）：空栈误报不再吃掉答案，但控制头仍然判错

上一段的“留作下一步”已经落地，落地范围要写清楚：**改的是后果，不是判断**。

- **诊断**。既不在标签侧（`control_label` 在空栈给 STOP，有单测钉住），也不在特征侧（`stack > 0` 是第 4 列，不是第 2 列）。缺的是采集里的一个交叉角：`stack == 0` 且已耗尽（`remaining == 0`）、`failed == 0`。用 `outputs/mixed-logic-depth-control-20261212/seed-0` 复测，`forced` 2566 行里 450 行栈空、`greedy` 3984 行里 507 行栈空，**这些行的标签全是 CONTINUE**；219 行 STOP 标签全部落在栈非空处。控制头在栈空行上预测 CONTINUE 的均值 softmax 是 0.999，也就是说它在见过的空栈状态上 100% 正确。那个角落在采集里构造不出来，只有“根级候选还没读完 → 弹回空栈 → 再一个个试完且没有触发 `lookup_failed`”这条轨迹才走得到。
- **改法**。执行器不再把“空栈上的 BACKTRACK”当成错误答案：动作被拒绝、计入 `trace.refused_backtracks`、以 `not_proved` 收尾。它**不**替换成手写读取——那是 `test_bad_control_is_not_replaced_by_a_handwritten_policy` 明确禁止的东西；空栈上没有合法移动时，“如实说没证出来”才是这次搜索的答案。
- **数字**。同一批题 `group(108, 60, depth=1)`、同一批权重：seed-0 与 seed-2 的 `clean_success` 0.867 → **1.000**，`control_errors` 8 → 0，`refused_backtracks` = 8；seed-1 本来就是 1.000，refused 0。被拒绝的次数与被改写的错误数逐位相等，这正是“只动后果”的证据。2–8 跳分桶复核仍是每桶 1.000、refused 全 0，48/128/256 跳深链输出与引理数不变。
- **仍未修**。控制头本身在那个状态照旧给 BACKTRACK（`hops1` 上 8 次）。要真正修，得把“根级读完弹回后再耗尽”这种样本形状放进第 4 阶段采集并重训控制头；那会改动本节所有控制头数字，因此单列，不混在这次语义修复里。

**CORRECTION (2026-12-15).** The residual defect described above is now bounded, not fixed at the source: the executor refuses a BACKTRACK on an empty stack, counts it in `trace.refused_backtracks` and ends the run as `not_proved` instead of reporting `control_error` for a search that did answer. The learned head still predicts BACKTRACK in that state — the missing corner (`stack == 0`, nothing left to read, `failed == 0`) is simply absent from both collections, while every empty-stack row that *is* collected is labelled CONTINUE and is predicted correctly with mean softmax 0.999. Effect on `hops1` (same 60 problems, same weights): seed-0 and seed-2 go 0.867 → 1.000 with 8 refusals each, seed-1 stays 1.000 with none; depths 2–8 stay 1.000 with no refusals. Fixing the head needs that corner in the stage-4 corpus and a retrain, which would move every control number in this document, so it is left as a separate change.

## 死读诊断没有支持“过早读取”假设

`dead_needed_reads` 统计“必需规则在首次被读到之前已有几次读取落在无关节点上”。原以为这是长链失败机制之一，实测相反：

| 检查点 | depth5 | depth7 | hops8 |
| --- | --- | --- | --- |
| 修复后 seed-0/1/2 | 0.000 | 0.000 | 0.000 |
| 修复前 seed-0 | 0.000 | 0.000 | 0.000 |
| 角色合并消融 | 0.867（首次死读平均第 6.27 轮） | 0.833（8.72） | 0.967（8.62） |

死读只出现在角色合并那一路，与长链控制失败无关；修复前 seed-0 的 7 跳失败（0.200）没有死读伴随。所以本轮的长链失败原因只有控制停机一条，上一代文档中“路由顺序也可能是主因”的猜测应当撤回。这条指标留在评测里用于区分两种失效形态。

## 逐例复核

沿用上一代的 6 道示例题（最后一道 7 跳链的目标规则 `U&O>D` 前件 `O` 无来源，正确答案是 `not_proved`）：

| 输入 | 修复前 seed-1 | 修复前 seed-0 | 修复后 seed-0 | seed-1 | seed-2 |
| --- | --- | --- | --- | --- | --- |
| `A;B;A&B>C;?C:` | proved | proved | proved | proved | proved |
| `A;A&B>C;?C:` | not_proved | not_proved | **control_error** | not_proved | **control_error** |
| `A;A\|B>C;?C:` | proved | proved | proved | proved | proved |
| `A;B;A&B>C;C&D>E;?E:` | not_proved | not_proved | not_proved | not_proved | not_proved |
| `A;B;A&B>C;C&D>E;E\|F>G;?G:` | not_proved | not_proved | not_proved | not_proved | not_proved |
| 7 跳链（`O` 无来源） | **control_error**（读 11 次、推出 `U` 却宣布完成） | not_proved | not_proved | not_proved | not_proved |

7 跳题三种子一致 `not_proved`，知识集停在 `CEFIKMNPQSUVZ`（推到 `U`、`D` 不在内），读取 17 次、路由 66 次、20 轮、回溯 2 次；上一代同题在 seed-1 上是 11 次读取就宣布完成。第二行即上面说的短题空栈问题：该题只有 2 个节点，seed-0 与 seed-2 在第 1 轮读到合取不满足后在空栈上提出回溯，框架如实报 `control_error`（知识集为空，判定并未声称“证明成立”）。逐例明细见[示例 JSON](measurements/mixed-logic-control-probes-20261212.json)。

> 表内与 JSON 都是修复前那次运行的原始记录，保持可复现性，不追改。按[上面的更正](#empty-stack-correction)，第二行的两格 `control_error` 现在变成 `not_proved` 并带 `refused_backtracks = 1`；第七行（宣布完成但目标不在集合里）属于另一条闸门，仍是 `control_error`。

## 被否证的尝试

- 把槽位 1 从 `stack > 0` 换成 `stack / max_stack`：`control_errors` 反升到 10，预算问题也没解决——栈深度信息不足以区分“值得回溯”与“已经回到过”。已回退，源码注释里记下这条。
- 靠更深的采样均衡（稀有类复制份数从中位数提到最大类）修偶数桶：桶 4/6/8 仍是 0.500。问题不在类别比例，而在特征表达不出阈值。
- `--control-proved-weight 1.0` 与 0.5/0.25 等价：在“未加重复状态规则”那一版上不等价（1.0 留 10 个 `control_error`，0.5 与 0.25 指标相同），当时据此选了 0.5；补上重复状态规则后重跑 1.0，负例假阳性消失，两个权重在本数据上等价。也就是说这条选择是补丁式的对冲，不是必要机制，见[归因实验](#归因实验)第 3 条。

## 已知边界

- **新的残留缺陷在最短的题上**：`hops1` 桶 seed-0/2 为 0.867，逐例复核里 2 节点负例报 `control_error`。原因是空栈状态下控制头误报 BACKTRACK（`top1` 约 0.98，错误率 1–2% 在 2–3 节点的短题上就足够显形），框架按既定约定不做手写兜底、如实返回 `control_error`。下一步要么给控制头补“空栈时的 BACKTRACK 非法”这一硬约束（合法性检查，不是求解回退），要么在采集时提高栈空状态的权重；长链一侧的 `control_errors` 与 `budget_exhausted` 已经归零。**（2026-12-15 已按第一条落地：合法性拒绝 + `refused_backtracks` 计数，`hops1` 升到 1.000；采集侧权重那条仍未做，见[上面的更正](#empty-stack-correction)。）**
- 控制头的 FINISH 完全依赖比较头：只有 `goal in known` 能触发完成，因此比较头若在某状态误判“目标已在集合中”，控制头没有第二条信息可以否决它。权重 1.0 与 0.5 在最终配方上都没露出这种误判，但那是本训练域（二元 Horn、无否定）太简单，不是这一层被证明了可靠。
- 标签函数只依赖“还剩几个前提可读”，因此串行链上的停机边界很干净；分叉证明图（共享中间结论、多条可行顺序）仍未进入本训练域。
- 规则形态仍限二元前件；一元规则与三元合取、以及 `tools/infer_mixed_logic.py` 对 `C>D` 的 `invalid premise` 未变。
- 未训练字母留出（训练 `A..R`、测 `S..Z`）本轮仍未做，留出集只保证“新题目实例”。
- 一次读取永久消耗前提，`budget_exhausted` 仍作为第三种结局单独统计；本轮链题上为 0 不代表预算机制被移除，只是不再触发。
- 数据池从 180 题扩到 312 题（+192 链题），留出从 120 扩到 264（+144 链题），新旧文档的留出集不同名也不同内容，不能直接混比；可比的是 `tools.eval_mixed_logic` 用 `--extra` 跑同一批生成题的结果。
- **补记（同日）**：本轮的 8 跳仍是“一次运行”的长度上限，深度墙在 26 个字母而非预算。[深度外推实验](mixed-logic-deep-memory-20261212.md)用分段续推 + 引理记忆把 256 跳链证出并通过独立复算，其中每段仍是本轮训练分布内的 ≤8 跳子题；同时该轮把 `proved` 的口径改为“必须过 `verify_certificate`”，本文档的逐例复核表格属于修复前的自报口径。分叉证明图仍在段内以多规则同层的形式出现（树状题已能分段证），但未进入训练分布。

## 复现

```powershell
# 单种子全量训练（默认即最终配置）
python -m tools.train_mixed_logic --seed 0 `
  --output outputs/mixed-logic-depth-control-20261212 `
  --measurements docs/measurements/mixed-logic-depth-control-20261212-seed-0.json
# 只重训控制头
python -m tools.train_mixed_logic --resume outputs/mixed-logic-depth-control-20261212/seed-0 --seed 0
# 新旧检查点跑同一批题
python -m tools.eval_mixed_logic --count 60 --seeds 0 1 2 `
  --checkpoints outputs/mixed-logic-depth-control-20261212 `
  --extra legacy1=outputs/mixed-logic-20261212/seed-1 `
  --output docs/measurements/mixed-logic-depth-control-20261212.json
```

本文数字的完整产出命令（`dist-geolognet` 目录、`.venv` 内 Python 3.13.17 + torch 2.15.0+cpu，4 线程）：

| 结果 | 命令 | 用时 |
| --- | --- | --- |
| 三种子主结果 | `python -m tools.train_mixed_logic --seed N --output outputs/mixed-logic-depth-control-20261212 --measurements docs/measurements/mixed-logic-depth-control-20261212-seed-N.json`，N=0/1/2 | 226 / 363 / 528 s |
| 教师标签对照 | 同上，加 `--control-source teacher`，输出目录 `mixed-logic-depth-control-teacher-20261212` | 428 s |
| 旧特征契约对照 | 同上，加 `--control-flags ratio`，输出 `mixed-logic-onpolicy-ratio-20261212` | 253 s |
| 权重对照 | 同上，加 `--control-proved-weight 1.0`，输出 `mixed-logic-onpolicy-weight1-20261212` | 314 s |
| 无链课程对照 | 同上，加 `--depths`（空），输出 `mixed-logic-onpolicy-nochain-20261212` | 123 s |
| 契约×权重交叉（只重训控制头） | `python -m tools.train_mixed_logic --resume outputs/mixed-logic-depth-control-20261212 --seed 0 --control-flags ratio --control-proved-weight 1.0 --output outputs/mixed-logic-resume-ratio-w1-20261212` | ~90 s |
| 同题评测矩阵 | `python -m tools.eval_mixed_logic --count 60 --seeds 0 1 2 --checkpoints outputs/mixed-logic-depth-control-20261212 --extra legacy0=… teacher0=… --output docs/measurements/mixed-logic-depth-control-stress-20261212.json` | ~10 min |
| 逐例复核 | `python -m tools.infer_mixed_logic <六个检查点目录> --problem … --output docs/measurements/mixed-logic-control-probes-20261212.json` | ~40 s |

`--depths` 传空时不会生成链题，训练报告里 `held_by_depth` 为空，此时按跳数的成绩要看评测工具的 `hops1..8` 组——这也是把分桶同时做进 `tools/eval_mixed_logic.py` 的原因。

## 验证状态

- 新增 `tests/test_mixed_logic_control.py` 36 项全通过（控制标签纯函数与“签名读不到未来”、两套特征契约的具体向量、旧 config 缺字段仍按 `ratio` 加载、`--resume` 的形状比对、on-policy 采集的终止类覆盖与模式无关性、分桶均衡断言、链生成器的跳数/负例风格/去重、死读探针结构）。
- `tests/test_mixed_logic.py` 29 项全通过。其中存档往返一项原先在本机报 `WinError 145`（Windows 对刚写入的文件保留短暂的删除挂起，`TemporaryDirectory` 清理时 `rmdir` 失败），已加 `ignore_cleanup_errors=True`；这是环境健壮性修复，不改变断言。
- 全库 `python -m unittest discover -s tests -t .`：**342 项，26 项 error**。与改动前基线（306 项、27 项 error）逐项比对，失败集合没有新增，唯一差异是上面那项由 error 变为通过；26 项残留 error 全是同类临时目录清理，分布在 `test_library_regressions / test_proof_cooperation / test_strong_logic / test_transformer_router` 等 11 个文件，同一行 `ignore_cleanup_errors=True` 即可修掉，本轮未越界改动。`tools.check_architecture`（内含 168 项）同样只剩这类清理 error。
- `tools.check_static` 对 `geolognet/mixed_logic.py`、三个工具与两个测试文件报告 clean。`tools.check_library_contract` 的检查逻辑本身通过，脚本在退出临时目录时被同一个 `WinError 145` 打断。
- **旧权重复现**：加入 `control_exhaustion`（默认 `ratio`）与 `control_features` 重构后重跑 `python -m tools.eval_mixed_logic --count 20 --seeds 1`，`depth5 clean 0.200 / control_errors 16`、`depth7 clean 0.000 / control_errors 20`、角色合并 `depth5 1.000 / depth7 0.350 / budget_exhausted 6` 与重构前逐位一致，共验证两次。因此[同题对照](#同一批题上的新旧对照)里的“修复前”一列确实还是那一份权重。
- 三种子主结果与对照检查点已写入 `outputs/mixed-logic-depth-control-20261212`、`outputs/mixed-logic-depth-control-teacher-20261212`、`outputs/mixed-logic-onpolicy-ratio-20261212`、`outputs/mixed-logic-onpolicy-weight1-20261212`、`outputs/mixed-logic-onpolicy-nochain-20261212`、`outputs/mixed-logic-resume-ratio-w1-20261212`，对应测量件在 `docs/measurements/` 下同名 `-seed-N.json`（`outputs/` 已在 `.gitignore` 中）。同题评测矩阵只跑完前五个检查点即中断，JSON 未落盘，数据取自 `.tmp/eval-matrix.log` 的重定向输出。
- 本文所有数字来自上述测量文件与日志，未做手工修饰。归因实验里标注“中途件”的两行是当时那版代码的产物（`.tmp/` 下，字段可核对），只用于说明改动顺序，不作为当前配置的可复现结果。

