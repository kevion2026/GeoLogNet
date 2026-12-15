# GeoLogNet

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-informational)
![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c)
![Tests](https://img.shields.io/badge/unittest-448%20passed-brightgreen)
![CI](https://github.com/kevion2026/GeoLogNet/actions/workflows/tests.yml/badge.svg)

**共享参数的循环稀疏神经推理框架 / A recurrent, sparse neural reasoning framework with shared parameters.**

GeoLogNet（GLN）把推理组织成连续的状态传播：读取一条证据，生成中间结论，再决定继续、回退或结束。同一组神经参数在每一轮复用，推理深度由执行过程决定，而不是由网络层数决定。

GeoLogNet (GLN) organises reasoning as continuous state propagation: read one piece of evidence, derive an intermediate conclusion, then decide whether to continue, backtrack, or stop. The same neural parameters are reused on every round, so the depth of a derivation is set by the execution process rather than by the number of network layers.

> **这不是一个开箱即用的通用模型 / This is research code, not a product.** 仓库包含架构、训练脚本、评测工具、测量数据，以及两个可复现的小型代数检查点。它证明的是一类执行机制在受限形式化任务上可行，不构成通用逻辑能力或语言能力的证据。
> The repository contains the architecture, training scripts, evaluation tools, measurement data, and two reproducible small algebra checkpoints. It shows that a class of execution mechanisms works on restricted formal tasks; it is not evidence of general logical or linguistic ability.

---

## 目录 / Contents

- [这个项目解决什么问题 / What problem it addresses](#这个项目解决什么问题--what-problem-it-addresses)
- [安装 / Install](#安装--install)
- [快速开始 / Quickstart](#快速开始--quickstart)
- [架构 / Architecture](#架构--architecture)
- [神经元级自路由 / Neuron-level self-routing](#神经元级自路由--neuron-level-self-routing)
- [随仓库发布的模型 / Released checkpoints](#随仓库发布的模型--released-checkpoints)
- [实验结论与适用边界 / Results and limits](#实验结论与适用边界--results-and-limits)
- [复现实验 / Reproducing the experiments](#复现实验--reproducing-the-experiments)
- [测试 / Running the tests](#测试--running-the-tests)
- [项目结构 / Repository layout](#项目结构--repository-layout)
- [文档 / Documentation](#文档--documentation)
- [贡献 / Contributing](#贡献--contributing)
- [许可证 / License](#许可证--license)
- [引用 / Citation](#引用--citation)

---

## 这个项目解决什么问题 / What problem it addresses

**中文**

- **深度可变，参数共享。** 中间结论进入下一轮传播，加长推理链不需要为每一层配一套独立网络。
- **稀疏读取，显式预算。** 读取次数、路由动作、执行轮数、栈深度各自设上限，预算耗尽有独立状态，不会伪装成"证明失败"。
- **推导过程可追溯。** 每个派生节点保留因果来源，失败分支与最终证明路径可以分别审计。
- **推理与检索解耦。** 地址路由器不向 GLN 传递隐藏向量，也不负责生成结论或判断证明终止。
- **执行机制可复用。** 完整运行、逐轮调试、暂停续跑、快照分支共用同一个执行器；新领域通过适配器接入。

**English**

- **Variable depth, shared parameters.** Intermediate conclusions feed the next round, so a longer chain does not require a fresh network per layer.
- **Sparse reads, explicit budgets.** Reads, routing actions, execution rounds, and stack depth are capped independently, and running out of budget is its own status rather than a disguised proof failure.
- **Auditable derivations.** Every derived node keeps its causal origin, so failed branches and the final proof path can be reviewed separately.
- **Reasoning decoupled from retrieval.** The address router never passes hidden vectors into the GLN, and it neither produces conclusions nor decides when a proof is finished.
- **Reusable execution.** Full runs, per-round debugging, pause/resume, and snapshot forking all go through one executor; a new domain plugs in as an adapter.

---

## 安装 / Install

**中文** 需要 Python 3.9+ 与 PyTorch 2.0+。

```bash
pip install -e .
```

`safetensors` 是可选依赖，存在时优先使用。仓库不含虚拟环境，也不要求 GPU：全部实验在 CPU 单进程上完成。

**English** Requires Python 3.9+ and PyTorch 2.0+.

```bash
pip install -e .
```

`safetensors` is optional and used when present. No GPU is needed: every experiment in this repository ran on a single CPU process.

---

## 快速开始 / Quickstart

**中文** 等式/有向传递推理。随机初始化只用于演示接口，真实推理需加载训练权重。

**English** Equality and directed-transitivity reasoning. The random initialisation below only demonstrates the interface; real reasoning needs trained weights.

```python
from geolognet import IterativeProofConfig, IterativeProofReasoner, ProofFact

model = IterativeProofReasoner(IterativeProofConfig()).eval()
session = model.start_reasoning(
    [ProofFact(0, 1, 1), ProofFact(1, 2, 1)],  # A>B, B>C
    ProofFact(0, 2, 1),                       # query: A>C?
)
model.advance_reasoning(session, rounds=1)
snapshot = session.fork()
result = model.run_reasoning(session)
print(result.status, result.trace.rounds)
```

变量编号 A=0 至 Z=25；关系 0 表示等式，关系 1 表示有向关系。`advance_reasoning` 只限制本次调用的轮数，续跑不会重置整次执行的预算。

Variable indices run A=0 to Z=25; relation 0 is equality, relation 1 is a directed relation. `advance_reasoning` limits only the rounds of that call, and resuming does not reset the run's total budget.

**中文** 合取/析取规则使用同一执行器上的第二个适配器，逐轮接口完全相同。

**English** Conjunction and disjunction rules use a second adapter on the same executor, with an identical per-round interface.

```python
from geolognet import AND_RULE, ATOM, LogicNode, MixedLogicConfig, MixedProofReasoner

model = MixedProofReasoner(MixedLogicConfig()).eval()
nodes = (LogicNode(ATOM, (), 0), LogicNode(ATOM, (), 1), LogicNode(AND_RULE, (0, 1), 2))
result = model.run_reasoning(model.start_reasoning(nodes, 2))
print(result.status, sorted(result.knowledge.known), result.trace.reads)
```

---

## 架构 / Architecture

**中文** 三类组件职责严格分离，彼此之间只传整数地址：

| 组件 | 负责 | 不负责 |
|---|---|---|
| GLN 核 | 由当前状态推导结论、判断规则是否适用 | 决定读哪条证据 |
| 微型 Transformer 路由器 | 选址：在候选池里挑出要读的证据 | 生成结论、判断终止 |
| 通用执行器 | 工作区、回退、去重、预算、状态版本 | 任何神经计算 |

**English** Three component classes with strictly separated responsibilities; only integer addresses cross between them:

| Component | Owns | Does not own |
|---|---|---|
| GLN core | Deriving conclusions and rule applicability from the current state | Choosing which evidence to read |
| Micro Transformer router | Addressing: selecting evidence from the candidate pool | Producing conclusions, deciding termination |
| Generic executor | Workspace, backtracking, deduplication, budgets, state versions | Any neural computation |

**中文** GLN 核内部原本只有一种神经元间信息传递方式：每轮把所有神经元状态求和池化成一个上下文向量再广播回去。自路由（下一节）在不引入注意力机制的前提下增加了第二种可选方式。

**English** Inside the GLN core there was originally exactly one way for neurons to exchange information: each round pooled every neuron state into a single context vector by summation and broadcast it back. Self-routing (next section) adds a second, optional mechanism without introducing attention.

详见 [架构与接口](docs/propagation-framework.md) / See [the framework document](docs/propagation-framework.md).

---

## 神经元级自路由 / Neuron-level self-routing

**中文** 配置项 `route_rounds > 0` 时，每个神经元自己决定把结果转给谁：

1. `route_send` / `route_recv` 把每个神经元的隐状态投影成低维的"我提供什么"与"我接受什么"。
2. 对**有序**神经元对 `(i, j)`，把两个投影**拼接**后送进一个 MLP，得到"该不该转发"的分数。**不做点积**，因此它不是 query·key 注意力。
3. 每行取 `route_fanout` 硬 top-k 作为出边；边权是 `sigmoid(score)`，**不跨目标归一化**，所以一个源可以同时发给多个目标，一个目标也可以同时收多个源。
4. 收到的消息经 `route_ctx` 与 `route_update`（GRU cell）写回各神经元，重复 `route_rounds` 轮。

**English** With `route_rounds > 0`, each neuron decides where to forward its own result:

1. `route_send` / `route_recv` project every neuron state into low-dimensional "what I offer" and "what I accept" vectors.
2. For an **ordered** pair `(i, j)`, the two projections are **concatenated** and passed through an MLP that scores "should this forward to that". There is no dot product, so this is not query·key attention.
3. Each row keeps a hard top-`route_fanout` set of outgoing edges; edge weights are `sigmoid(score)` and are **not normalised across destinations**, so one source may forward to several targets and one target may receive from several sources at once.
4. Incoming messages are folded back through `route_ctx` and `route_update` (a GRU cell), repeated `route_rounds` times.

**中文** 默认 `route_rounds=0` 时上述模块根本不会被创建，旧路径逐位不变，已有检查点不需要重训。

**English** With the default `route_rounds=0` these modules are never created: the old path stays bit-identical and existing checkpoints need no retraining.

**中文** 在发布的训练模型上实测路由拓扑（`symbols=26`、`route_fanout=4`、88 条真实训练转移、逐轮捕获。探针钩住 `route_score` 后调用 kernel 自己的 `selection()`，所以报告的就是被执行的那张图，而不是另算一遍的近似）：

| 轮次 | 每个样本到达的目标数 | 全批有入边的神经元 | top-6 占全部入边 | 自环 | 目的地集合 Jaccard | 有效接收者 | 打分离散度 | 入选边界间隔 |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.12 | 6 / 26 | 1.000 | 3.8% | 0.656 | 5.43 | 3.281 | 0.091 |
| 1 | 4.44 | 9 / 26 | 0.887 | 3.7% | 0.536 | 7.10 | 3.643 | 0.487 |
| 2 | 5.19 | 18 / 26 | 0.876 | 4.1% | 0.427 | 8.19 | 3.684 | 0.085 |
| *未训练（同样输入）* | 4.00 | 4 / 26 | 1.000 | 3.8% | 1.000 | 4.00 | 0.002–0.006 | 0.001–0.010 |
| *未训练（随机输入）* | 4.00–4.25 | 26 / 26 | 0.318–0.319 | 3.8% | 0.094–0.100 | 25.1 | 0.004–0.006 | 0.0003–0.008 |

*目的地集合 Jaccard* 是同一批输入两两之间目的地集合的平均重叠度，1.0 表示换什么输入都路由到同一组槽；*有效接收者* 是接收者熵的指数，用来区分"8 个枢纽吃下全部流量"和"20 个槽位差不多忙"。

四点结论。其一，扇出预算没有被自环吃掉（约 4%）。注意"每样本到达目标数"统计的是一整条转移的 \(26\times4=104\) 条出边落在几个不同槽位上——单个源的 \(k\) 条边由 `topk` 保证互不重复，本身不含信息——发布臂这个数只有 4.12，说明**同一条转移里的 26 个源高度一致地指向同一小撮槽位**，这比"8/26 个接收者"更直白地表达了塌缩。其二，**流量集中确实早于训练**：未训练的核收到任务自己的转移时，88 条输入全部路由到同样的 4 个槽（Jaccard 恰好 1.000），打分场几乎全平（离散度 0.002），`topk` 退化成按序号取前几个。其三，新加的扰动对照把原因缩小了一步——同一个未训练核收到**随机状态**时反而铺满 26 个槽（top-6 只占 0.32），所以坍缩不是"机制偏好枢纽"，而是真实转移的状态在打分场里几乎共线（数值通道占了 28 维里的 24 维）。其四，训练后的图确实带输入依赖（Jaccard 0.43–0.66，抹掉数值通道后 88 条转移的目的地集合全部改变），但接收者并集仍只有 6–18 个槽，第一轮 100% 的流量落在 6 个枢纽上。所以链式增益目前能证明的是**在一条稀疏骨干上做带权重的分阶段汇聚**；骨干的选择有多动态，要靠下面两个对照臂判定。

> **⚠️ 这一节的表格在 2026-12-13 重测过，旧数字作废。** 旧探针把每轮捕获到的第一个张量当成打分场，而 hook 的实际触发顺序是 `route_send` 在前、`route_score` 在后，于是那张表描述的是 8 维的 `route_send` 输出（分母却按 `symbols=26` 印出来，"8 / 26 个接收者"其实是 8 个通道全被触到），不是路由图本身。修正后接收者从 8 变成 6、top-6 占比从 0.927 变成 1.000，随机输入臂的结论也被推翻（原文说随机状态同样塌成 6–7 个）。这次能被抓到是因为 §10 里那条"已发表表格必须与现场探针一致"的回归断言本来就存在——它一直是对的，是探针错了。

> **⚠️ 更早一版结论同样已撤回。** 原文称"未训练时 26 个神经元全部参与、top-6 只占 30%，因此集中是训练的结果"。那条对照是在**不同字母表规模**（`symbols=30`）上、用**不同的分母**（逐样本而非全批）测的。补齐同配置对照后结论相反：未训练核比训练后的核更集中。

**中文** 动态性现在是可证伪的开关，不再只是口头主张。`MixedLogicConfig.route_topology` 取 `learned`（已发表行为）/ `frozen`（把未训练权重第一轮选出的目的地集合钉死，只留门控权重继续学习）/ `random`（钉死一组由均匀置换抽出的固定子集）；`MixedLogicConfig.route_inbound_cap` 给每个目标加接收上限，0 表示不限制。两个开关的默认值都让已发表路径逐位不变、且不新增 checkpoint 键；固定集的拓扑图作为 buffer 随权重一起序列化。用法：

```python
from geolognet import MixedLogicConfig

config = MixedLogicConfig(symbols=26, gln_width=48, message_rounds=3, value_channels=24,
    route_rounds=3, route_fanout=4,
    route_topology='frozen',    # 'learned' | 'frozen' | 'random'
    route_inbound_cap=0)        # 0 = 不限制接收侧入边，即已发表行为
```

对照臂（learned / frozen / random / 入度上限=2 × 三种子 × 6000 步）12 格全部跑完，判定规则与结果见 [技术报告 §7.6](docs/neuron-self-routing-20261213.md)，结论是否定性的：frozen 在种子极差内追平 learned（留出 0.883 对 0.892，chain8 0.600 对 0.633），random 崩溃到 0.108，入度上限=2 在 seed 0 把目的地 Jaccard 从 0.470 压到 0.169、有效接收者从 7.4 抬到 23.6，留出与 chain8 却逐位不变；seed 2 恰好相反（0.272 → 0.508，更难随输入变化）同样逐位不变；seed 1 掉 0.294 留出。三种子均值 chain8 0.600 对 0.633：上限既换不来链式增益，也不是免费的。更强的干预在 §7.7：`tools/ablate_route_selection.py` 在推理期替换实际执行的边集（删光、钉死、错配、随机、全连），删光所有边后 34 条留出答案一条不变，而整段去掉路由块会掉 0.088 留出 / 0.125 chain8——本机制目前靠的是每槽循环重写，不是选边。所以表述按预定规则改为"可学习门控加权子集汇聚 + 一个尚未被证明有因果作用的动态选择"：动态性仍是核心定位，但下一步目标从"让目的地随输入变化"改成"让选中的流量影响状态"，验收标准是改动后"删光边"必须显著差于"照常选边"。驱动是 `tools/compare_algebra_routing.py --route-rounds 3 --variants learned,frozen,random --inbound-caps 0,2`，它会把每格的精度和三份路由图（训练后、同种子未训练、抹掉幅值块）一起写进同一份 JSON。

**English** Routing topology measured on the released trained model (`symbols=26`, `route_fanout=4`, 88 real training transitions, captured per round). The tool hooks `route_score` and then calls the kernel's own `selection()`, so what is reported is the graph that ran, not a re-derivation that can drift:

| Round | Destinations reached per sample | Neurons with any incoming edge (batch) | Share of incoming edges taken by top 6 | Self-loops | Destination-set Jaccard | Effective receivers | Score dispersion | Selection margin |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.12 | 6 / 26 | 1.000 | 3.8% | 0.656 | 5.43 | 3.281 | 0.091 |
| 1 | 4.44 | 9 / 26 | 0.887 | 3.7% | 0.536 | 7.10 | 3.643 | 0.487 |
| 2 | 5.19 | 18 / 26 | 0.876 | 4.1% | 0.427 | 8.19 | 3.684 | 0.085 |
| *untrained, same inputs* | 4.00 | 4 / 26 | 1.000 | 3.8% | 1.000 | 4.00 | 0.002–0.006 | 0.001–0.010 |
| *untrained, random inputs* | 4.00–4.25 | 26 / 26 | 0.318–0.319 | 3.8% | 0.094–0.100 | 25.1 | 0.004–0.006 | 0.0003–0.008 |

*Destination-set Jaccard* is the mean overlap between two inputs' destination sets within the batch: 1.0 means the set does not depend on the input at all. *Effective receivers* is the exponential of receiver entropy, which separates "8 hubs take everything" from "20 slots are roughly equally busy".

Four things follow. First, the fan-out budget is not wasted on self-loops (≈4%). Read the "destinations reached per sample" column for what it measures: the \(26\times4=104\) edges one transition issues, counted against the distinct slots they hit — a single source's \(k\) edges are distinct by construction, since `topk` returns unique indices, so that half carries no information. The released arm reaches only 4.12 slots, which says the 26 sources *inside one transition* point at the same handful of destinations with near-perfect agreement; that is the collapse stated more bluntly than "6 of 26 receivers". Second, **the concentration does predate training**: fed the task's own transitions, an untrained kernel routes all 88 inputs to the same 4 slots (Jaccard exactly 1.000) with a nearly flat score field (dispersion 0.002), so `topk` degenerates into "take the lowest indices". Third, the new perturbation control narrows the cause — the same untrained kernel fed *random* states spreads over all 26 slots (top-6 share 0.32), so the collapse is not a mechanism that prefers hubs; it is that real transition states are nearly collinear in the score field (the magnitude block is 24 of 28 input channels). Fourth, the trained graph genuinely does depend on the input (Jaccard 0.43–0.66, and erasing the magnitude block moves the destination set of all 88 transitions), yet its receiver union stays at 6–18 slots and round 0 puts 100% of traffic into 6 hubs. What the chain gain currently proves is therefore weighted staged aggregation over a sparse backbone; how dynamic that backbone's selection is gets decided by the two control arms below.

> **⚠️ This table was re-measured on 2026-12-13 and the old figures are void.** The previous probe took the first tensor captured in each round to be the score field, but forward hooks fire in call order — `route_send` before `route_score` — so that table described the 8-dimensional `route_send` output while printing `symbols=26` as the denominator ("8 / 26 receivers" was really "all 8 channels touched"). Corrected, receivers go 8 → 6, top-6 share 0.927 → 1.000, and the random-input conclusion flips (the old text claimed random states collapse to 6–7 receivers too). The regression that caught it is the §10 assertion that the published table must match a live probe: the assertion was right, the probe was wrong.

> **⚠️ The version before that is also withdrawn.** It claimed an untrained kernel used all 26 neurons with its top six taking 30%, concluding that concentration was trained behaviour. That control used a different alphabet size (`symbols=30`) and a different denominator (per-sample rather than per-batch), and does not reproduce under the committed probe.

**English** Dynamism is now a falsifiable switch rather than an assertion. `MixedLogicConfig.route_topology` is `learned` (the published mechanism), `frozen` (the destination set the untrained score field chose is pinned, only the gate weights keep training) or `random` (a fixed subset drawn from a uniform permutation); `MixedLogicConfig.route_inbound_cap` limits how many sources may feed one destination, with 0 meaning uncapped. Both defaults leave the published path bit-identical and add no checkpoint keys; a fixed topology's graph is stored as a buffer next to the weights.

```python
from geolognet import MixedLogicConfig

config = MixedLogicConfig(symbols=26, gln_width=48, message_rounds=3, value_channels=24,
    route_rounds=3, route_fanout=4,
    route_topology='frozen',    # 'learned' | 'frozen' | 'random'
    route_inbound_cap=0)        # 0 = no destination-side limit, the published behaviour
```

The control grid (learned / frozen / random / inbound-cap 2, three seeds, 6000 steps) is complete (12 of 12 cells), and the outcome is negative for the claim: frozen ties learned inside the seed spread (held 0.883 vs 0.892, chain8 0.600 vs 0.633), random collapses to 0.108, and the inbound cap halves destination Jaccard at seed 0 (0.470 to 0.169) and triples effective receivers (7.4 to 23.6) with held-out and chain8 identical to the learned cell digit-for-digit, does the opposite at seed 2 (0.272 to 0.508) with the same identical scores, and costs 0.294 held-out at seed 1 — so capping buys no chain gain and is not free either (mean chain8 0.600 vs 0.633). The sharper intervention is in §7.7: `tools/ablate_route_selection.py` replaces the executed edge set at inference — deleted, pinned, mispaired, random, fully connected — and deleting every edge leaves all 34 held-out answers unchanged, while removing the routing block entirely costs 0.088 held and 0.125 chain8. So the mechanism currently earns its gain from the per-slot recurrent rewrite it adds, not from which edges it selects. The decision rule was stated in advance, and it does not fire cleanly: random's collapse shows the *set* matters, the frozen tie and the deletion arms show the input-dependence does not. The honest description is therefore "learnable gated weighted-subset aggregation over a trained destination set, with a dynamic selection that has no demonstrated causal value yet" — the mechanism stays the project's core positioning, and the work now aimed at it is to make the selected traffic reach the state, with §7.7's acceptance test as the gate: after the change, "no edges" must be measurably worse than "the learned edges". Driver: `tools/compare_algebra_routing.py --route-rounds 3 --variants learned,frozen,random --inbound-caps 0,2`, which writes accuracy plus three graphs per cell — trained, same-seed untrained, and magnitude-erased — into the same JSON.

**中文** 代价：推理时（batch=1）开销在噪声范围内；训练时的成对打分使成本随 `batch × symbols² × route_rounds` 增长。CPU、`symbols=30`、`width=48`、batch=172 上一次前向+反向：

| route_rounds | 0 | 3 | 8 |
|---|---|---|---|
| 每步耗时 | 18.3 ms | 115.0 ms | 252.5 ms |

**English** Cost: at inference (batch=1) the overhead is within noise. During training, pairwise scoring makes the cost grow with `batch × symbols² × route_rounds`. CPU, `symbols=30`, `width=48`, batch=172, one forward+backward step:

| route_rounds | 0 | 3 | 8 |
|---|---|---|---|
| ms / step | 18.3 | 115.0 | 252.5 |

**中文** 效果（代数任务，6000 步收敛、三种子，两侧 `train_acc` 均为 1.000；下表是 2026-12-13 用当前代码逐格复跑后的**可复现值**）：

| 配置 | 留出指数准确率（均值 / 极差） | 8 跳链成功率（均值 / 极差） |
|---|---|---|
| `route_rounds=0`（稠密求和 + 辅助路由器） | 0.883 / 0.088 | 0.617 / 0.050 |
| `route_rounds=3`（神经元自路由） | 0.892 / 0.059 | 0.633 / 0.300 |
| 差值 | +0.009 | +0.016 |

两个差值都小于对应臂的种子极差，所以**本项目不宣称神经元自路由带来准确率提升**：它的主张是执行性质（每一步真正参与计算的连接由网络按输入自己选出，见 §7 的拓扑与干预测量）以及"+61.5% 参数不掉点"。完整数字见 [docs/neuron-self-routing-20261213.md](docs/neuron-self-routing-20261213.md) §6.1a 与 [docs/algebra-gln-numeric-20261213.md](docs/algebra-gln-numeric-20261213.md)。

**English** Effect (algebra task, 6000 steps to convergence, three seeds, `train_acc` = 1.000 on both arms;
the numbers below are the **re-measured, reproducible** ones as of 2026-12-13):

| Configuration | Held-out exponent accuracy (mean / range) | 8-hop chain success (mean / range) |
|---|---|---|
| `route_rounds=0` (dense sum-pooling + auxiliary router) | 0.883 / 0.088 | 0.617 / 0.050 |
| `route_rounds=3` (neuron self-routing) | 0.892 / 0.059 | 0.633 / 0.300 |
| difference | +0.009 | +0.016 |

Both differences are smaller than the seed range of either arm, so **this project claims no accuracy gain from
neuron self-routing**. What it claims is an execution property — the connections that actually participate in
each step are chosen by the network per input (§7's topology and intervention measurements) — plus
"no regression at +61.5% parameters". Full figures: [docs/neuron-self-routing-20261213.md](docs/neuron-self-routing-20261213.md) §6.1a and [docs/algebra-gln-numeric-20261213.md](docs/algebra-gln-numeric-20261213.md).

> **⚠️ 撤回说明（2026-12-13）** 本表此前写的是 0.873 / 0.567 → 0.892 / **0.717**，并把 chain8 的 **+0.150** 称作"本项目第一个能超出种子噪声的架构效应"。用发布版驱动逐格重跑后，18 个 held-out / chain8 / `op_acc` 数字只有 8 个逐位复现，没有任何一格三项全中；+0.150 变成 **+0.016**，就此**撤回**。线程数已被排除：位移最大的 seed 1 在 8 线程下两个臂分别回到 0.912 / 0.167 / 0.600 与 0.912 / 0.333 / 0.500，与单线程逐位相同、与发布值 0.882 / 0.500 / 0.500 与 0.882 / 0.500 / 0.750 不同，所以发布单元格属于一个已不存在的代码状态。详见技术报告 §6.1a 与 `docs/measurements/algebra-routing-recheck-20261213.json`。
>
> **⚠️ Retraction (2026-12-13)** This table previously read 0.873 / 0.567 → 0.892 / **0.717**, and called the
> **+0.150** on chain8 "the first architectural effect in this project that exceeds seed noise". Re-running the
> published driver cell by cell under the current code reproduces only 8 of the 18 held-out / chain8 / `op_acc`
> figures, and no cell on all three metrics; +0.150 becomes **+0.016** and is **retracted**. Thread count is
> excluded as the cause: seed 1, whose cells moved most, returns 0.912 / 0.167 / 0.600 and 0.912 / 0.333 / 0.500
> at 8 threads — identical to one thread, not to the published 0.882 / 0.500 / 0.500 and 0.882 / 0.500 / 0.750 —
> so the published cells belonged to a code state that no longer exists. See §6.1a of the technical report and
> `docs/measurements/algebra-routing-recheck-20261213.json`.

---

## 随仓库发布的模型 / Released checkpoints

**中文** 只有这两个代数模型随源码分发，它们对应上一节的两个对照臂，由同一配方训练（`--seed 0 --steps 6000`，16 个训练指数、3 个留出指数），差别只在 `route_rounds`。数值编码表已存入权重文件，加载后可直接推理。

**English** Only these two algebra models are distributed with the source. They are the two arms compared above, trained from one recipe (`--seed 0 --steps 6000`, 16 training exponents, 3 held-out ones) and differing only in `route_rounds`. The magnitude table is stored inside the weights, so a loaded model is directly usable.

| Checkpoint | `route_rounds` | GLN 参数 / params | Held-out | 8-hop chain |
|---|---|---|---|---|
| [`checkpoints/algebra-gln-dense`](checkpoints/algebra-gln-dense) | 0 | 40,617 | 0.824 | 0.600 |
| [`checkpoints/algebra-gln-neuron-routing`](checkpoints/algebra-gln-neuron-routing) | 3 | 65,594 | 0.912 | 0.800 |

```python
from geolognet import MixedProofReasoner

model = MixedProofReasoner.from_pretrained('checkpoints/algebra-gln-neuron-routing').eval()
print(model.config.route_rounds, tuple(model.symbol_values.shape))  # 3  (26, 24)
```

**中文** 重新生成这两个检查点（约几分钟，CPU）：

```bash
python -m tools.train_algebra_release
```

**English** Regenerate both checkpoints (a few minutes on CPU):

```bash
python -m tools.train_algebra_release
```

其余实验权重（主线传播、深链、参数下界等）仍不随源码分发，`outputs/` 已在 `.gitignore` 中排除。/ All other experiment weights (mainline propagation, deep chains, parameter floor) are still not distributed; `outputs/` is excluded via `.gitignore`.

---

## 实验结论与适用边界 / Results and limits

**中文** 结构化推理主线：当前等式/有向模型含 16,938 个 GLN 参数和 675 个路由器参数，三个种子通过同一套 1,280 道固定测试，覆盖等式、有向传递、二十跳链和分叉死路；离线审计验证了 19,394 个神经推导步骤与 1,920 条完整正例证明。合取/析取适配器（GLN 18,121 参数、路由器 707 参数）在三种子各自 240 道留出题目上完成全部正例证明、错误证明数 0。长链控制缺陷（5–7 跳上"目标不在自己知识集里却宣布完成"）已通过在真实执行轨迹上重标控制标签解决，按跳数分桶的 144 道链题每一桶都是 `clean_success` 1.000、`control_errors` 0。

**English** Structured-reasoning mainline: the current equality/directed model has 16,938 GLN parameters and 675 router parameters, and all three seeds pass the same fixed 1,280-problem set covering equality, transitivity, twenty-hop chains, and forked dead ends. An offline audit verified 19,394 neural derivation steps and 1,920 complete positive proofs. The conjunction/disjunction adapter (18,121 GLN parameters, 707 router parameters) completes every positive proof on 240 held-out problems per seed with zero false proofs. The long-chain control defect ("declaring completion although the goal is not in its own knowledge set", 34–60 of 60 problems at 5–7 hops) was fixed by relabelling control on the real execution trace: on the 144 chain problems bucketed by depth, every bucket is `clean_success` 1.000 with `control_errors` 0.

**中文** 深度上限：单次执行的深度被 26 个符号的字母表封死（二元链最多 12 跳，超表题目连输入都构造不出来）。`geolognet.mixed_memory` 用"分段续推 + 引理记忆"把上限移开——每段只问网络一个训练分布内的 ≤8 跳子题，结论写进记忆，下一段把引理当公理读回。权重与参数量不变，256 跳（513 个符号）串行链在证书独立复算下通过，耗时 1.26 秒，且每段成本恒定。结论一律取 `verify_certificate` 的复算结果，**不采用模型自报的 `proved`**。

**English** Depth ceiling: a single run is capped by the 26-symbol alphabet (a binary chain reaches at most 12 hops; longer problems cannot even be constructed). `geolognet.mixed_memory` moves that ceiling by segmenting the run and carrying state in a lemma memory — each segment asks the network a ≤8-hop sub-problem from the training distribution, writes its conclusion into `HierarchicalMemory`, and the next segment reads the lemma back as an axiom. With unchanged weights and parameter count, a 256-hop (513-symbol) serial chain passes independent certificate re-computation in 1.26 seconds at constant per-segment cost. Every conclusion below is taken from `verify_certificate`, **never from the model's own `proved` flag**.

**中文** 参数下界：把宽度缩到 1,136 个参数（现役的 1/16.6）后，训练域 1–8 跳链仍每桶 1.000，同一批极小检查点在 48/128/256 跳上的段数、读取数与耗时和 18,828 参数逐项相同。低于阈值时的失效形状是"什么都不证"（`positive_recall` 0.0）而非乱证（各档 `false_proof_rate` 0.0），且加大学习率与训练轮次救不回 564 参数档——这是容量墙，不是训练墙。

**English** Parameter floor: at 1,136 parameters (1/16.6 of the mainline model) the 1–8 hop chains still score 1.000 in every bucket, and the same tiny checkpoints match the 18,828-parameter model segment for segment on 48/128/256-hop runs in segments, reads, and time. Below the threshold the failure shape is "prove nothing" (`positive_recall` 0.0) rather than "prove nonsense" (`false_proof_rate` 0.0 at every width), and neither a larger learning rate nor more epochs rescues the 564-parameter model: this is a capacity wall, not a training wall.

**中文** ⚠️ **关于代数能力的一处更正。** 早期报告把"幂律代数链上 `strict` 全为 1.000"当作迁移能力的证据。这个结论是错的：当时规则的编码里直接包含了目标结论，模型可以把它抄回来。切断该通道（`consequent_input=False`）后 1.000 消失。改用固定温度的数值编码、并让模型自行提交结论之后，GLN 才真正自己产出变换：充分训练下对**从未作为操作数出现过的连续 6 宽指数带**达 0.933，桥接带 0.929，减法方向 16/16；算术合法性判定仍由工具侧给出，越界判断不是网络的能力。

**English** ⚠️ **A correction about the algebra claim.** An earlier report treated "`strict` = 1.000 on power-law algebra chains" as evidence of transfer. That was wrong: the rule encoding contained the target conclusion, so the model could copy it. Once that channel is cut (`consequent_input=False`) the 1.000 disappears. With a fixed thermometer value encoding and the model committing its own conclusion, the GLN genuinely produces the transformation: at 6000 training steps it reaches 0.933 on a **six-wide exponent band that never appeared as an operand**, 0.929 on a bridging band, and 16/16 on the subtraction direction. Arithmetic legality is still decided tool-side; recognising an out-of-range result is not a capability of the network.

**中文** 方法学教训，也是本仓库对自己结果的约束：泛化数字对训练步数极端敏感（同一配置 5000 步 0.089、6000 步 0.933），**单种子、单步数的结果一律不作为结论**；比较架构改动必须固定步数、固定数据划分并跑多个种子。本 README 中所有比较都遵循这一条。

**English** A methodological lesson that also constrains how this repository reports its own results: generalisation numbers are extremely sensitive to training steps (the same configuration gives 0.089 at 5000 steps and 0.933 at 6000). **A single seed at a single step count is never treated as a conclusion**; comparing architecture changes requires fixed steps, fixed data splits, and several seeds. Every comparison in this README obeys that rule.

**中文** 尚未覆盖的范围：等式/有向模型不含多前提证明、量词、否定或自然语言推理；混合逻辑实验只验证了多规则路由与神经满足度判断能够协作。`not_proved` 表示当前搜索未成功，**不是**逻辑否定证书；`budget_exhausted` 表示执行未完成。循环控制、回退与状态去重的贡献需要结合消融判断，不能仅由长链正确率推断。神经元自路由目前只在头级别（直接调用 `model.gln`）验证，尚未接入 `tools/infer_mixed_logic.py` 的文本入口。**对照实验已经出结果，而且是否定性的**：冻结拓扑臂在三种子下与学习臂打平（留出 0.883 对 0.892，chain8 0.600 对 0.633，均落在种子极差内），随机固定集合臂崩溃到 0.108，入度上限=2 按种子逐格对照：seed 0 明显张开（Jaccard 0.470 → 0.169、有效接收者 7.4 → 23.6）而留出与 chain8 逐位不变，seed 2 恰好相反（0.272 → 0.508，更难随输入变化）也同样逐位不变，seed 1 接收者增至三倍却掉 0.294 留出——链式增益一点没拿到，代价却真实存在；更直接的干预是 `tools/ablate_route_selection.py`——在推理期删掉全部选边，34 条留出答案**一条都不变**，而整段跳过路由块会掉 0.088 留出 / 0.125 chain8。也就是说，路由这块的价值来自它给每个槽位增加的循环重写，而不是来自"选哪些边"。因此当前的动态选择还没有被测出的因果作用：机制仍是项目的核心定位，但下一步的目标已从"让目的地随输入变化"（这一点已经成立，训练后 Jaccard 0.27–0.47，同配置未训练 0.77–1.00）改为"让选中的流量真正影响状态"，验收标准写在报告 §7.7：改动之后"删光边"必须比"照常选边"更差。

**English** Out of scope so far: the equality/directed model covers no multi-premise proofs, quantifiers, negation, or natural-language inference, and the mixed-logic experiments only show that multi-rule routing and a neural satisfaction judgement can cooperate. `not_proved` means the current search failed; it is **not** a certificate of negation. `budget_exhausted` means the run did not finish. The contribution of loop control, backtracking, and state deduplication must be judged with ablations rather than inferred from long-chain accuracy alone. Neuron self-routing is validated at head level (calling `model.gln` directly); the text entry point now honours the routing a checkpoint carries and accepts the four parameter-free switches (`--route-rounds/--route-fanout/--route-incoming-norm/--route-inbound-cap`), but the released checkpoints train only the GLN kernel, so a single-letter text proof still ends in a control error instead of displaying a routing gain. **The control experiments have landed, and they are negative**: the frozen-topology arm ties the learned arm across three seeds (held 0.883 vs 0.892, chain8 0.600 vs 0.633, both inside the seed range), the random-fixed-set arm collapses to 0.108, and an inbound cap that disperses the graph at one seed (destination Jaccard 0.470 down to 0.169, effective receivers 7.4 up to 23.6) and concentrates it at another (0.272 up to 0.508) reproduces the learned cell digit-for-digit in both, while the third seed loses 0.294 held-out. Capping therefore buys no chain gain and is not free. The sharper intervention is `tools/ablate_route_selection.py`: deleting every selected edge at inference leaves all 34 held-out answers unchanged, while skipping the routing block entirely costs 0.088 held and 0.125 chain8. The block therefore earns its place through the per-slot recurrent rewrite it adds, not through which edges it picks. The dynamic selection has no measured causal contribution yet: the mechanism stays the project's core positioning, but the target moves from making destinations vary (already true — Jaccard 0.27–0.47 trained against 0.77–1.00 for the same untrained configuration) to making the selected traffic actually reach the state, with the acceptance test written down in report §7.7 — after a change, "no edges" must be worse than "the learned edges".

---

## 复现实验 / Reproducing the experiments

**中文** 在 `dist-geolognet` 目录下运行，并把仓库根加入 `PYTHONPATH`（`tools/` 以包形式导入）。

**English** Run from `dist-geolognet`, with the repository root on `PYTHONPATH` (`tools/` is imported as a package).

```bash
# Windows PowerShell / Windows PowerShell
python -m tools.train_algebra_release                                        # released checkpoints
python -m tools.compare_algebra_routing --steps 1500,3500,6000 --seeds 0,1,2 # matched-budget routing grid
python -m tools.probe_algebra_arithmetic --exponents 24 --steps 6000         # gap-band generalisation
python -m tools.algebra_memory_chain --hops 4,8,16,32 --trials 40           # memory-carried chains
python -m tools.train_mixed_logic --seed 0 --problems 60 --held 80           # mainline propagation
```

`docs/README.md` 索引了每一篇实验报告及其对应的测量 JSON；报告中的每个数字都能用其"复现"小节的命令重新得到。/ `docs/README.md` indexes every experiment report together with its measurement JSON; each figure in a report can be regenerated by the commands in its reproduction section.

---

## 测试 / Running the tests

**中文** 测试只依赖标准库的 `unittest`（不需要 pytest）：

```bash
python -m unittest discover -s tests -t .
python -m tools.check_static
python -m tools.check_library_contract
```

**English** The suite uses only the standard-library `unittest` (pytest is not required):

```bash
python -m unittest discover -s tests -t .
python -m tools.check_static
python -m tools.check_library_contract
```

**中文** 当前状态：448 个测试全部通过（跳过项随可选依赖变化：装了 numpy 与 safetensors 时 1 个，即无 CUDA；缺 numpy 时 3 个）。`tests/test_neuron_routing.py`（47 项）锁定了自路由的关键不变量：默认关闭时不产生路由模块、每个源的出边数恰好等于 `route_fanout`、目标不重复且不以自环为主、梯度确实到达路由参数、`route_fanout > symbols` 报错、数值表随检查点往返且缺表时报错而不是静默用全零；另有固定集合对照臂（`frozen`/`random` 的目的地集合与输入无关、探针读数 Jaccard 恰为 1.0、入度上限只剪边不造边、边数达上限时逐位复现不设限输出）以及把 §7 已发表拓扑表钉在提交权重上的三条断言。`RouteWriteRuleTests` 再加 5 项，锁定写回开关：默认值同时关掉两条规则、非法开关组合被拒、归一化只压上下文而不改边集、`bounded` 写回限幅且无流量时是恒等、`bounded` 检查点可往返。`SelectionAblationArmTests` 再加 5 项，锁定推理期消融工具的 `shuffle` 臂真的在错配：整批调用不得把任何行自己的边集还给它、逐行打分必须继续换集合、`reset` 之后同一次游走可复现、参照只有一行时报错而不是静默恒等。`tests/test_library_regressions.py::ReleaseMetadataTest`（3 项）钉住发布元数据：包内版本、`pyproject.toml`、`CITATION.cff` 三处必须一致，变更日志必须有对应该版本的带日期小节，且包/工具/测试/工作流/文档里不得出现任何作者机器的绝对路径。另有 2 项锁定可选依赖缺失时降级必须可见：写盘时发出带缺失模块名的告警，读取 `.safetensors` 拿不到阅读器时抛出点名模块的错误。`CheckpointOverrideTests` 再加 9 项，把"哪些开关可以在加载时改"按是否改动参数集钉死：已发布的 `learned` 检查点可只靠复用同一组模块把 `route_rounds` 从 3 走到 6（66,301 个参数逐个张量不变、评分器确实执行 6 次），`route_fanout` 与 `route_incoming_norm` 同样不花参数；而关掉路由、改 `route_width`、改写回规则、改拓扑，或给 dense 检查点开路由，都在 `from_pretrained` 处被点名拒绝，不留给 `load_state_dict` 静默重初始化。深度证明侧再加 3 项：引理必须由轨迹支持——`commit_predicted=True` 时若网络没有从某条规则的节点提交它的结论，该段判 `segment_failed` 且一条引理都不写，证书不再把网络没做过的推导记在它名下。`TrainingSwitchTests` 再加 2 项，让训练工具本身能开路由：不传开关时 `route_rounds` 仍是 0（固定核），传 `--route-rounds/--route-fanout/--route-width/--route-incoming-norm/--route-inbound-cap` 时逐项落进 `MixedLogicConfig`——这是 "route0 vs route3 两臂对照" 能不能存在的前提。另有 2 项把空栈回退的新契约钉住：`BACKTRACK` 在空栈上被拒绝、计入 `refused_backtracks`、以 `not_proved` 收尾，且不替换成手写读取。

**English** Current state: 448 tests pass, with the skip count depending on optional dependencies (1 with numpy and safetensors installed, the CUDA case; 3 without numpy). `tests/test_neuron_routing.py` (47 tests) pins the invariants that matter for self-routing: no routing modules exist when the feature is off, every source gets exactly `route_fanout` destinations, targets are distinct and not self-centred, gradients really reach the routing parameters, `route_fanout > symbols` raises, and the magnitude table survives a checkpoint round-trip — with a loud error when it is missing rather than a silent all-zero table. The control arms are pinned too: `frozen`/`random` give score-independent destination sets, the probe reads them as Jaccard exactly 1.0, the inbound cap only prunes offered edges, and a cap that cannot bind reproduces the uncapped output bit-for-bit. Three further assertions pin the published §7 topology table to the weights that are actually committed. `RouteWriteRuleTests` adds five more, locking the write-rule switches: the defaults turn both rules off, invalid switch combinations are rejected, a norm bounds the context without editing the edge set, the `bounded` write is capped and acts as the identity without traffic, and a `bounded` checkpoint round-trips. `SelectionAblationArmTests` adds five more, locking the inference-time ablation tool's `shuffle` arm to genuine mispairing: a full-batch call may not return any row its own edge set, per-row scoring must keep moving off it, the walk must reproduce after `reset`, and a one-row reference must raise instead of quietly echoing. `tests/test_library_regressions.py::ReleaseMetadataTest` (3 tests) pins the release metadata: the package version, `pyproject.toml` and `CITATION.cff` must agree, `CHANGELOG.md` must carry a dated section for that version, and no machine-local absolute path may appear in the package, tools, tests, workflows or prose. Two further tests make an optional-dependency downgrade visible rather than silent: the writer warns with the name of the module that is actually missing, and reading a `.safetensors` file without a usable reader raises an error that names it. `CheckpointOverrideTests` adds nine, pinning which switches may change at load time by whether they touch the parameter set: the released `learned` checkpoint can be walked from 3 routing rounds to 6 by reusing the same five modules (all 66,301 parameters identical tensor by tensor, the scorer really executing six times), and `route_fanout` with `route_incoming_norm` are equally free; turning routing off, resizing `route_width`, changing the write rule or the topology, or enabling routing on the dense checkpoint is refused by name in `from_pretrained` instead of being answered by a silent reinitialisation. Three more cover the deep prover: a lemma now needs trace support, so under `commit_predicted=True` a segment whose network never committed a rule's conclusion from that rule's node ends `segment_failed` with no lemma written, and the certificate can no longer credit the network with a derivation it did not make. `TrainingSwitchTests` adds two, letting the training tool itself turn routing on: without the flags `route_rounds` stays 0 (the fixed kernel), and `--route-rounds/--route-fanout/--route-width/--route-incoming-norm/--route-inbound-cap` land in `MixedLogicConfig` one for one, which is what makes a "route0 vs route3" arm comparison possible at all. Two further tests pin the new empty-stack contract: a `BACKTRACK` there is refused, counted in `refused_backtracks` and ends the run as `not_proved`, with no handwritten read substituted.

---

## 项目结构 / Repository layout

```text
geolognet/      模型、循环执行器、领域适配器、记忆与生成接口
                Models, recurrent executor, domain adapters, memory, generation
tools/          训练、评测、审计与测量脚本
                Training, evaluation, audit, and measurement scripts
tests/          单元与接口回归测试（unittest）
                Unit and interface regression tests (unittest)
docs/           架构说明、实验报告与测量数据
                Architecture notes, experiment reports, measurement data
checkpoints/    随源码分发的两个代数模型（见 checkpoints/README.md）
                The two algebra models distributed with the source
.github/        Continuous integration workflow
```

---

## 文档 / Documentation

- [架构与执行框架 / Propagation framework](docs/propagation-framework.md)
- [神经元自路由技术报告 / Neuron self-routing technical report](docs/neuron-self-routing-20261213.md)（英文全文 / full paper-length report）
- [代数变换与神经元路由报告 / Algebra & routing report](docs/algebra-gln-numeric-20261213.md)
- [极小参数代数迁移（含更正声明）/ Tiny-parameter algebra transfer](docs/algebra-transfer-tiny-20261212.md)
- [混合逻辑路由 / Mixed-logic routing](docs/mixed-logic-20261212.md)
- [长链控制修复 / Long-chain control fix](docs/mixed-logic-control-20261212.md)
- [主线基准在路由下重训 / Mainline retrained under routing](docs/route-retrain-20261215.md)
- [深链与记忆承载 / Deep chains and memory](docs/mixed-logic-deep-memory-20261212.md)
- [因果语言模型 API / Causal LM API](geolognet/README.md)
- [文档总目录 / Documentation index](docs/README.md)

---

## 贡献 / Contributing

**中文** 见 [CONTRIBUTING.md](CONTRIBUTING.md)。简要规则：改动神经计算或执行语义的 PR 必须附测量数据；声称架构增益时必须给多种子、同步数的对照，单种子结果不接受；不要提交 `outputs/`。

**English** See [CONTRIBUTING.md](CONTRIBUTING.md). In short: a PR that changes neural computation or execution semantics must ship measurement data; a claimed architectural gain requires a matched multi-seed comparison, and single-seed results are not accepted; do not commit `outputs/`.

Bug reports and feature requests: [Issues](https://github.com/kevion2026/GeoLogNet/issues). Security issues: see [SECURITY.md](SECURITY.md). This project follows the [Contributor Covenant Code of Conduct](CODE_OF_CONDUCT.md).

---

## 许可证 / License

[MIT](LICENSE) — 与仓库中的实验数据、检查点使用同一许可证。/ The experiment data and the released checkpoints carry the same license as the code.

---

## 引用 / Citation

```bibtex
@software{geolognet,
  title  = {GeoLogNet: Recurrent Sparse Neural Propagation},
  author = {GeoLogNet contributors},
  year   = {2026},
  url    = {https://github.com/kevion2026/GeoLogNet},
  license = {MIT}
}
```
