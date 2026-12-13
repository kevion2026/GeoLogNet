# GeoLogNet

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-informational)
![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-ee4c2c)
![Tests](https://img.shields.io/badge/unittest-406%20passed-brightgreen)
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

**中文** 在发布的训练模型上实测路由拓扑（`symbols=26`、`route_fanout=4`、88 条真实训练转移、逐轮捕获；`tools/probe_route_topology.py`）：

| 轮次 | 每个样本到达的目标数 | 全批有入边的神经元 | top-6 占全部入边 | 自环 | 打分离散度 | 入选边界间隔 |
|---|---|---|---|---|---|---|
| 0 | 7.28 / 26 | 8 / 26 | 0.927 | 4.0% | 1.135 | 0.212 |
| 1 | 7.25 / 26 | 8 / 26 | 0.953 | 4.0% | 1.409 | 0.318 |
| 2 | 7.30 / 26 | 8 / 26 | 0.927 | 4.2% | 1.432 | 0.253 |
| *未训练（同样输入）* | 5.00 / 26 | 5 / 26 | 1.000 | 3.8% | 0.101 | 0.025 |
| *未训练（随机输入）* | 4.81–6.28 / 26 | 6–7 / 26 | 0.996–1.000 | 3.8–4.0% | 0.103–0.109 | 0.024–0.042 |

两点结论。其一，扇出预算没有被自环吃掉（自环约 4%，机制确实把消息发给别的神经元）。其二，**流量高度集中在少数枢纽（8/26 个接收者，top-6 占 93%）——但这个集中不是训练学来的**：同一配置未训练的核收到同样输入时只喂给 5 个神经元（top-6 占 1.000），喂随机状态时同样塌成 6–7 个。未训练时打分场几乎是平的（离散度 0.10、入选边界间隔 0.02），`topk` 因此退化成"按序号取前几个"；训练把离散度抬高约 11 倍、接收者从 5 个提升到 8 个，但没有逃出小集合。所以链式增益应归因为**在一条大致固定的稀疏骨干上做带权重的分阶段汇聚**，而不是内容寻址的两两通信。

> **⚠️ 本节早先版本的结论已撤回。** 原文称"未训练时 26 个神经元全部参与、top-6 只占 30%，因此集中是训练的结果"。那条对照是在**不同字母表规模**（`symbols=30`）上、用**不同的分母**（逐样本而非全批）测的，用现在这个已提交的探针无法复现。补齐同配置对照后结论相反：未训练核比训练后的核更集中。方法与数据见[技术报告 §7](docs/neuron-self-routing-20261213.md)。

给每个目标加容量或多样性约束、以及"固定拓扑/随机子集"两个对照臂，都是自然的下一步，本项目尚未做。

**English** Routing topology measured on the released trained model (`symbols=26`, `route_fanout=4`, 88 real training transitions, captured per round; `tools/probe_route_topology.py`):

| Round | Destinations reached per sample | Neurons with any incoming edge (batch) | Share of incoming edges taken by top 6 | Self-loops | Score dispersion | Selection margin |
|---|---|---|---|---|---|---|
| 0 | 7.28 / 26 | 8 / 26 | 0.927 | 4.0% | 1.135 | 0.212 |
| 1 | 7.25 / 26 | 8 / 26 | 0.953 | 4.0% | 1.409 | 0.318 |
| 2 | 7.30 / 26 | 8 / 26 | 0.927 | 4.2% | 1.432 | 0.253 |
| *untrained, same inputs* | 5.00 / 26 | 5 / 26 | 1.000 | 3.8% | 0.101 | 0.025 |
| *untrained, random inputs* | 4.81–6.28 / 26 | 6–7 / 26 | 0.996–1.000 | 3.8–4.0% | 0.103–0.109 | 0.024–0.042 |

Two conclusions. First, the fan-out budget is not wasted on self-loops (about 4%), so the mechanism really does pass messages between distinct neurons. Second, **traffic is highly concentrated on a few hubs (8 of 26 receivers, top six holding 93%) — but that concentration is not learned**: an untrained kernel of the same configuration fed the same transitions routes into just 5 neurons (top-6 share 1.000), and so does one fed random states. Before training the score field is nearly flat (dispersion 0.10, boundary margin 0.02), so `topk` degenerates into "take the lowest indices"; training raises dispersion roughly 11× and lifts receivers from 5 to 8, but never escapes the small set. The chain gain is therefore attributable to **weighted staged aggregation over a largely fixed sparse backbone**, not to content-addressed pairwise communication.

> **⚠️ The earlier version of this section is withdrawn.** It stated that an untrained kernel of the same configuration used all 26 neurons with its top six taking 30%, and concluded that concentration was trained behaviour. That control was measured on a different alphabet size (`symbols=30`) and with a different denominator (per-sample rather than per-batch), and it does not reproduce under the committed probe. With the matched control the conclusion reverses: the untrained kernel is *more* concentrated than the trained one. Method and data: [technical report §7](docs/neuron-self-routing-20261213.md).

Per-destination capacity or diversity terms, and the frozen-topology / random-subset control arms, are the obvious next steps and are not done here.

**中文** 代价：推理时（batch=1）开销在噪声范围内；训练时的成对打分使成本随 `batch × symbols² × route_rounds` 增长。CPU、`symbols=30`、`width=48`、batch=172 上一次前向+反向：

| route_rounds | 0 | 3 | 8 |
|---|---|---|---|
| 每步耗时 | 18.3 ms | 115.0 ms | 252.5 ms |

**English** Cost: at inference (batch=1) the overhead is within noise. During training, pairwise scoring makes the cost grow with `batch × symbols² × route_rounds`. CPU, `symbols=30`, `width=48`, batch=172, one forward+backward step:

| route_rounds | 0 | 3 | 8 |
|---|---|---|---|
| ms / step | 18.3 | 115.0 | 252.5 |

**中文** 效果（代数任务，6000 步收敛、三种子，两侧 `train_acc` 均为 1.000）：

| 配置 | 留出指数准确率（均值 / 极差） | 8 跳链成功率 |
|---|---|---|
| `route_rounds=0`（稠密求和 + 辅助路由器） | 0.873 / 0.088 | 0.567 |
| `route_rounds=3`（神经元自路由） | **0.892** / **0.030** | **0.717** |

单步准确率视为持平（+0.019 落在种子噪声内），但**最差种子从 0.824 抬到 0.882、极差从 0.088 收到 0.030**；多步串联 **+0.150**，且两组区间基本不重叠——这是本项目第一个能超出种子噪声的架构效应。完整数字见 [docs/algebra-gln-numeric-20261213.md](docs/algebra-gln-numeric-20261213.md)。

**English** Effect (algebra task, 6000 steps to convergence, three seeds, `train_acc` = 1.000 on both arms):

| Configuration | Held-out exponent accuracy (mean / range) | 8-hop chain success |
|---|---|---|
| `route_rounds=0` (dense sum-pooling + auxiliary router) | 0.873 / 0.088 | 0.567 |
| `route_rounds=3` (neuron self-routing) | **0.892** / **0.030** | **0.717** |

Single-step accuracy is a wash (+0.019 is inside the seed spread), but the **worst seed rises from 0.824 to 0.882 and the range narrows from 0.088 to 0.030**; multi-step chaining gains **+0.150** with barely overlapping intervals — the first architectural effect in this project that exceeds seed noise. Full figures: [docs/algebra-gln-numeric-20261213.md](docs/algebra-gln-numeric-20261213.md).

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

**中文** 尚未覆盖的范围：等式/有向模型不含多前提证明、量词、否定或自然语言推理；混合逻辑实验只验证了多规则路由与神经满足度判断能够协作。`not_proved` 表示当前搜索未成功，**不是**逻辑否定证书；`budget_exhausted` 表示执行未完成。循环控制、回退与状态去重的贡献需要结合消融判断，不能仅由长链正确率推断。神经元自路由目前只在头级别（直接调用 `model.gln`）验证，尚未接入 `tools/infer_mixed_logic.py` 的文本入口。上一节的枢纽集中也未处理：没有对每个目标设容量或多样性约束，而且"冻结拓扑"与"随机子集"两个对照臂尚未跑——由于集中现象在初始化就存在，这两个实验是判断**可学习的选择本身**是否有效的关键，目前不能宣称增益来自学习到的路由图。

**English** Out of scope so far: the equality/directed model covers no multi-premise proofs, quantifiers, negation, or natural-language inference, and the mixed-logic experiments only show that multi-rule routing and a neural satisfaction judgement can cooperate. `not_proved` means the current search failed; it is **not** a certificate of negation. `budget_exhausted` means the run did not finish. The contribution of loop control, backtracking, and state deduplication must be judged with ablations rather than inferred from long-chain accuracy alone. Neuron self-routing is validated at head level (calling `model.gln` directly) and is not yet wired into the text entry point `tools/infer_mixed_logic.py`. The hub concentration above is also unaddressed: no per-destination capacity or diversity term is applied, and the frozen-topology and random-subset control arms have not been run. Because the concentration is already present at initialisation, those two experiments are what would establish whether the *learnable* selection contributes anything; until then the gain cannot be credited to a learned routing graph.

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

**中文** 当前状态：406 个测试全部通过（1 个跳过）。`tests/test_neuron_routing.py` 锁定了自路由的关键不变量：默认关闭时不产生路由模块、每个源的出边数恰好等于 `route_fanout`、目标不重复且不以自环为主、梯度确实到达路由参数、`route_fanout > symbols` 报错、数值表随检查点往返且缺表时报错而不是静默用全零。

**English** Current state: 406 tests pass (1 skipped). `tests/test_neuron_routing.py` pins the invariants that matter for self-routing: no routing modules exist when the feature is off, every source gets exactly `route_fanout` destinations, targets are distinct and not self-centred, gradients really reach the routing parameters, `route_fanout > symbols` raises, and the magnitude table survives a checkpoint round-trip — with a loud error when it is missing rather than a silent all-zero table.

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
