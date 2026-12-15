# 文档目录 / Documentation index

**中文** GeoLogNet 的当前推理入口是 `IterativeProofReasoner`（等式与有向传递）和 `MixedProofReasoner`（合取、析取
规则）。两者在同一个通用循环执行器上组合 GLN 推导、地址路由与工作区管理。建议先读架构说明，再看对应实验与消融。

**English** The current reasoning entry points are `IterativeProofReasoner` (equality and directed transitivity) and
`MixedProofReasoner` (conjunction and disjunction). Both combine GLN derivation, address routing, and workspace
management on one generic recurrent executor. Read the architecture note first, then the experiment it belongs to.

> **语言说明 / Language note**：项目级文档（README、CONTRIBUTING、CHANGELOG、SECURITY、CODE_OF_CONDUCT、
> checkpoints/README）为中英双语对照；下列实验报告按撰写当时的语言保留（多数为中文），未做翻译，以免改写研究正文
> 引入偏差。数字与结论以报告原文为准。
> Repository-level documents are bilingual. The experiment reports below are kept in the language in which they were
> written (mostly Chinese) and are deliberately not translated, so that rendering never alters a research claim. Figures
> and conclusions are authoritative in the original report.

---

## 当前架构 / Current architecture

| 文档 / Document | 内容 / Contents |
| --- | --- |
| [多轮稀疏传播框架 / Propagation framework](propagation-framework.md) | 执行流程、会话、预算、适配器及扩展约定 / execution flow, sessions, budgets, adapters, extension contract |
| [多轮传播实验 / Iterative propagation](iterative-propagation-20261212.md) | 学习控制、回退、重复状态处理和长链测试 / learned control, backtracking, duplicate states, long chains |
| [GLN 与地址路由器 / GLN and the router](proof-cooperation-20261212.md) | 结构化事实、神经推导和职责隔离验证 / structured facts, neural derivation, role isolation |
| [混合逻辑路由 / Mixed-logic routing](mixed-logic-20261212.md) | AND/OR Horn 规则、知识集状态、角色分离描述子与分阶段训练 |
| [混合逻辑控制修复 / Control fix](mixed-logic-control-20261212.md) | on-policy 控制标签、1–8 跳串行链课程、按跳分桶曲线与死读诊断 |
| [混合逻辑深度外推 / Depth extrapolation](mixed-logic-deep-memory-20261212.md) | 分段续推、引理记忆块、可复算证书与 256 跳链的成本曲线 |
| [极小参数与代数变换 / Tiny-parameter algebra](algebra-transfer-tiny-20261212.md) | 参数阶梯 18,828 → 1,136 仍全通、762 起断崖。**结论通道为抄写，1.000 不代表代数能力，见下条 / the conclusion channel was a copy; 1.000 is not algebraic ability — see the next row** |
| [GLN 自主代数变换与神经元路由 / GLN-produced algebra and neuron routing](algebra-gln-numeric-20261213.md) | 切断结论通道 + 温度计数值编码后 GLN 自身产出变换（held-out 0.90~0.93）；LemmaLedger 承载链式状态；无注意力神经元级稀疏转发的三种子配对网格；**第九节第 7 条含一处拓扑解释的撤回** |
| [神经元自路由技术报告 / Neuron self-routing technical report](neuron-self-routing-20261213.md) | **英文论文体全文**：机制形式化定义、与注意力/MoE 的结构差异（P1–P5）、参数与复杂度推导、配对实验、成本、四臂拓扑对照（已训练 / 同种子未训练 / 随机输入 / 幅值抹除，附目的地 Jaccard 与有效接收者）、固定集合与入度上限两个可证伪开关、**推理期删除选边集合的干预实验（§7.7：删光所有边，34 条留出答案一条不变）**、三处测量撤回（§6.1 表头的 chain8 增益、两处拓扑解释）、负结果与限制、复现命令 |
| [主线基准在路由下重训 / Mainline retrained under routing](route-retrain-20261215.md) | **端到端 2 臂对照**：同配方同种子只改 `route_rounds=0→3`，1–8 跳与 3 跳基准的成功率、读取数、路由动作数逐位相同；代价 +11,585 个 GLN 参数，4 干扰项桶读取 +0.80。`route_*` 训练入口与 `TrainingSwitchTests` 同轮补齐 / **an end-to-end two-arm comparison** where only `route_rounds` changes: every accuracy and effort figure reproduces digit for digit at +11,585 GLN parameters, with the four-distractor bucket reading 0.80 more |

这套实现的主要价值是把共享参数的神经推导组织成可暂停、可追溯、可约束资源的执行过程。通用执行器不含具体逻辑规则；
现有适配器的能力范围仍由表示、训练与测试决定。

The value of this implementation is that shared-parameter neural derivation becomes an execution process that can be
paused, traced, and budgeted. The generic executor contains no logic rules; the reachable capability of each adapter is
still bounded by its representation, training, and tests.

## 训练与设计沿革 / Historical design and training

以下文档保留各阶段的设计与实验条件，不能视为当前版本的统一配置说明。

These reports preserve the design and conditions of each stage; none is a description of the current default
configuration.

| 文档 / Document | 阶段与用途 / Stage and purpose |
| --- | --- |
| [稀疏传播方案](sparse-neural-propagation-plan.md) | 初始离散路由与神经传播设计 |
| [固定稀疏主干备选](sparse-propagation-trainability.md) | 已撤回的替代设计，仅供比较 |
| [离散传播实现](discrete-propagation-implementation.md) | token 模式的离散状态与路由接口 |
| [离散路由训练](discrete-routing-training.md) | 动作监督、策略训练及目标对齐 |
| [等式传递实验](equality-experiment-20261209.md) | 早期 GLN 自主路径训练 |
| [辅助路由实验](equality-route-helper-20261209.md) | 早期专用 Transformer 路由辅助器 |
| [全动作协作控制器](transformer-cooperation-20261209.md) | 历史 token 控制器；职责范围不同于当前地址路由器 |
| [四类逻辑压力测试](strong-logic-transformer-20261209.md) | 混合规则训练结果及路由失败诊断 |

## 因果语言模型与性能 / Causal language model and performance

这些报告针对语言模型路径，其性能与质量结论与结构化证明实验分别解释。

These reports cover the language-model path; their numbers are interpreted separately from the structured-proof
experiments.

| 文档 / Document | 内容 / Contents |
| --- | --- |
| [语言模型 API](../geolognet/README.md) | 前向、生成、记忆、会话与配置 |
| [架构与成本](architecture-and-cost.md) | 专家布局、参数量、内存及延迟 |
| [Transformer 对照](transformer-baseline.md) | 等参数、等步数和等训练时间实验 |
| [专家更新](expert-update.md) | 更新幅度、门控和训练对照 |
| [神经传播实现](neural-propagation-20261209.md) | 结构化记忆、两跳读取和兼容性 |
| [工作区扩展](capability-architecture.md) | 绑定、作用域、内部迭代和结构验证 |
| [构思变量与检索](idea-variable.md) | 早期构思分支及两跳检索研究 |

## 随仓库分发的模型 / Models distributed with the source

| 检查点 / Checkpoint | 说明 / Notes |
| --- | --- |
| [checkpoints/README.md](../checkpoints/README.md) | 两个代数臂（`route_rounds=0` 与 `3`）的配方、指标、局限与重新生成方式 |

## 审查与复现 / Review and reproduction

- [代码审查 / Code review](code-review.md)：历史版本的问题与修复。
- [标准库审计 / Library audit](library-audit-2026-12-05.md)：接口、因果性和实现缺陷检查。
- [框架回归数据 / Framework regression data](measurements/propagation-framework-verification-20261212.json)：三个检查点的确定性轨迹比对。
- [测量数据目录 / Measurements](measurements/)：每份报告的原始 JSON，文件日期与报告一致。

实验报告中的测试数量、硬件和配置属于对应版本。当前接口以源码及项目首页为准；复现时应使用报告记录的配置与训练条件。

Test counts, hardware, and configurations inside a report belong to that version. The current interface is defined by
the source and the top-level README; reproduce with the configuration recorded in the report.
