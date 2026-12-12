# 文档目录

GeoLogNet 的当前推理入口是 `IterativeProofReasoner`。它在通用循环执行器上组合 GLN 推导、地址路由和工作区管理。建议先阅读架构说明，再查看对应实验及消融结果。

## 当前架构

| 文档 | 内容 |
| --- | --- |
| [多轮稀疏传播框架](propagation-framework.md) | 执行流程、会话、预算、适配器及扩展约定 |
| [多轮传播实验](iterative-propagation-20261212.md) | 学习控制、回退、重复状态处理和长链测试 |
| [GLN 与地址路由器](proof-cooperation-20261212.md) | 结构化事实、神经推导和职责隔离验证 |

这套实现的主要价值是将共享参数的神经推导组织成可暂停、可追溯、可约束资源的执行过程。通用执行器不包含具体逻辑规则；现有适配器的能力范围仍由表示、训练和测试决定。

## 训练与设计沿革

以下文档保留各阶段的设计与实验条件，不能视为当前版本的统一配置说明。

| 文档 | 阶段与用途 |
| --- | --- |
| [稀疏传播方案](sparse-neural-propagation-plan.md) | 初始离散路由与神经传播设计 |
| [固定稀疏主干备选](sparse-propagation-trainability.md) | 已撤回的替代设计，仅供比较 |
| [离散传播实现](discrete-propagation-implementation.md) | token 模式的离散状态与路由接口 |
| [离散路由训练](discrete-routing-training.md) | 动作监督、策略训练及目标对齐 |
| [等式传递实验](equality-experiment-20261209.md) | 早期 GLN 自主路径训练 |
| [辅助路由实验](equality-route-helper-20261209.md) | 早期专用 Transformer 路由辅助器 |
| [全动作协作控制器](transformer-cooperation-20261209.md) | 历史 token 控制器；职责范围不同于当前地址路由器 |
| [四类逻辑压力测试](strong-logic-transformer-20261209.md) | 混合规则训练结果及路由失败诊断 |

## 因果语言模型与性能

这些报告针对语言模型路径。其性能数字和质量结论与结构化证明实验分别解释。

| 文档 | 内容 |
| --- | --- |
| [语言模型 API](../geolognet/README.md) | 前向、生成、记忆、会话与配置 |
| [架构与成本](architecture-and-cost.md) | 专家布局、参数量、内存及延迟 |
| [Transformer 对照](transformer-baseline.md) | 等参数、等步数和等训练时间实验 |
| [专家更新](expert-update.md) | 更新幅度、门控和训练对照 |
| [神经传播实现](neural-propagation-20261209.md) | 结构化记忆、两跳读取和兼容性 |
| [工作区扩展](capability-architecture.md) | 绑定、作用域、内部迭代和结构验证 |
| [构思变量与检索](idea-variable.md) | 早期构思分支及两跳检索研究 |

## 审查与复现

- [代码审查](code-review.md)：历史版本的问题与修复。
- [标准库审计](library-audit-2026-12-05.md)：接口、因果性和实现缺陷检查。
- [框架回归数据](measurements/propagation-framework-verification-20261212.json)：三个检查点的确定性轨迹比对。

实验报告中的测试数量、硬件和配置属于对应版本。当前接口以源码及项目首页为准；复现实验时应使用报告记录的配置和训练条件。
