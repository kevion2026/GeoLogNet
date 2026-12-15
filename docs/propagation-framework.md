# 多轮稀疏传播基础框架

`RecurrentPropagationFramework` 提供任务无关的多轮执行机制，代码位于 `geolognet/propagation_framework.py`。当前形式化推理适配器位于 `geolognet/iterative_propagation.py`，合取/析取适配器位于 `geolognet/mixed_logic.py`，完整推理、逐轮执行和暂停续跑共用这一框架。

核心分工：**GLN 计算状态与控制操作，Transformer 只找整数地址，执行器管理状态和资源。** 多次传播共享同一组神经参数，不按推理深度堆叠独立模型。框架本身不依赖 PyTorch，也不认识字母、等式、token 或真假答案。

## 一套执行流程

```mermaid
flowchart TD
    S[当前工作区和历史结论] --> C[GLN 控制决策]
    C -->|continue| R[地址路由器]
    R -->|整数地址| G[GLN 读取并计算]
    G -->|拒绝| S
    G -->|接受| W[追加因果节点并保存父工作区]
    W --> S
    C -->|backtrack| B[恢复父工作区及剩余候选]
    B --> S
    C -->|finish 或 stop| O[终止执行]
    C -->|继续但预算不足| U[未完成]
```

循环、回退、去重和预算在一个执行器中实现；领域适配器不能为完整前向、逐轮执行再分别写一套循环。GLN 选了错误操作时，框架不执行额外的手写求解回退：动作本身不合法（在空栈上回退）就拒绝该动作、记入 `trace.refused_backtracks` 并按“什么都没证出来”收尾；动作合法但结论自相矛盾（宣布完成却没有目标符号）则返回可见的 `control_error`。

## 公共组件

| 接口 | 用途 |
| --- | --- |
| `RecurrentPropagationFramework` | `start/step/advance/run` 公共执行入口 |
| `PropagationBudget` | 整次执行的读取、路由动作、轮数和栈深度上限 |
| `PropagationAction` | `CONTINUE/FINISH/BACKTRACK/STOP` 四个稳定动作 |
| `ControlDecision` | GLN 硬动作、标量置信度和可选领域名称 |
| `PropagationProposal` | GLN 是否接受读入证据，以及预测的新状态 |
| `PropagationWorkspace` | 当前状态、来源节点、路径索引和未尝试候选 |
| `PropagationSession` | 工作区栈、状态缓存、执行上下文、计数和终止状态 |
| `PropagationTrace` | 所有传播与资源计数；领域可扩展日志 |
| `PropagationAdapter` | 接入 GLN、地址路由、索引和因果提交的协议 |

路由返回值被框架检查为 `int` 或 `None`。不能把 `(地址, Transformer hidden)`、向量或注意力权重作为检索结果传入 GLN。控制和状态提议也必须使用规定的数据结构。

## 当前 GLN 入口

```python
from geolognet import IterativeProofReasoner, ProofFact

model = IterativeProofReasoner.from_pretrained(
    "outputs/iterative-propagation-20261212/seed-0"
)
session = model.start_reasoning(
    [ProofFact(0, 1, 1), ProofFact(1, 2, 1)],
    ProofFact(0, 2, 1),
)

model.advance_reasoning(session, rounds=1)
snapshot = session.fork()
result = model.run_reasoning(session)
same_result = model.run_reasoning(snapshot)
assert result == same_result
```

- `start_reasoning` 创建查询与不可变事实索引，不进行目标判断或推导。
- `advance_reasoning(session, rounds=k)` 最多再执行 k 轮。用完这次调用的 k 轮后仍可以是 `running`，不映射为终止状态。
- `run_reasoning` 从当前位置执行到模型终止或整次预算耗尽。
- `reasoning_result` 只接受已结束会话；中途读取最终结论会报错。
- `reason(facts, query)` 是上述入口的便利封装，仍走同一个执行器。

这些会话快照是**内存执行状态**，不是跨系统重启的稳定磁盘检查点。GLN 模型、控制头、Transformer 权重仍用 `save_pretrained/from_pretrained` 保存加载。训练工具的优化器恢复与推理会话是不同接口。

## 状态和资源语义

框架执行状态为 `running/completed/stopped/budget_exhausted/control_error`，不自带真假语义。当前证明适配器将 `completed` 映射为 `proved`，`stopped` 映射为 `not_proved`；后者仍不是逻辑否定证书。

预算只在 `start` 时创建，`step/advance/run/fork` 不重置已用轮数或读取量。快照分支继承已消耗预算，各自后续消耗需要独立计入实验成本；不能将试读分支称为免费计算。达到读取上限后，GLN 可以不再读取、直接输出已经完成的结论；没有完成时不能强迫它给真假答案。

通用适配器在打开分支描述之前调用 `session.charge_route(n)` 预留路由预算；返回 False 时不得继续访问。当前 GLN 的既有树路由器已自行执行等价的逐分支预算检查，框架另外检查最终计数。实际原文读取数保存在公共 `trace.reads`；当前适配器还保留历史实验的 `fact_reads`，两者逐题核对相等。描述读取、Transformer 注意力量和索引构建等领域成本仍单列，不能只报告外层轮数。

工作区及索引必须不可变或使用持久化更新：父工作区的剩余候选保存后，子分支不会原位修改它。`session.fork()` 复制栈、已见 ID 集合和日志，共享不可变状态/索引。GLN 的随机路由诊断使用会话私有 RNG 快照，试跑一个分支不会推进另一个分支的随机数。

当前 GLN 会话绑定创建时的模型对象、参数版本、配置、设备和 dtype。修改其中任一项后，续跑会报 stale session；不会把旧工作状态继续接到另一组参数上。此版本检查和旧缓存一样，不能可靠发现绕过计数器的直接 `.data` 写入。

## 领域扩展协议

| 适配方法 | 责任 |
| --- | --- |
| `control(session)` | 由 GLN 返回控制操作，不能放到地址 Transformer |
| `retrieve(session)` | 预算内返回一个整数地址或无地址 |
| `validate_address(session, address)` | 验证可见范围及当前工作区候选成员资格 |
| `infer(session, address)` | GLN 根据当前状态与读到的证据产生提议 |
| `remove(session, index, address)` | 返回更新后的持久化索引 |
| `commit(session, address, state)` | 追加带因果来源的新节点，返回整数 ID |
| `state_key(state)` | 为完整语义状态提供可哈希 ID，用于重复工作检测 |

增加 AND、绑定、作用域或多前提证明时，应扩展状态、提议、来源和 `state_key`，并训练相应 GLN 操作，复用底层执行循环。不能沿用二元关系的简单状态键后误合并不同上下文，新增领域能力需要独立的训练与验证。`geolognet/mixed_logic.py` 按这条约定接入：状态改为单调知识集、来源改为多父节点、`state_key` 含完整知识与目标，执行循环和预算记账未改动，详见[混合逻辑路由](mixed-logic-20261212.md)。

当前的 `ProofPropagationAdapter` 是首个实际适配器；`MixedProofAdapter` 是第二个，两者共用同一个 `RecurrentPropagationFramework`。`IterativeProofConfig` 与 `MixedLogicConfig` 是各自的领域/模型配置，基础循环使用独立的 `PropagationBudget`。旧 `SparseProofReasoner` 单工作区模型与 token 因果 LM 继续保留为兼容/对照，旧检查点不被静默改写。

## 验证和已知范围

[框架抽取验证](measurements/propagation-framework-verification-20261212.json)：使用已有三个训练检查点，逐项核对 3 × 1,280 次正式执行的结论、节点来源、读取地址、控制决策、回退、停止轮次和预算，全部保留原轨迹。新增的公共 `reads` 与原 `fact_reads` 相等；没有为抽取执行器重训或修改权重。诊断随机数改为会话私有，正式确定性执行不受影响。

测试还使用与字母/关系无关的元组状态适配器，验证基础循环不依赖当前领域。覆盖单轮与完整执行一致、暂停预算不重置、快照独立、模型/配置失效、地址 payload 拒绝、路由预留、非法控制操作显式失败和可见地址检查。

提交前检查：全库 277 项测试，276 通过，1 项因无 CUDA 跳过；其中 11 项专门检查公共框架和 GLN 接入。静态检查、标准库接口检查和新增文档本地链接检查通过。

能力结果仍只适用于[既有形式化测试](iterative-propagation-20261212.md)。把多轮执行做成基础框架是工程结构的提升，不是新增通用逻辑能力或自然语言能力的证据。
