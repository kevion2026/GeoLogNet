# Transformer 路由与 GLN 稀疏计算的协作模式

用户决定将路由模块全权交给 Transformer。本实现将它落实为标准库内置控制器：Transformer 决定所有离散动作，GLN 执行选中的稀疏边与神经计算。没有把上一轮专用于字母等式的辅助器满分结果当成通用控制器的能力证明。

```mermaid
flowchart LR
    Z[当前 GLN 工作状态] --> R[有界 Transformer 控制器]
    H[最近动作与已打开描述] --> R
    R --> A[硬动作与整数地址]
    A --> G[GLN 稀疏消息与循环更新]
    G --> Z
    G --> O[词表生成与输出模式门]
```

## 职责

`TransformerRouter` 是所有离散动作共享的骨干；各类动作只有各自的分类读出头，不保留 GLN 内的旧线性路由旁路。

| Transformer 控制 | GLN 执行 |
|---|---|
| 近期/身份/绑定/语义/树/跳转/扫描入口 | 维护地址图与合法集合 |
| 根节点、左/右分支、回退 | 在硬预算内打开指定描述 |
| 地址偏移、身份后继、绑定指针 | 读取选中的原文/加工后节点 |
| 专家选择 | 对证据条件状态执行选中专家 |
| 计划、绑定槽的读取/写入/保护/释放 | 更新指定神经槽及作用域快照 |
| 栈 keep/push/pop | 执行栈规则、记录空栈/溢出 |
| 复制源、语义索引写入桶 | 复制单个原文 token、提交当前节点 |

词表输出、连续生成/复制模式门和 stop head 仍是 GLN 的输出概率头，不属于历史地址选择。动作合法性、硬预算、因果约束、用户明确要求的 `scan_mode` 和显式外部覆盖属于执行约束；不会因非法动作或路由失败悄悄调用旧线性策略。诊断用 teacher forcing 和 `hard_action_overrides` 仍明确可用，外部覆盖带 `external=True` 标记。

## 有界控制器输入

每次动作输入：当前 GLN 状态、动作类型、传播通道、预算/阶段元数据、最近 `router_history` 个动作、当前路由允许打开的描述。

新默认：控制器宽度 32、1 层、2 heads、最近 8 个动作、最多 16 个描述 token。注意力上下文上限为 `1 + router_history + router_descriptor_tokens = 25`。每次决策只在这个因果快照里计算；没有完整 token 历史、全历史相似度矩阵或所有节点评分。没有额外 KV 序列持续增长。

动作记忆保存“动作类型 + 硬选择结果 + 通道”的编码，不携带一个不断递归展开的 Transformer hidden state。旧动作按固定容量移出；当前 token 的消息更新后再次调用控制器，允许改选路径。

树分支选择时输入当前节点及左右子节点的多个摘要槽。两个子描述的实际访问同时消耗共享 `discrete_route_budget`，没有给 Transformer 偷加一份不计账访存。若预算不够，不读取这些子描述，也不靠全局评分补救。此时某条远程路径可能不可达。

辅助的动作注意力权重只用于产生动作 logits；GLN 历史消息仍按二值边执行，不把这些权重拿来混合原文或历史向量。这是明确包含 Transformer 的协作架构，不宣称整体无注意力。

## 配置和检查点

```python
import torch
from geolognet import GeoLogNetForCausalLM, SparseGraphConfig

config = SparseGraphConfig(
    propagation_architecture="discrete",
    discrete_router="transformer",
    vocab_size=64, hidden_size=32, max_position_embeddings=128,
    cluster_count=4, expert_rank=8,
    discrete_channels=2, discrete_blocks=3,
    discrete_edge_budget=6, discrete_route_budget=64,
    summary_slots=2,
    router_width=16, router_heads=2, router_layers=1,
    router_history=4, router_descriptor_tokens=6,
)
model = GeoLogNetForCausalLM(config)
ids = torch.tensor([[2, 8, 3, 9]])
out = model(ids, labels=ids)
out.loss.backward()

model.eval()
prefix = model.prefill(ids[:, :2])
step = model.decode_step(ids[:, 2:3], prefix.cache)
print(step.discrete_trace.steps[0][0].router_calls)
```

新构造的 `SparseGraphConfig(propagation_architecture="discrete")` 默认使用 Transformer 控制器。根级 `propagation_architecture` 默认仍是兼容的 `legacy`，因此需要显式选择离散路径。已有配置文件没有 `discrete_router` 字段时，`from_dict/from_pretrained` 明确恢复 `linear`，保持旧检查点参数和预测函数。旧线性模式通过 `discrete_router="linear"` 保留作比较，不与新控制器自动混用。

控制器权重与 GLN 一起保存/加载；修改任一方参数、dtype 或设备都会使缓存版本失效。动作记忆保存在每个 batch 项自己的 `HardState.router_history` 中；mask 位置不推进记忆，试读复制独立元数据。完整前向、prefill、decode、generate 共用同一个 `step`，不另开推理专用路由实现。

## 训练与成本

```powershell
../.venv/Scripts/python.exe -m tools.train_discrete --router transformer --steps 100 --warmup-steps 50 --output outputs/cooperative-model
```

路径/槽动作监督现在直接更新 Transformer 骨干和对应分类头；无动作标签时，原来的实际 LM loss、detached advantage、baseline 和硬采样策略训练仍使用同一模型。选中节点的内容变换用普通反向传播，不能因为控制器是 Transformer 就宣称 argmax 可微。训练/部署仍分别使用硬采样与硬 argmax，收敛和两者的差距都需要实验。

本次实际运行 `--steps 4 --warmup-steps 2 --task lookup`，包含预热和 on-policy 更新，结果与新权重保存在 `outputs/cooperative-transformer-smoke`。仅证明训练入口、有限梯度与保存链路可运行，不是能力训练结果。先前形式化实验脚本显式保留 `linear` 配置以便复现历史结果；新通用控制器没有载入字母专用 2,403 参数辅助器的权重。

`StepTrace` 和生成记录额外报告 `router_calls`、累计输入 `router_tokens`、`router_max_context`、`router_attention_pairs`（各次上下文长度平方 × heads × layers）。这些开销与原文边、描述访问和树提交分开统计；绝不能只展示少数消息边而省略 Transformer 成本。

成本探针见[JSON](measurements/transformer-cooperation-20261209.json)，命令：

```powershell
../.venv/Scripts/python.exe -m tools.bench_transformer_cooperation --output docs/measurements/transformer-cooperation-20261209.json
```

CPU 单线程、宽度 32、16 个输入 token、未训练的一次参考测量：线性模式 forward 约 60.3 ms、decode 约 4.83 ms/token；协作模式 forward 约 260.7 ms、decode 约 15.85 ms/token。此小配置新增控制器为 8,733 参数，模型合计 93,416 参数。两模式随机策略/访问路径不同、参数也不同，不是严格等质量或等参数性能比较；测量不能外推吞吐结论。协作实现当前逐动作调用，GPU 路由分派、同阶段 batching 和算子融合尚未优化。

索引和树存储随历史增长，写入与跨会话重建沿用现有成本约定。控制器输入长度有上限不意味着任意历史都能以恒定预算定位；树深和反复探索仍受共享访问预算限制。

## 验证与当前边界

全库 236 项测试：235 通过、1 项因无 CUDA 跳过。新增测试覆盖所有动作经过共享 Transformer、旧路由头不被构造、各分类头/共享骨干监督梯度、硬索引与策略梯度分离、因果性、mask、动作记忆与试读隔离、预算和子描述计账、完整/缓存一致、保存加载、控制器版本失效及生成。成本探针的全量/缓存 logits 最大差为 0。

本轮完成的是正式协作机制和训练支持，没有进行通用语言或完整等式传递能力训练。上一轮“形式化专用辅助器 + 旧 GLN”的满分测试仍属于独立实验，不代表新内置控制器已经达到相同能力。
