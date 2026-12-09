# 离散稀疏传播参考实现

日期：2026-12-09。范围：`dist-geolognet` PyTorch 库。根目录 Paddle 适配库和已有权重未修改。

已实现第一版的硬地址路由和神经内容传播，没有用固定窗口/静态遍历替换主路由。该实现用于开始训练与机制实验，尚未证明能接近稠密模型。

## 使用

```python
import torch
from geolognet import SparseGraphConfig, GeoLogNetForCausalLM

config = SparseGraphConfig(
    propagation_architecture="discrete",
    vocab_size=64, hidden_size=32, max_position_embeddings=256,
    cluster_count=4, expert_rank=16, stop_head=False,
    discrete_channels=4, discrete_blocks=3,
    discrete_edge_budget=16, discrete_route_budget=64,
)
model = GeoLogNetForCausalLM(config)
ids = torch.tensor([[2, 8, 33, 3, 8, 33]])
out = model(ids, labels=ids)
out.loss.backward()
print(out.discrete_trace.task_loss)  # 真正 LM loss；不是包含策略项的总优化量

model.eval()
prefix = model.prefill(ids[:, :3], prompt_length=3)
step = model.decode_step(ids[:, 3:4], prefix.cache)
print(step.discrete_trace.steps[0][0].addresses)
```

旧配置缺少架构字段时仍为 `legacy`，新模式构造时不创建旧 reasoner、retriever、workspace、NeuralMemory 或历史 `_sparse_mix` 路径。新模式需重新训练；不能把旧权重加载成相同模型。

## 已落地机制

- 局部 GRU 与深度因果卷积；独立通道消息变换、拼接、循环更新；读后硬专家选择。每通道/块当前执行一条二值消息边，单步总消息数上限为 `min(edge_budget, channels * blocks)`。
- 稳定 token 地址；有界身份索引和后继选择、绑定指针、学习语义桶入口、历史跳转、时间平衡树和扫描游标。远程树路径及入口由当前状态决策；树存储固定，查询路径可学习。
- 平衡森林采用二进制合并；每个描述包含 `summary_slots` 个向量，以有序 GRU 合并。打开所选树节点才读描述；不扫描全部历史评分。允许预算内返回父节点。
- 选中节点的 raw embedding 和已加工状态同时进入消息；下一块使用更新后的状态重新选地址。最后状态以新时间节点提交，旧节点不原位改写。
- 绑定硬写、释放、保护/解除保护，记录占用与使用时间；作用域有硬 push/pop、绑定快照、空栈/溢出状态；硬计划槽选择、更新与完成。释放绑定后原 token 节点仍在地址图中。
- 提示和回复状态分开递归写入；显式 `prompt_length` 冻结提示状态，正文工作状态继续更新。无边界时采用流状态。两者不做槽注意力。
- 硬复制源及生成/复制模式门。模式概率只混合词表生成与一个精确 token，不混合多个历史向量或复制源。
- 完整前向、prefill、decode 共用 `DiscretePropagation.step`。无效位置不读取、不写入、不推进 GRU/卷积/栈。参数、设备或 dtype 变化使缓存失效，需重建。
- `HardState.fork()` 和 `isolated_trial()` 提供因果试读隔离及随机数恢复。试读返回实际 trace，调用方必须将成本加入总账；默认训练入口没有隐式试读。

路由分类使用 categorical 硬采样/argmax，这是方案允许的动作分类；概率从不用于历史状态加权读出。当前原型每通道选择一个分支，不包含多分支软融合或 STE。

## 训练

```powershell
../.venv/Scripts/python.exe -m tools.train_discrete --steps 100 --warmup-steps 50 --output outputs/discrete
../.venv/Scripts/python.exe -m tools.evaluate_discrete --checkpoint outputs/discrete --examples 32 --distance 24 --output outputs/discrete/eval.json
```

`discrete_tasks.py` 提供随机位置检索、后继、指针链、赋值、遮蔽/嵌套、模和以及不应复制的负例。路径标签从构造任务的来源地址推导，不通过扫描历史向量取得。测试证明标签和执行规则可用，不证明模型已学会执行。

外部 JSONL 每行可包含 `input_ids`、可选 `labels`，以及可选 `actions`，例如：

```json
{"input_ids":[2,8,33,3,8,33],"labels":[-100,-100,-100,-100,-100,33],"actions":{"4":{"b0.c0.entry":4,"scope.action":0}}}
```

事件名可从 `out.discrete_trace.steps[b][t].actions` 查询。标签值可为一个动作 ID 或合法动作集合。`action_labels={(b,t): event_dict}` 默认只加监督损失；`teacher_force_actions=True` 在训练时显式强制合法动作，部署拒绝 teacher forcing。普通文本不传标签。

训练入口预热时使用 LM 内容损失、合法动作集合交叉熵和 baseline 训练；随后关闭路径标签和 teacher forcing，使用采样硬执行的实际 LM loss 训练策略。baseline 只读动作发生前的因果状态，输入 detach。每个早期动作使用后续所有有效 token 的 LM NLL 和作为 return-to-go，因此写入/语义索引/栈动作能收到延迟回报。策略项使用 detached advantage；内容项沿选中节点正常反向传播。

`out.loss` 是 LM + policy + value + action supervision（如有 stop head，再加 stop BCE）。策略项可能为负，不能把总量下降当成模型能力提升；分别报告 `task_loss`、验证准确率和证据召回。没有少读奖励，预算是硬约束。训练入口做有限梯度检查和裁剪，仍可能高方差或不收敛。

默认未强制的分类动作在训练中采样，评估中 argmax。动作标签只用于预热；未标注动作不伪造监督。默认语义桶写入也是硬动作，可通过未来任务回报学习。

## 预算与成本

`StepTrace` 记录入口/树访问、描述读、原文读、消息边、传播块、扫描地址、树写入、索引写入、状态异常及全部动作。跨通道/块/回退共享路由与边预算，重复访问按实际执行次数计数。扫描模式 `model(..., scan_mode=True)` 或 `prefill(..., scan_mode=True)` 延续硬游标；只报告真实读取地址，不宣称全文覆盖。

存储随历史增长，森林提交摊销 O(1)、最坏 O(log N) 次 GRU 合并。Python 元数据和逐 token/通道循环是参考实现的吞吐瓶颈，不能据固定消息数声称训练高效。路由预算不足时某些远程叶子不可达。

跨会话使用已有 `HierarchicalMemory.tokens/positions` 重建同一种加工状态和索引，仅导入小于请求 offset 的可见历史；淘汰后的内容不可恢复。每次刷新是 O(history)，在 `rebuild_tokens` 单列，不宣称常数刷新或跨请求结果与不断流完全一致。请求内使用缓存，无每步全历史复制。模型变化使版本化缓存失效，重建语义索引；不提供在线热迁移。和旧缓存一样，直接 `.data` 修改可绕过版本计数。

新模式中的专家采用硬单专家低秩残差，主要参数为 `cluster_count` 与 `expert_rank`；旧 `expert_layout/cluster_active/cluster_width`、两阶段软计划和 readout 配置只作用于 legacy。未实现分组 GPU 路由、环形历史缓存、无限历史、额外派生结论节点或多专家批量调度。旧 paragraph `boundaries` 在新模式明确拒绝；计划由硬动作管理。兼容生成接口传入的 `reasoned_prefix` 不作为新模式的计划来源，以 `prompt_length` 和共享因果转换管理提示状态。训练工具 `--resume` 加载模型权重继续训练，当前不恢复优化器状态。

## 验证与能力边界

测试覆盖内容与策略梯度分离、两动作精确期望梯度对照、延迟回报、合法多解监督、远程已知树路径、读后重路由、精确证据隐状态干预、加工后写回、预算/因果/mask、缓存一致性、槽保护/栈边界、试读隔离、保存加载、生成及会话淘汰重建。

本次全库检查：213 项测试，212 通过，1 项因无 CUDA 跳过；旧路径 9/9 不变量组、静态检查和库接口检查通过。训练入口进行短程预热/策略更新冒烟验证，临时模型自动清理，没有修改现有权重。

`tools.evaluate_discrete` 比较正常策略、随机动作、禁用历史图消息和扫描模式；支持不同 seed、距离、链长、深度。记录答题 NLL/准确率、证据召回、重复读、全部前向访问和提交成本。`no_history_reads` 禁用图消息，循环状态与槽仍存在，不能当作移除所有记忆。随机动作包含控制/专家等动作的随机化，属于整体策略对照。

未训练的成本/接线报告见 [JSON](measurements/discrete-propagation-20261209.json)。样本很少，只用于检查报告链路与硬预算，不作统计能力结论。多种子收敛、真实 LM 数据、长度/链长外推、路径监督削减、参数/训练时间匹配的稠密参照及峰值内存比较仍需正式训练实验。严格稀疏已经体现在执行路径中，能力接近程度尚未证明。
