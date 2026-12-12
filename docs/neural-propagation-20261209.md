# 神经传播实现与验证（2026-12-09）

范围：独立 PyTorch 库 `dist-geolognet`。根目录 Paddle 适配版未同步；既有模型权重未修改。

## 计算规则

普通 LM：没有提示边界时，前向和增量路径均持续更新 reasoner。
提示回复：传入 `prompt_length` 或 `reasoned_prefix` 后，初始提示计划固定；正文更新输出状态、工作区、绑定、软栈、覆盖和回复摘要。
生成器显式采用后一种模式。`prefill` 的边界参数必须与训练一致。

固定提示下，提示摘要只接收提示位置，回复摘要只接收正文位置；两者不再重复读取同一份累计均值。
逐位置预训练保留原来双循环摘要的计算，避免在没有边界时假定提示/正文角色。

## 稀疏传播

局部激活先屏蔽非法候选，选择中心，再按原始 token 地址扩展，最后与有效集合相交。
空集合返回零消息且反向有限。默认对激活集合使用 softmax，选中边的权重可学习；top-k 成员选择不可微。
旧的均值块候选缺少文本邻接契约，因此块读出不再沿任意候选轴扩展。

## 结构化记忆

每个完成块通过共享 GRU 按顺序编码，保留上下文向量、原始 token ID、多 key、多 summary。
父节点从相邻叶摘要构建，带子槽位置特征。只有所有子节点完成后，父节点才可读。

第一跳：从已提交父节点和末尾未成组叶节点构造有界候选，再神经评分、选择和传播。
第二跳：读取被选父节点的子叶，或选中叶的相邻连接，用更新查询重新评分。
单跳或总预算只有 1 时直接读叶，保证仍能访问原文 token。

第二跳可以打开第一跳未评分的叶节点，而不是只在原集合重排。它当前只跟随父子和相邻块连接，尚无学习到的任意语义长边。
选择叶后才读取其原文向量；token 分布按原始 ID scatter-add，与词表/工作区分布门控混合。

预算含义：

- 两跳合计的非填充节点评分数不超过 `retrieval_max_spans`。
- 两跳读取的摘要节点数合计不超过 `retrieval_read_spans`。
- 原文 token 打分候选上限是 `retrieval_read_spans * leaf_tokens`；激活 token 数不超过 `exact_read_tokens`。
- `memory_read` 返回节点地址、评分量、读取量与复制分布；生成记录同步这些计数。
- 第二跳训练时始终计算，由软门控制贡献；这里没有声称软门跳过了计算。

## 会话与缓存

未变化的已完成叶块复用编码，变化的尾块重新编码。缓存由弱引用关联会话，并检查参数身份、版本、设备与 dtype；训练不使用脱离梯度的会话缓存。
会话增长或淘汰时只保留仍在当前快照里的块。直接通过 `.data` 改权重不会可靠推进 PyTorch 版本计数，使用正常 optimizer、`load_state_dict` 或 `no_grad` 原位更新。

当前请求完成块采用主干残差信号；跨会话叶采用相同记忆编码器处理 token 嵌入。两者尚未通过显式跨视图对齐训练证明等效。
会话变化时会重新组装 key/summary/evidence 银行及父摘要；省掉的是未变化叶的神经重编码，不是所有 O(历史长度) 快照开销。
请求缓存预分配叶存储，解码只写新完成块。移除了每步增长的 reasoner 前缀副本，但整体请求缓存仍随上下文长度增长。

## 兼容和消融

新配置默认 `structured_memory=True`、`propagation_chunk=64`。
旧配置缺少字段时保持 `structured_memory=False`、`propagation_chunk=0`，避免加载后创建随机记忆参数。
若要迁移旧权重到新记忆路径，必须显式改配置并训练新增参数。

输出 GRU 可以通过 `output_recurrence=False` 消融；工作区、两跳和结构化记忆也可分别关闭。
没有依据结构测试直接删除软栈或工作区；是否保留需要等算力训练后的留出评测。

## 验证命令

在 `dist-geolognet` 运行：

```powershell
../.venv/Scripts/python.exe -c "import torch,unittest; torch.set_num_threads(1); r=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('tests')); raise SystemExit(not r.wasSuccessful())"
../.venv/Scripts/python.exe -m tools.audit_invariants docs/measurements/neural-propagation-invariants-20261209.json
../.venv/Scripts/python.exe -m tools.check_library_contract
../.venv/Scripts/python.exe -m tools.bench_neural_propagation --output docs/measurements/neural-propagation-cost-20261209.json
```

结构测试覆盖因果性、增量一致性、掩码、梯度、父叶读出、原文复制、预算、会话版本失效及淘汰。
成本工具做前向/反向与缓存解码，无 optimizer 更新；随机初始化 loss 不能解释为能力结果。

最终验证：196 项测试运行，195 项通过、1 项无 CUDA 跳过；9/9 不变量组通过；静态检查 clean；公开接口/示例检查 consistent。
测试包含新模块参数的有限非零梯度，以及查询分块前后的输出、梯度一致性。

独占该组测量的 CPU 单线程小配置（hidden=64、batch=2、长度=64、3 次取中位数）：

| 路径 | 前向+反向 ms | 缓存解码 ms/token |
| --- | ---: | ---: |
| 均值记忆 | 364.78 | 3.34 |
| 新神经记忆 | 405.52 | 4.27 |
| 新记忆单跳 | 385.25 | 3.72 |
| 关闭工作区 | 80.57 | 2.95 |
| 关闭输出 GRU | 390.49 | 4.19 |
| 局部边激活 | 396.10 | 4.43 |

新记忆在此配置增加约 11% 前后向时间和 28% 单 token 时间。关闭工作区的巨大成本变化说明它是后续优化重点，不能据此断定应该删除：该实验没有训练后质量比较。微基准存在运行波动，不外推到 GPU、长上下文或生产吞吐。
各臂完整前向/缓存 logits 最大误差不超过 1.91e-6。原始配置与数据见 `measurements/neural-propagation-cost-20261209.json`。

## 尚未解决的研究项

当前只使用父/叶两层；第一跳的候选仍是近期加均匀锚点，存在召回遗漏。没有无限长、恒定成本、完整召回的保证。
尚未实现跨层语义近邻路由、环形请求缓存、无限位置编码或专家分组内核。
硬选择成员、有限绑定槽、软栈精度及离散构思训练仍需专门实验。
开放写作、数学与代码能力必须在训练后用未见任务、等 token/等时间和多 seed 消融衡量。
