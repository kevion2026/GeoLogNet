# GLN 自己做代数变换：数值编码与记忆承载验证（2026-12-13）

## 为什么做这件事

上一阶段 `docs/algebra-transfer-tiny-20261212.md` 报告的 1.000 代数迁移率，经代码取证后判定
**不能算作 GLN 的代数能力**：`MixedGLN.transition_inputs` 把结论符号本身
（`_one_hot(node.consequent)`）作为第 4 个通道喂进网络，而 `MixedProofAdapter.infer` 只做
`derived != node.consequent` 的否决，最终提交的仍是 Python 写死的 `node.consequent`。结论头是在抄输入。
本文记录切断这条抄写路径后的真实结果。

## 一、架构开关（`geolognet/mixed_logic.py`）

| 字段 | 默认 | 作用 |
|---|---|---|
| `consequent_input` | `True` | 置 `False` 隐藏结论通道，答案不再出现在输入里 |
| `commit_predicted` | `False` | 置 `True` 提交网络自己的 `derived`，而非规则的 consequent |
| `symbol_identity` | `0` | 自由学习的符号身份嵌入宽度 |
| `value_channels` | `0` | 每符号的**数值**特征宽度（温度计）；0 时完全保持旧的 4 通道输入 |

默认值全部保持旧行为：`tests.test_mixed_logic + tests.test_mixed_memory +
tests.test_algebra_transfer` **Ran 79 OK**，`tools/check_static.py` → `clean`，
18,828 旧权重照常加载，24 跳链 `proved / verified True / reads 51`。

## 二、身份嵌入不够：槽位身份 = 查表

`tools/train_algebra_gln.py`（自由嵌入 + 隐藏结论通道）实测输入张量为
`coordinates (1,36,4)`、非零元素仅 0/1、`metadata [0,1,0,1,1]`，张量中出现的数字集合是 `{0.0, 1.0}`
——**指数 14、增量 3、结果 17 都不在输入里**。

字母表扫描（4000 步后记住的条数）：

| 指数个数 | 训练对数 | 记住条数 | 准确率 |
|---|---|---|---|
| 4 | 24 | 17 | 0.71 |
| 8 | 48 | 18 | 0.38 |
| 16 | 96 | 21 | 0.22 |
| 24 | 144 | 24 | 0.17 |

记住的绝对条数几乎不随样本增长，loss 自第 500 步冻结在 2.9960。梯度非零
（`identity / context / consequent_head` 范数 5e-3～9e-2），不是死锁，是退化解。

MLP 对照（同一 one-hot 输入、同一切分）：

| 编码 | train | held-out 指数 | held-out 运算 |
|---|---|---|---|
| one-hot 槽位 | **1.000**（loss 精确 0.0） | **0.000** | **0.000** |

**one-hot 身份只能背表：任何模型在此编码下都能满分，换没见过的指数立刻归零。**

## 三、换成温度计编码：值域内真的会算

`tools/train_algebra_numeric.py` 把符号身份换成**固定温度计**：值 v 的槽位在通道 0..v 取 1，
"多大"变成可数的量而非名字。三种子（exponents=24，`gln_width=48`，`message_rounds=3`，
`identity=0`，`consequent_input=False`，`commit_predicted=True`，GLN 自身 41,001 参数）：

| 种子 | train | held-out 指数 | held-out 运算 (n=8) |
|---|---|---|---|
| 0 | 0.984 | **0.902** | 0.250 |
| 1 | 1.000 | **0.927** | 0.125 |
| 2 | 1.000 | **0.927** | 0.125 |

`legality = 1.000` 全对（越界判定仍在工具侧，这是有意保留的边界）。

## 四、判别探针：算术证据 + 明确的失败边界

`tools/probe_algebra_arithmetic.py`（seed 0，`steps 6000`，loss 精确 0.0）：

**错误谱**——held-out 操作数 n=41、acc 0.829，全部 7 个错误偏移为 **+1（5 次）/ +2（2 次）**，
没有一次负偏移或大偏移。背表没有理由只错 ±1；温度计计数跨边界会。
→ 值域内的泛化是**累加器行为**。

**外推**——只用 0..11 作操作数训练，再问 12..23：

| 测试面 | n | acc | 错误偏移 |
|---|---|---|---|
| 训练过的 0..11 | 90 | 1.000 | 无 |
| 从未见过且更大的 12..23 | 74 | **0.000** | 全为负，-1 … -13 |

预测系统性偏小、向训练上界塌陷。**它学到的是值域内可组合的 `e -> e+k`，不是无界规则。**

## 五、记忆块承载链式状态

`tools/algebra_memory_chain.py`：每步派生符号 `LemmaLedger.record(Lemma(...))`，
**下一步的操作数用 `list(ledger.lemmas.values())[-1].symbol` 从账本读回**，链式状态只存在于记忆里。
参照组把状态放在 Python 局部变量。操作只从**当前合法**的运算中采样（早期版本遇到非法操作直接
`break` 且仍记为成功，导致 4/8/16 跳报出 0.825/0.775/0.800 的虚高值，已修正并重算）。

seed 0，trials=40：

| 目标跳数 | 变量参照 reach | 记忆账本 reach | 平均实际跳数（变量 / 账本） | 账本 lemmas | tokens | position |
|---|---|---|---|---|---|---|
| 4 | 0.800 | **0.850** | 3.55 / 4.40 | 3.92 | 23.6 | 22.6 |
| 8 | 0.650 | **0.700** | 5.97 / 7.17 | 5.78 | 34.7 | 33.7 |
| 16 | 0.725 | 0.625 | 12.65 / 12.12 | 7.33 | 44.0 | 43.0 |
| 32 | 0.800 | 0.600 | 27.10 / 22.62 | 9.85 | 59.1 | 58.1 |

开销随引理数近似线性（每条引理约 6 token）。短链账本略优、长链账本更差，但两组共用同一
`Random(seed+1)` 却因状态来源不同而轨迹发散，**不是配对比较**，不能据此断言"记忆本身导致退化"。
可确认的是：记忆块确实能独立承担跨步状态，16/32 跳链全程无需 Python 变量。

## 六、差一错误与修正

第三节的温度计写作 `index <= value`，即**值 v 得到 v+1 个 1**。于是操作数贡献 e+1、增量贡献 k+1，
相加得 e+k+2，而正确答案的槽位只有 e+k+1 个 1 —— **必然偏高 +1**。实测错误谱正是这个形状：
7 个错误全部为 +1/+2，无负偏移。改为严格 `index < value`（恰好 v 个 1）后：

| | 修正前 | 修正后 |
|---|---|---|
| held 操作数 acc | 0.829 | **0.902** |
| 错误偏移 | +1 ×5, +2 ×2（全正） | -2 ×2, -1 ×1, +2 ×1（对称） |
| 9000 步 held-out 指数 | 0.902 | **0.927** |

## 七、局部插值判别：对第三节高估的修正

`tools/probe_algebra_gaps.py`。第三节的散点留出（1,5,9,13…）每个留出值两侧都有训练过的邻居，
**任何局部插值器都能拿高分**。改成连续挖洞：

| 切分 | 留出带宽度 | 训练面 acc | **留出 acc** | 错误偏移 |
|---|---|---|---|---|
| 散点 `%4==1` | 1（隔 3） | 1.000 | 0.927 | 小 |
| 桥接 12..15 | 4 | 1.000 | **0.893** | -1 ×2, +1 ×1 |
| 中间挖洞 9..14 | 6 | 1.000 | **0.089** | +1 ×13, +2 ×20, +3 ×5 |

> **⚠️ 本节初稿的结论（"它只是局部插值、洞一宽就崩到 0.089"）已撤回。**
> 那个 0.089 来自 **5000 步**；同一配置、同一种子、同一留出带，只把步数加到 **6000**，
> held gap 直接变成 **0.933**（45 题仅错 3 个），桥接 12..15 为 **0.929**，减法方向自检 16/16 全对。

| 步数 | 6 宽留出带 9..14 | 桥接 12..15 |
|---|---|---|
| 5000 | 0.089 | 0.893 |
| 6000 | **0.933** | **0.929** |

所以正确的表述是：**该指标对训练步数极端敏感，单种子单步数的数字不能支撑任何方向的结论**；
在答案槽位受过监督的前提下充分训练，模型对**从未作为操作数出现过的指数**能做到 ~0.93，
这不是邻居插值（连续 6 宽空洞内部没有任何训练过的操作数）。

`message_rounds` 在 5000 步下的波动（r=2 → 0.378，r=3 → 0.089，r=6 → 0.556）同样应理解为
**未收敛区的噪声**，而不是"深度换泛化"的证据；要比较深度或路由，必须固定步数并跑多种子。

第四节外推 0.000 的解读也要修正：那次训练面 0..11 加最大增量 4，答案上界 15，
**槽位 16..23 从未当过正确答案**，0.000 混合了"没监督"与"不能外推"，不能单独作为证据。
桥接实验补齐答案监督后测 12..15 得 0.893。方向自检显示桥接模型在留出操作数上的减法
16/16 全部向左移动、16/16 精确命中，确实区分了加与减。

## 八、核的转发拓扑（代码事实）

`MixedGLNKernel` 类注释即写明 `Fixed aggregation over symbol rows, no attention`。`forward` 实际是：

1. `context = self.context(cat(messages.sum(1)/√symbols, metadata))` —— 所有槽位**求和池化**成一个全局向量；
2. 每个槽位拼上**同一个** context，过**同一个** `GRUCell` 更新，重复 `message_rounds` 次；
3. 无注意力、无可学习的转发目标、无扇出分叉。

真正带 heads 的注意力只在 `MixedAddressTransformer`（路由侧），作用在符号行上做检索决策，
不是神经元级转发。

### 已实现：神经元级可学习转发（保持无注意力）

本轮给 `MixedGLNKernel` 增加了 `route_rounds / route_width / route_fanout` 三个配置，
让每个槽位处理完自己的状态后**决定把结果转发给哪几个槽位**：

```
send = route_send(hidden)        # 该神经元提供什么
recv = route_recv(hidden)        # 该神经元接受什么
logits[i,j] = route_score(cat(send_i, recv_j))     # 逐对 MLP 打分
keep = top_k(logits, route_fanout)                 # 硬选择，不做归一化
incoming_j = Σ_i sigmoid(logits[i,j]) · keep[i,j] · send_i
```

刻意避开注意力的两点：**打分是 MLP 作用于两端状态的拼接，不是 query·key 点积**；
**选中的边直接相加，不做 softmax 归一化**，因此一个源可以并发发给多个目标、
一个目标也可以收多个源，而不是把所有输入混成一个凸组合。

实测（`symbols=34, gln_width=48, route_fanout=4, route_rounds=2`）：
每源恰好 4 条出边，共 408 条 / 稠密 3468 对 = **11.8% 稀疏**，374 个目标收到消息，
参数 41,001 → 65,978。默认 `route_rounds=0` 完全退回旧的固定池化，
79 项测试（`test_mixed_logic + test_mixed_memory + test_algebra_transfer`）**全绿**。

### 路由的等预算配对网格

单点比较不可信，所以 `tools/compare_algebra_routing.py` 按**同种子 × 同步数 × 只切路由开关**配对，
`exponents=20, gln_width=48, message_rounds=3, fanout=4, held_exponents=3, lr=3e-3, n=45`：

| 步数 | 配置 | 参数 | held 均值 | 逐种子 | chain8 |
|---|---|---|---|---|---|
| 1500 | route=0 | 40,809 | 0.215 | 0.089 / 0.133 / 0.422 | 0.000 |
| 1500 | route=3 | 65,786 | **0.326** | 0.267 / 0.222 / 0.489 | 0.000 |
| 3500 | route=0 | 40,809 | **0.585** | 0.133 / 0.778 / 0.844 | 0.200 |
| 3500 | route=3 | 65,786 | 0.429 | 0.244 / 0.244 / 0.800 | 0.167 |

差值：1500 步 **+0.111**，3500 步 **−0.156** —— **符号相反**，且两次都小于各自的种子极差
（0.333 / 0.711）。判定：**当前预算下测不出神经元路由的增益，也无退化证据。**

网格暴露的真正障碍是**优化不稳定**，而非表示能力：3500 步 route=0 的 seed 0 训练精度只有
**0.067**（同配置 seed 1/2 为 1.000 / 0.989），即 **1/3 的种子完全没收敛**。在这种方差下比较架构改动，
结论会被种子噪声淹没。测量件：`algebra-routing-compare-20261213.json`。

### 收敛后的干净对比（6000 步，exponents=16）

把步数提到两边 `train_acc` 全为 **1.000** 再比，结论才成立：

| 配置 | seed 0 | seed 1 | seed 2 | held 均值 | 极差 | chain8 均值 |
|---|---|---|---|---|---|---|
| route=0 | 0.824 | 0.882 | 0.912 | 0.873 | 0.088 | 0.567 |
| route=3 | 0.912 | 0.882 | 0.882 | **0.892** | **0.030** | **0.717** |

**无退化，且有增益：**

- 单步 held-out：0.873 → 0.892（**+0.019**，落在噪声内，视为持平）；但**下界抬高**（最差种子 0.824 → 0.882）、
  种子极差从 0.088 收到 0.030，即路由让结果更稳。
- **链式 8 跳：0.567 → 0.717（+0.150）**，且两组区间几乎不重叠（route=0 上界 0.600 = route=3 下界 0.600），
  这是本轮第一个能超出种子噪声的架构效应。

也就是说：神经元级转发对**单步正确率没有坏处**，对**多步串联明显更好**——
这与它的机制预期一致（稀疏边让信息按通路传递，而不是全部糊进一个求和池）。
测量件：`algebra-routing-compare6k-20261213.json`。

**注意适用面**：以上是代数线的结论。主线传播基准（深链 48/128/256 跳、参数下界 1,136）
从未在 `route_rounds>0` 下重训过，因此不能宣称主线也无增益；能宣称的是
**默认关闭时旧路径逐位不变**（101 项测试全绿、18,828 旧权重加载后 24 跳链
`proved / verified True / reads 51` 与改动前一致）。


## 九、发布前代码审查与修复（2026-12-13）

把这条线作为开源发布前，逐项审查了路由与数值模式的代码，改掉四处：

**1. `symbol_values` 不在 `state_dict` 里（静默错误）**
数值表原本是普通属性。`save_pretrained` 写出的检查点因此不含它，重载后
`_value_channels()` 拿到的是**全零表**——模型会照常输出、照常算准确率，只是全部对着空特征打分。
修复：`value_channels > 0` 时把它注册为 buffer（`MixedProofReasoner.__init__`），并让缺表直接
`raise ValueError` 而不是回退全零。往返验证：`symbol_values in state_dict` ✓、重载后张量逐元素相同 ✓。

**2. 结论通道的适用性**
`consequent_input` / `commit_predicted` / `symbol_identity` / `value_channels` / `route_*` 全部在
`__post_init__` 的跳过名单或正整数校验内；旧检查点缺字段时 `from_pretrained` 落回默认值，向后兼容 ✓。

**3. 自环是否吃掉扇出预算**
路由最坏的设计隐患是 `route_score(send_i, recv_i)` 最高——那样每个神经元只发给自己，路由等于没开。
实测（`symbols=30`、`fanout=4`、seed 0/1/2）被选中的边里自环占 **3.3%**（256/7680），不是问题。
`tests/test_neuron_routing.py` 把"每源恰 `fanout` 条、目标不重复、自环不过半"固化为断言。

**4. 加载优先级：陈旧检查点会盖掉新权重**
`GeoLogNetForCausalLM.from_pretrained` 只要看到 `model.safetensors` 就读它。若在缺少 safetensors 的环境里
重新保存，`pytorch_model.bin` 是新的、`model.safetensors` 是上次留下的，加载拿到的却是**旧权重**。
保存端已有删除动作，但本机实测 `os.unlink` 对刚创建的文件**不报错也不生效**（Windows 的延迟删除，
且删除只在跨进程时才真正落地），所以不能依赖删除成功。修复：加载端在两个文件同时存在时取 mtime 较新者，
删除改为尽力而为。验证：同一目录、旧 safetensors + 新 bin，旧规则读到 0.75（错），新规则读到 0.25（对）。

**5. 成本**（CPU、`symbols=30`、`width=48`、`fanout=4`，一次前向+反向）

| batch | route_rounds=0 | =3 | =8 |
|---|---|---|---|
| 1 | 9.2 ms | 6.9 ms | — |
| 172 | 18.3 ms | 115.0 ms | 252.5 ms |

推理路径（batch=1，执行器逐条打分）无可测开销；训练路径成本随 `batch × symbols² × route_rounds` 增长。
工作集增量：batch=1 约 0 MiB；batch=172 时 route=3 为 +4.9 MiB、route=8 为 +202 MiB。

**6. 测试与检查**

- 新增 `tests/test_neuron_routing.py`（13 项）。
- 全库临时目录统一 `ignore_cleanup_errors=True`（含 `tools/audit_invariants.py`、`tools/check_library_contract.py`），
  并给 `GeoLogNetForCausalLM.from_pretrained` 的 `.bin` 分支补上 `weights_only=True`（包内其它加载路径已有）。
- 结果：`python -m unittest discover -s tests -t .` → **Ran 406, OK (skipped=1)**，首次 0 error 0 failure
  （此前 392 个测试带 26 个清理错误）；`tools/check_static` → clean；`tools/check_library_contract` → consistent
  （新增 `reasoning` 区域，实际执行 README 中的推理代码片段与已发布检查点加载）。

**7. 发布权重的实际路由拓扑（已重测，并推翻本节初稿的解释）**
新增 `tools/probe_route_topology.py`：hook `route_score` 与 `route_send`（每轮各调用一次，顺序固定），
按 `forward` 里的同一套 `topk` + mask 重算被选中的边。核对外只返回 `applicable_logits` /
`consequent_logits`，不返回边集合，所以没有这个工具本节的数字就无人可验证。测于 88 条真实训练转移
（其中 70 条合法）、`symbols=26`、`route_fanout=4`、`route_rounds=3`：

| 臂 | 轮次 | 每样本到达目标数 | 全批有入边神经元 | top-6 占全部入边 | 自环 | logit 标准差 | 入选边界间隔 |
|---|---|---|---|---|---|---|---|
| 发布（已训练） | 0 | 7.28 / 26 | 8 / 26 | 0.927 | 0.040 | 1.135 | 0.212 |
| | 1 | 7.25 / 26 | 8 / 26 | 0.953 | 0.040 | 1.409 | 0.318 |
| | 2 | 7.30 / 26 | 8 / 26 | 0.927 | 0.042 | 1.432 | 0.253 |
| 未训练（同样输入） | 0 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.101 | 0.025 |
| | 1 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.102 | 0.030 |
| | 2 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.109 | 0.021 |
| 未训练（随机输入） | 0 | 6.28 / 26 | 7 / 26 | 0.996 | 0.040 | 0.109 | 0.024 |
| | 1 | 5.18 / 26 | 6 / 26 | 1.000 | 0.039 | 0.103 | 0.042 |
| | 2 | 4.81 / 26 | 6 / 26 | 1.000 | 0.038 | 0.106 | 0.042 |

测量件：`route-topology-released-20261213.json`、`route-topology-untrained-20261213.json`、
`route-topology-untrained-random-20261213.json`。

> **⚠️ 本节初稿结论已撤回。** 初稿写"第 0 轮仅 6/26 个神经元有入边、top-6 占 1.000，而同配置未训练核
> 26 个全部参与、top-6 只占 30.0%，因此集中是训练结果而非机制偏差"。那条未训练对照是在 `symbols=30`
> 上、用逐样本分母测的，用现在这个已提交的探针**无法复现**。补齐同配置同统计量的对照后结论相反：
> 未训练核比训练后的核**更**集中，随机输入也一样集中。初稿的 4.1/6/0.887/0.876 一列随之作废。

三点同时成立：

- 机制是通的——自环稳定在 3.8–4.2%（三臂一致），消息确实在不同神经元之间流动。
- **枢纽塌缩发生在训练之前**。未训练核的打分场几乎是平的（logit 标准差 0.10、入选边界间隔 0.02），
  `topk` 于是退化成"按序号取前几个"，与输入内容无关（随机输入臂同样塌到 6–7 个）。
- 训练**提高了**选择性但没逃出小集合：离散度 ×11（0.10 → 1.13–1.43）、边界间隔 ×9（0.02 → 0.21–0.32）、
  接收者 5 → 8、top-6 占比 1.000 → 0.927。且每样本到达 7.28 个 vs 全批并集 8 个，说明这批转移用的
  接收集合几乎是同一批槽位。

因此 chain8 的 +0.150 应解释为**在一条大致固定的稀疏骨干上做带权重的分阶段汇聚**，不是内容寻址的
两两通信。梯度侧的锁死解释见 `docs/neuron-self-routing-20261213.md` §7.4：被拒绝的边 `gates = 0` 恰好
让值与梯度同时为零，于是每个槽位的出边侧始终有梯度、入边侧只有被选中的槽位有梯度——初始那批赢家
会一直赢。

未做：每目标容量上限或多样性正则；以及两个更关键的对照臂——**冻结拓扑**（destination 固定为未训练
时的选择，只训 gate 权重）与**随机固定子集**（用随机 \(k\) 元组替代 `route_score` 的 top-\(k\)）。
若任一臂也能拿到 0.717，则"可学习的选择"本身没有贡献，增益全部来自"对子集求和 + 未归一化加权"。
这两项都会改变训练目标，任何比较都必须重跑三种子同步数网格。


## 结论

1. 切断结论通道后旧的 1.000 消失，证实那确实是抄写。
2. 输入带上数值后，GLN 在隐藏身份嵌入、自行提交结论的条件下确实产出了变换，算术合法性全对；
   充分训练（6000 步）下，对**从未作为操作数出现过的连续 6 宽指数带**达 **0.933**，
   对桥接带达 0.929，减法方向 16/16 正确——这是可组合的变换，不是邻居插值。
3. 代数变换这一步由 GLN 网络产出；越界判定仍在工具侧。
4. 记忆块可独立承载跨步状态，32 跳链全程走账本 0.60。
5. 泛化数字对训练步数极端敏感（5000 步 0.089 / 6000 步 0.933），
   **单种子单步数的结果不可作为结论**，比较架构改动必须固定步数并跑多种子。
6. 核的转发已从"仅固定求和池化"扩展出可选的**神经元级稀疏路由**，且未引入注意力。
7. 收敛后的配对实验表明该路由**无退化且有链式增益**（held 均值 0.873→0.892、极差 0.088→0.030；
   8 跳链 0.567→0.717）；代价是训练时 `batch × symbols²` 的成对打分，推理时可忽略。
8. 但增益的**来源**不是"学到的路由图"：拓扑实测（第九节第 7 条，含两个未训练对照）显示流量塌到
   少数枢纽**在训练之前就存在**，随机输入也一样塌。训练把打分离散度抬高约 11 倍、接收者从 5 提到 8，
   却始终没有逃出小集合。因此这条链式增益的正确表述是"在一条大致固定的稀疏骨干上做三轮带权重汇聚"。
   完整机制、对照与作废说明见 `docs/neuron-self-routing-20261213.md` §7。

## 尚未完成

- **两个决定性对照未跑**：冻结拓扑（destination 固定为未训练时的选择、只训 gate）与随机固定子集
  （用随机 \(k\) 元组替代 `route_score`）。若任一臂也能到 0.717，则可学习的选择本身没有贡献。
- 每目标容量上限 / 多样性正则 / 打分锐化未做（第九节第 7 条的锁死解释需要靠这些验证）。
- `commit_predicted` 与 `verify_certificate` 的语义冲突未核对（证书复算仍取规则里的 consequent，
  新模式下会自相矛盾）。
- 未接入 `tools/infer_mixed_logic.py` 单字母文本入口；路由与数值模式只在头级别（`model.gln`）验证。
- held-out 运算样本太小不可作结论：`times3` 在 \(E=16\) 只有 6 个合法对（\(e \in 0..5\)；\(6\cdot3=18\) 已出域），
  分辨率 1/6，发布两臂逐种子为 0.167 / 0.333 / 0.500 且路由无改进；第三节 \(E=24\) 有 8 个（0.125～0.250）。
- 主线传播基准（48/128/256 跳深链、1,136 参数下界）未在 `route_rounds > 0` 下重训。
- 空栈时 `BACKTRACK` 误报的问题（`hops1 = 0.867`）仍未修。

## 复现

```powershell
Set-Location C:\Users\kevion\Desktop\GeoLogNet\dist-geolognet
$env:PYTHONPATH = (Get-Location).Path
& ..\.venv\Scripts\python.exe -m tools.train_algebra_numeric --exponents 24 --gln-width 48 `
    --message-rounds 3 --steps 6000 --lr 3e-3 --seed 0 --report-every 1000
& ..\.venv\Scripts\python.exe -m tools.probe_algebra_arithmetic --exponents 24 --steps 6000
& ..\.venv\Scripts\python.exe -m tools.algebra_memory_chain --exponents 24 --gln-width 48 `
    --steps 6000 --hops 4,8,16,32 --trials 40
& ..\.venv\Scripts\python.exe -m unittest tests.test_mixed_logic tests.test_mixed_memory tests.test_algebra_transfer
```

路由的配对网格与发布检查点：

```powershell
# 未收敛时的网格（exponents=20，1500/3500 步）：结论被种子噪声淹没
& ..\.venv\Scripts\python.exe -m tools.compare_algebra_routing --exponents 20 --steps 1500,3500 --seeds 0,1,2 `
    --json docs/measurements/algebra-routing-compare-20261213.json
# 收敛后的干净对照（exponents=16，6000 步）
& ..\.venv\Scripts\python.exe -m tools.compare_algebra_routing --exponents 16 --steps 6000 --seeds 0,1,2 `
    --json docs/measurements/algebra-routing-compare6k-20261213.json
# 发布用的两个检查点（seed 0，与上表 seed 0 列一致）
& ..\.venv\Scripts\python.exe -m tools.train_algebra_release
& ..\.venv\Scripts\python.exe -m unittest tests.test_neuron_routing
# 第九节第 7 条的路由拓扑（三臂，无需训练）
& ..\.venv\Scripts\python.exe -m tools.probe_route_topology --json docs/measurements/route-topology-released-20261213.json
& ..\.venv\Scripts\python.exe -m tools.probe_route_topology --untrained --json docs/measurements/route-topology-untrained-20261213.json
& ..\.venv\Scripts\python.exe -m tools.probe_route_topology --untrained --random-inputs --json docs/measurements/route-topology-untrained-random-20261213.json
```

测量件：`algebra-gln-numeric-20261213.json`、`algebra-gln-numeric-seed{1,2}-20261213.json`、
`algebra-memory-chain-20261213.json`、`algebra-routing-compare-20261213.json`（1500/3500 步）、
`algebra-routing-compare6k-20261213.json`（6000 步三种子）、`algebra-release-checkpoints-20261213.json`（发布权重）。
