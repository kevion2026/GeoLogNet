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

> **⚠️ 2026-12-13 撤回**：本表（0.567 → 0.717）在当前代码下不再成立。用本表自己的驱动逐格重跑（每格一个进程、
> `OMP_NUM_THREADS=1`、两臂 `train_acc` 仍为 1.000）得到 route=0 逐种子 0.824 / 0.912 / 0.912（均值 0.883，
> chain8 0.617）、route=3 逐种子 0.912 / 0.912 / 0.853（均值 0.892，chain8 0.633）；18 个 held / chain8 /
> `op_acc` 数字只有 8 个逐位复现，chain8 的配对差由 **+0.150 变成 +0.016**。线程数已排除：位移最大的 seed 1 在
> 8 线程下复跑，两个臂分别是 0.912 / 0.167 / 0.600 与 0.912 / 0.333 / 0.500，与单线程逐位相同。也就是说发布值
> 属于一个已不存在的代码状态，不是本表算错。完整对照与逐项溯源见
> [神经元自路由报告 §6.1a](neuron-self-routing-20261213.md) 与
> `measurements/algebra-routing-recheck-20261213.json`；下面两条"有增益"的解读随之作废，保留只为可审计。

**~~无退化，且有增益：~~**（下述两条已被上面的复核推翻，仅按原样保留以便追溯）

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

- `tests/test_neuron_routing.py` 现有 **45 项**（13 项初版 + 路由开关与对照臂的 12 项 + 选边干预不变量 1 项 + 写回
  开关 `RouteWriteRuleTests` 5 项 + 消融臂正确性 `SelectionAblationArmTests` 5 项 + 加载期覆盖分级
  `CheckpointOverrideTests` 9 项）。
- `tools/ablate_route_selection.py` 的 `shuffle` 臂修掉一个静默恒等 bug：行分配计数器按批大小推进，而探测批恰好
  就是那 70 条合法训练转移，于是整批调用把每行自己的边集还给了它——已发布表中 `shuffle` 行的两列拓扑指标其实是
  `learned` 的数。修正后 `train 0.986 → 1.000`、`moved 0 → 1`，其余各臂逐位不变；计数器同时改为每次测量前复位，
  两次连跑产出字节相同的 JSON。报告 §7.7 已加更正块，测试锁定该臂不再返回恒等分配。
- 全库临时目录统一 `ignore_cleanup_errors=True`（含 `tools/audit_invariants.py`、`tools/check_library_contract.py`），
  并给 `GeoLogNetForCausalLM.from_pretrained` 的 `.bin` 分支补上 `weights_only=True`（包内其它加载路径已有）。
- `tests/test_library_regressions.py::test_newer_weights_file_wins_when_both_formats_are_present` 曾在本机
  **依赖文件系统删除是否真的生效**：`save_pretrained` 若能删掉旧格式，测试就在 `os.utime` 处报
  `FileNotFoundError`。现在改为显式复制一份 safetensors 制造"两种格式共存"，被测的是加载规则而不是删除行为。
- **发布标签在干净克隆上跨平台复验（Linux）**：克隆 `v0.3.0` 后按 CI 的命令跑，全套 432 项里**只有 1 项失败**——
  `ReleasedTopologyClaims` 用 `places=2` 比较一个本身就两位小数的表值，Linux runner 上 round 2 的
  `targets_per_sample` 读 5.20 对 5.19，差值恰为 \(1/88\)（一条转移的并列分重排），其余单元格逐位相同。断言改为按"边"
  给容差后两台机器都绿。同一次复验还查出：`safetensors.torch` 在缺 numpy 时抛 `ModuleNotFoundError`，被保存路径静默
  吞成 `.bin` 降级，测试把原因误报成"safetensors is unavailable"——现在保存侧告警、读取侧点名缺的模块，并各加 1 项测试。
  CI 另设 `OMP/MKL/OPENBLAS_NUM_THREADS=1`（发布数字全部在单线程下测得）并安装 `numpy` + `.[safetensors]`，否则跳过数
  与文档口径不符。Windows/3.11 那格的 `exit 132 (SIGILL)` 归因尚未证实，pin 之后若仍崩即可排除线程选择。
- 结果：`python -m unittest discover -s tests -t .` → **Ran 434, OK (skipped=1)**，0 error 0 failure；
  `tools/check_static` → clean；`tools/check_library_contract` → consistent
  （新增 `reasoning` 区域，实际执行 README 中的推理代码片段与已发布检查点加载）。

**7. 发布权重的实际路由拓扑（第二次重测：本节的数字与解释都已改过一次）**
新增 `tools/probe_route_topology.py`：只在 `route_score` 上挂一个 hook（每轮调用一次，顺序即轮次），
再把捕获到的打分场交给**核自己的** `MixedGLNKernel.selection()` 还原边集合——与 `forward` 完全同一条
代码路径，所以报告出来的图就是被执行的那张图。核对外只返回 `applicable_logits` / `consequent_logits`，
不返回边集合，没有这个工具本节的数字就无人可验证。测于 88 条真实训练转移（其中 70 条合法）、
`symbols=26`、`route_fanout=4`、`route_rounds=3`：

| 臂 | 轮次 | 每样本到达目标数 | 全批有入边神经元 | top-6 占全部入边 | 自环 | 目的地 Jaccard | 有效接收者 | logit 标准差 | 入选边界间隔 |
|---|---|---|---|---|---|---|---|---|---|
| 发布（已训练） | 0 | 4.12 / 26 | 6 / 26 | 1.000 | 0.038 | 0.656 | 5.43 | 3.281 | 0.091 |
| | 1 | 4.44 / 26 | 9 / 26 | 0.887 | 0.037 | 0.536 | 7.10 | 3.643 | 0.487 |
| | 2 | 5.19 / 26 | 18 / 26 | 0.876 | 0.041 | 0.427 | 8.19 | 3.684 | 0.085 |
| 未训练（同样输入） | 0 | 4.00 / 26 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.002 | 0.001 |
| | 1 | 4.00 / 26 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.003 | 0.006 |
| | 2 | 4.00 / 26 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.006 | 0.010 |
| 未训练（随机输入） | 0 | 4.25 / 26 | 26 / 26 | 0.319 | 0.038 | 0.100 | 25.10 | 0.004 | 0.000 |
| | 1 | 4.00 / 26 | 26 / 26 | 0.318 | 0.038 | 0.094 | 25.14 | 0.004 | 0.003 |
| | 2 | 4.00 / 26 | 26 / 26 | 0.318 | 0.038 | 0.094 | 25.14 | 0.006 | 0.008 |

抹掉幅值块（保留占据/结构位）后重新路由：发布臂第 0 轮的目的地集合在 88/88 条转移上都发生变化，
两两 Jaccard 0.000；未训练臂 0.062；随机输入臂 0.176。

测量件：`route-topology-released-20261213.json`、`route-topology-untrained-20261213.json`、
`route-topology-untrained-random-20261213.json`（三者现在都含扰动项）。

> **⚠️ 撤回（测量）。** 本节上一版（含上表初稿的 7.28 / 8 / 0.927 一列）来自探针的一个配对错误：
> forward hook 按调用顺序触发，而 `forward` 每轮先调 `route_send` 再调 `route_score`，于是
> `captured[2r]` 取到的是 `[B,S,8]` 的 send 张量，却被当作 `[B,S,S]` 的打分场统计，分母仍写 26。
> 所谓"8/26 个神经元有入边"其实是 8 个通道。暴露它的正是那条"提交的 JSON 必须等于重新探针一次"的
> 回归断言（`test_published_measurement_matches_a_fresh_probe`）。修正后，"每样本到达数"从 7.28 降到
> 4.12——即每样本的目的地几乎就是 fan-out 预算本身，之前的数字把重复目的地算成了不同目的地。

> **⚠️ 撤回（更早的初稿）。** 最初写"第 0 轮仅 6/26 个神经元有入边，而同配置未训练核 26 个全部参与，
> 因此集中是训练结果而非机制偏差"。那条未训练对照是在 `symbols=30` 上、用逐样本分母测的，用现在的探针
> 无法复现；补齐同配置同统计量的对照后结论相反：未训练核比训练后的核**更**集中。

四点同时成立：

- 机制是通的——自环稳定在 3.7–4.1%（三臂一致），消息确实在不同神经元之间流动。
- **枢纽塌缩发生在训练之前**。未训练核的打分场几乎是平的（logit 标准差 0.002–0.006、边界间隔
  ≤0.010），`topk` 于是退化成"按序号取前 \(k\) 个"：目的地 Jaccard 恰好 1.000、全批只有 4 个接收者，
  这是一个**完全固定**的稀疏骨干，而不是内容寻址。
- 塌缩来自**任务状态的几何**而不是机制偏好：同一个未训练核喂入不相关的随机状态时，26 个槽位全部
  成为接收者、top-6 占比 0.318、Jaccard 0.100。也就是说，是这批转移的槽位状态在近零打分场上彼此
  接近，再叠加 `topk` 的序号破平，才把图压到 4 个槽位上。
- 训练**提高了**选择性但没有逃出窄集合：离散度 ×550 以上、边界间隔最高 ×90、目的地 Jaccard
  1.000 → 0.656/0.536/0.427、有效接收者 4.00 → 5.43/7.10/8.19，第 2 轮全批并集达到 18/26。
  即"部分动态、整体仍窄"。

因此（复核前的表述）chain8 的 +0.150 曾被解释为**在一条窄的稀疏骨干上做带门控的加权子集汇聚**——该表头数字
现已按当前代码复跑为 +0.016 并撤回，见第八节开头的 ⚠️；本节保留的拓扑观察仍然成立："哪几列被选中"
随输入有中等程度变化（Jaccard 0.43–0.66）但远未张开。梯度侧的锁死解释见
`docs/neuron-self-routing-20261213.md` §7.4：被拒绝的边 `gates = 0` 恰好让值与梯度同时为零，于是每个
槽位的出边侧始终有梯度、入边侧只有被选中的槽位有梯度——初始那批赢家会一直赢。

两个关键对照臂已经实现为 `MixedLogicConfig` 开关（`route_topology='frozen' / 'random'`、
`route_inbound_cap`），三种子同步数网格 **12/12 跑完**，结果见 `docs/neuron-self-routing-20261213.md` §7.6，
判定按预登记规则如实记录：frozen 在种子极差内追平 learned（留出 0.883 对 0.892、chain8 0.600 对 0.633），
random 崩到 0.108（说明"哪些槽"重要），入度上限三种子不涨反跌（seed 1 −0.294）。§7.7 的推理期干预更直接：
删光全部选边后 34 条留出答案一条不变。预登记的那句"若任一固定集合臂也能拿到 learned 的 chain8 就要降级为固定
骨干"因此**只满足了前半**：frozen 追平（0.600 对 0.633，极差 0.300 之内），random 崩掉，所以既不能宣布动态性
有因果价值、也不能宣布固定骨干等价——判据本身在这个网格上不可判定。按项目定位（动态性为核心），本节表述是
"动态选择尚未被证明有因果作用"，
并把下一步目标改成让选中的流量真正进入状态；验收标准见 §7.7。这些改动都会改变训练过程，比较必须重跑三种子
同步数网格。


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
7. 收敛后的配对实验在当前代码下只支持**无退化**：留出均值 0.883→0.892（+0.009）、8 跳链 0.617→0.633
   （+0.016），两项都在种子极差之内。⚠️ 本节第八节原表（0.873→0.892、0.567→0.717）的 18 个单元格数字里
   只有 8 个能逐位复现，"+0.150 链式增益"已**撤回**（见第八节表上方的 ⚠️ 与
   `docs/neuron-self-routing-20261213.md` §6.1a）；代价是训练时 `batch × symbols²` 的成对打分，推理时可忽略。
8. 增益来源的判定同样要改口：拓扑实测（第九节第 7 条，含两个未训练对照）显示流量塌到
   少数枢纽**在训练之前就存在**，随机输入也一样塌。训练把打分离散度抬高约 11 倍、接收者从 5 提到 8，
   却始终没有逃出小集合。因此原本归给"链式增益"的那部分，正确的表述是"在一条大致固定的稀疏骨干上做三轮
   带权重汇聚"——而在表头数字撤回之后，这里要解释的对象只是"路由块为什么不掉点"。
   完整机制、对照与作废说明见 `docs/neuron-self-routing-20261213.md` §7。

## 尚未完成

- **两个决定性对照已跑完（12/12）**：冻结拓扑与随机固定子集各三种子，加上入度上限=2 三种子，见
  `docs/neuron-self-routing-20261213.md` §7.6；结论是该预登记判据已被触发（frozen 追平 learned），但随机集合臂
  崩到 0.108 说明"选哪些槽"仍然重要，所以按项目定位改述为"动态选择尚无测得的因果作用"，而不是改述为固定骨干。
- **推理期删边干预已做**（§7.7，`tools/ablate_route_selection.py`）：删光全部选边后 34 条留出答案一条不变。
  尚未做的是在 seed 1 / seed 2 权重与 cap 臂上重复该干预。
- 每目标容量上限已实现并跑过三种子（结论：不涨链，seed 1 反跌 0.294）；多样性正则与打分锐化仍未做
  （第九节第 7 条的锁死解释要靠这些验证）。
- `commit_predicted` 与 `verify_certificate` 的语义冲突**已修**（2026-12-15，见
  `docs/mixed-logic-deep-memory-20261212.md` 的 ⚠️ 更正块）：引理现在必须由 `trace` 里"该规则节点确实提交了
  该结论"支撑，否则整段 `segment_failed` 且不写引理。默认 `commit_predicted=False` 的路径行为不变，
  48/128/256 跳深链数字逐项复跑一致。
- `tools/infer_mixed_logic.py` 现接受 `--route-rounds/--route-fanout/--route-incoming-norm/--route-inbound-cap`，
  `from_pretrained` 按"是否改动参数集或形状"分级校验（见 `CheckpointOverrideTests`），已发布的 `learned`
  检查点能只靠复用同一组模块把轮数从 3 走到 6 而不改一个权重。但**端到端单字母文本证明仍跑不通**：这两个
  发布检查点只训了 GLN 核，控制头与 router 未训，`A;B;A&B>C;?C:` 直接 `control_error`；路由与数值模式
  的收益仍只在头级别（`model.gln`）验证。
- held-out 运算样本太小不可作结论：`times3` 在 \(E=16\) 只有 6 个合法对（\(e \in 0..5\)；\(6\cdot3=18\) 已出域），
  分辨率 1/6，发布两臂逐种子为 0.167 / 0.333 / 0.500 且路由无改进；第三节 \(E=24\) 有 8 个（0.125～0.250）。
- 主线传播基准（48/128/256 跳深链、1,136 参数下界）未在 `route_rounds > 0` 下重训。**（2026-12-15 已补最小对照：
  1–8 跳串行链同配方同种子、只改 `route_rounds=0→3`，成功率与读取/路由动作数逐位相同，代价 +11,585 个 GLN 参数，
  见 [route-retrain-20261215.md](route-retrain-20261215.md)。48/128/256 跳深链与 1,136 参数下界这两项仍未在路由下重训。）**
- 空栈时 `BACKTRACK` 误报的问题**已修后果、未修判断**（2026-12-15）：执行器拒绝该动作、计入
  `trace.refused_backtracks` 并以 `not_proved` 收尾，`hops1` 由 0.867 升到 1.000（seed-0/2 各 8 次拒绝，
  2–8 跳与深链数字不变）；控制头本身仍在该状态给 BACKTRACK，要真正修需把该样本形状放进第 4 阶段采集并重训。
  详见 `docs/mixed-logic-control-20261212.md` 的 ⚠️ 更正块。

## 复现

```powershell
Set-Location <此仓库的克隆目录>   # 以下命令均在仓库根执行 / run from the repository root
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
