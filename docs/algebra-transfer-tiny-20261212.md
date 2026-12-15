# 极小参数与代数变换：1,136 个参数的混合逻辑核还剩下什么

> **⚠️ 本文的"代数变换能力"结论已被后续取证推翻（2026-12-13）。**
> `MixedGLN.transition_inputs` 把结论符号本身作为第 4 个通道喂进网络，`MixedProofAdapter.infer`
> 只对该值做否决、最终提交的仍是 Python 写死的 `node.consequent`，因此下表所有 `strict = 1.000`
> 衡量的是**链条执行**而非网络的代数能力。切断该通道后（`consequent_input=False`）模型连训练对都记不住
> （144 对中 24 对），且 one-hot 编码下的 MLP 对照为 train 1.000 / held-out 0.000，证明该编码只能背表。
> 参数阶梯与深度/记忆结论仍然有效；代数结论请以
> [GLN 自主代数变换](algebra-gln-numeric-20261213.md) 为准。

日期：2026-12-12，承接[分段续推与引理记忆](mixed-logic-deep-memory-20261212.md)。那篇把深度上限搬进记忆块之后，剩下的问题有两个：**这套架构最少需要多少参数才转得起来**，以及**它能不能在从未训练过的领域（代数变形）上表现出可用的变换能力**。本轮用同一套极简形式化语言（`A;A&B>C;?C:` 子句）回答，不引入新依赖、不改主权重、不扩符号表。

一句话结论：**能力在 1,136 个参数处仍然完整**（现役 checkpoint 的 1/16.6），四档已训权重（18,828 / 5,676 / 1,692 / 1,136）在 2–40 步的幂律代数链上 `strict` 全为 1.000，且读取/分段开销逐格相同；**762 个参数起全线归零**，失效形状是"什么都不证"（`positive_recall = 0.0`、每段只读 1 次）而**不是**乱证（所有档位 `false_proof_rate = 0.0`）；未训练对照在四档宽度上同样全为 0.000——能力是学来的，架构不白送。代数这条线要说清口径：**权重里没有算术**，见下节。

## 口径：测的是链条，不是"网络懂代数"

子句语言里的符号名（`E1`、`sub6`、`plus3_0`）会被解析器映射成**整数 id**，GLN 核与路由器只看得到 id 的拓扑，整数的加减乘除语义完全不进入权重。因此本实验的问题不是"模型会不会解方程"，而是：

1. 一个极小的、只在随机 `and/or` 链上训过的权重，能否在**形状全新的代数题**上持续选对规则、提交、续推；
2. 它提交的整条证明链，能否被一个**独立于网络的整数复算器**判为合法算术并且落到正确答案。

`strict = 结构证书（`verify_certificate`）∧ 算术合法（`algebra_check`）∧ 终点为规范形 / 目标指数`。三道关卡各自独立，任何一道放水都不算数。这句话决定了两件设计：`tools/algebra_transfer.py` 的 docstring 里写明该口径；每格同时输出 `structural`（只过结构证书）与 `strict`，两者本轮实测相等，说明外部复算没有把任何"看起来走完了"的链洗白。

## 题目怎么造（真实生成样本）

两条族，都只用项目的极简语言，多字符符号名由 `tools/deep_mixed_logic.parse_deep_problem` 解析成任意整数 id。

**幂律族 `pow`**——深度天然可控，`x^e` 配许可操作 `plus_k / minus_k / times_k`：

```
E0;minus3_0;E0&minus3_0>E1;plus3_1;E1&plus3_1>E2;times2_2;E2&times2_2>E3;plus4_3;E3&plus4_3>E4;?E4:
路径 x^4 -> x^1 -> x^4 -> x^8 -> x^12
```

**一元一次族 `linear`**——真实方程，许可操作 `add / sub / mul / div`，目标规范形 `x = s`：

```
E0;sub6;E0&sub6>E1;div3;E1&div3>E2;?E2:
即 3x+6=0 -> 3x=-6 -> x=-2
```

前提只放**起始方程与许可操作**：所有中间态与死胡同态只能作为规则后件出现，否则求解器会正确地回答"已经在手"。每题另加 1–2 条**合法但走不到答案**的操作当干扰。40 步的幂律题终点是 `x^1282408`，`algebra_check` 逐条复演 40 次指数运算后确认落点，`certified = 40`。

一个必须写下来的实测事实：**在许可操作集合上，一元一次方程的最短解恒为 2 步**（先清 `b`、再清 `a`）。6,000 道采样题、反向走 2/4/6/12 步，最短解长度分布全是 `{2: 1500}`。所以 `linear` 族只能测"有干扰时选规则"，测不了深度；深度实验全部由 `pow` 族承担（4/12/40 步精确命中）。早先用"最短解构造深题"的做法在这两族里都不成立。

## 参数阶梯

规模开关加在 `tools/train_mixed_logic.py`（`--gln-width / --router-width / --router-heads / --message-rounds / --symbols`，默认值保持旧行为）。`symbols` 固定 26，以免破坏 `segment_hops = 8` 的重绑定前提。参数量 = `gln + router`。

| 总参数 | gln / router | 训练域 held (n=120) | 链课程 held_chains (n=144) | 代数 pow `strict`（d2/4/8/12/24/40） | 40 步开销 |
| --- | --- | --- | --- | --- | --- |
| 18,828 | 18,121 / 707 | 1.000 | 1.000 | 1.000 ×6 | 85 读 / 5 段 |
| 5,676 | 4,969 / 707 | 1.000（读 5.908） | 1.000（读 12.576） | 1.000 ×6 | 85 读 / 5 段 |
| 1,692 | 1,465 / 227 | 1.000（读 6.700） | 1.000（读 13.924） | 1.000 ×6 | 85 读 / 5 段 |
| **1,136** | 909 / 227 | **1.000**（proved 58/58，读 7.033，控制错误 0） | **1.000**（proved 72/72，读 14.035） | **1.000 ×6** | 85 读 / 5 段 |
| 762 | 679 / 83 | 0.625（recall 0.224，proved 13/58） | 0.500（recall 0.0） | 0.000 ×6 | 1 读 / 1 段 |
| 564 | 481 / 83 | 0.517（recall 0.0） | 0.500（recall 0.0） | 0.000 ×6 | 1 读 / 1 段 |
| 564（lr 0.01，400/240/80 epoch） | 481 / 83 | 0.517（recall 0.0） | 0.500（recall 0.0） | 未跑 | — |
| 398 | 315 / 83 | 0.517（recall 0.0） | 0.500（recall 0.0） | 0.000 ×6 | — |
| 未训练 18,828 / 5,676 / 1,692 / 564 | 同上一一对应 | — | — | **0.000 ×6** | 0–1 读 / 1 段 |

三点值得强调。第一，**开销逐格相同**：1,136 参数与 18,828 参数在 2/4/8/12/24/40 步上的读取数（5/9/17/26/51/85）与分段数（1/1/1/2/3/5）完全一致，压缩到 1/16.6 没有换来任何犹豫或回退。第二，**阈值以下是"沉默"而非"胡说"**：`reads = 1.0`、`proved = 0`、`negative_stops` 吃掉全部负例，且 `false_proof_rate` 恒 0.0——失败模式是安全的。第三，**564 档不是优化不够**：把学习率提到 1e-2、训练轮次加到 400/240/80 后数字一模一样，因此这是容量墙，不是训练墙。

阈值档做了三种子：1,136 参数的 `seed-0 / seed-1 / seed-2` 各自重训后，自身留出题都是 `strict` 与 `clean_success` 1.000（n=120，`positive_recall` 1.0，`false_proof_rate` 0.0），代数链在 steps 4/12/40 上也都是 1.000，开销 9/26/85 读、1/2/5 段——**结论不依赖某个随机种子**。其余档位只跑了 seed-0。

## 深链在极小权重上复刻

代数之外，同一批 checkpoint 直接跑上一轮的 48/128/256 跳串行链（`segment_hops = 8`）：

| checkpoint | 48 跳 | 128 跳 | 256 跳 |
| --- | --- | --- | --- |
| 18,828（现役，上一轮） | 未测该长度（同曲线 32 跳 4 段/68 读/0.156 s，64 跳 8 段/136 读/0.325 s） | 16 段 / 272 读 / 0.626 s | 32 段 / 544 读 / 576 轮 / 2,240 路由 / 1.261 s |
| 1,692 | 6 段 / 102 读 / 0.24 s | 16 段 / 272 读 / 0.61 s | 32 段 / 544 读 / 576 轮 / 2,240 路由 / 1.23 s |
| 1,136 | 6 段 / 102 读 / 0.26 s | 16 段 / 272 读 / 0.61 s | 32 段 / 544 读 / 576 轮 / 2,240 路由 / 1.24 s |
| 762 | `segment_failed` | `segment_failed` | `segment_failed` |

全部 `verified True`，逐项与 18,828 一致。762 档的第一段就停：`segment 0 for symbol 17 ended not_proved after 1 reads / 5 rounds`。**深度确实是记忆拼出来的，1,136 个参数就够把它拼完。**

## 已知边界

- 阈值档已做三种子（见上）；18,828 / 5,676 / 1,692 与全部 `floor` 档仍只有 seed 0。1,136 与 762 之间未再细分（可试 `gln_width = 6, router_width = 2` → 909 + 83 = 992 参数，落在断崖两侧之间；注意 `router_width % router_heads == 0`）。
- 权重内没有算术语义，`algebra_check` 才是判定代数正确性的那一步；这不削弱 `strict` 的意义，但不支持"模型学会代数"这类表述。
- `pow` 族最长测到 40 步；更深处仍未测，且单段字母表上限（12 跳）与段预算墙（`segment_hops = 12` 学习墙 / `16` 结构墙）与参数量无关。
- 规模开关只动了宽度与 `message_rounds`，没有扫 `router_layers / router_roles`。
- 上一轮遗留的 2 节点负例 `A;A&B>C;?C:` 空栈误报（`hops1 = 0.867`）仍在；本轮 `linear` 族已改成"最短解恒为 2 步"，因此不再被那个 1 跳桶的残余缺陷污染。**（2026-12-15：执行器改为拒绝空栈回退并以 `not_proved` 收尾，`hops1` 升到 1.000；控制头仍在误判该状态。见 `docs/mixed-logic-control-20261212.md` 的 ⚠️ 更正块。）**

## 件与验证状态

| 件 | 位置 |
| --- | --- |
| 探测工具 | `tools/algebra_transfer.py`（造题 / 编译 / `algebra_check` / 扫描） |
| 规模开关 | `tools/train_mixed_logic.py` 的 `--gln-width --router-width --router-heads --message-rounds --symbols` |
| 测试 | `tests/test_algebra_transfer.py`（14 项，无需权重） |
| 测量 | `docs/measurements/algebra-transfer-{pow,linear,floor}-20261212.json`、`docs/measurements/algebra-transfer-floor-w6-seed-{1,2}-20261212.json`、`docs/measurements/mixed-logic-{tiny,floor}-*-20261212-seed-*.json`、`docs/measurements/mixed-logic-deep-{tiny-1691,floor-w6,floor-w5}-20261212.json` |
| 权重 | `outputs/mixed-logic-tiny-{5675,1691,563}-20261212/`、`outputs/mixed-logic-floor-{w6,w5,w3,w4-lr10}-20261212/`（现役 18,828 权重未改动） |

- `tests/test_algebra_transfer.py` 14 项通过：两族题目形状、`strict` 的三种拒绝（空证书、越权操作、重复符号两种指数）、前提口径（后件不得作前提）、子句文本经 `parse_deep_problem` 往返。
- `tools/check_static.py` clean；`tools/check_library_contract.py` 在本轮改动后输出 `consistent`（退出码 0）。
- 本机 `WinError 145` 的处置：临时目录删除在沙箱里有延迟，导入垫片 `.tmp/retry_shim.py` 只对“删除目录”这一步重试，契约检查在其下干净通过；未加垫片时全库 `unittest` 为 **392 项 / 26 error**，与上一轮基线的 26 项同类（均为清理 `OSError`，非逻辑失败），新增 14 项零失败。
- 本轮只新增工具与文档，未修改 `geolognet/mixed_logic.py`、`geolognet/mixed_memory.py` 的运行时行为，也未重训现役 18,828 权重。

## 复现

```powershell
Set-Location <此仓库的克隆目录>   # 以下命令均在仓库根执行 / run from the repository root
$env:PYTHONPATH = (Get-Location).Path
# 极小 checkpoint（参数标签即参数量，symbols 固定 26）
& ..\.venv\Scripts\python.exe -m tools.train_mixed_logic --seed 0 --gln-width 6 --router-width 4 `
    --output outputs/mixed-logic-floor-w6-20261212 `
    --measurements docs/measurements/mixed-logic-floor-w6-20261212-seed-0.json
# 代数迁移扫描（含未训练对照）
& ..\.venv\Scripts\python.exe -m tools.algebra_transfer --family pow --steps 2,4,8,12,24,40 --problems 8 `
    --models outputs/mixed-logic-depth-control-20261212/seed-0 outputs/mixed-logic-floor-w6-20261212/seed-0 `
    --random-widths 32,16,8,4 --json docs/measurements/algebra-transfer-pow-20261212.json
# 深链复刻与单元测试
& ..\.venv\Scripts\python.exe -m tools.deep_mixed_logic --model outputs/mixed-logic-floor-w6-20261212/seed-0 --hops 48,128,256 --segment 8
& ..\.venv\Scripts\python.exe -m unittest tests.test_algebra_transfer
```

测量件：`docs/measurements/algebra-transfer-pow-20261212.json`（10 模型 × 6 深度 × 8 题，每格含 `text/path/ops/status/reads/segments/failures`）、`docs/measurements/algebra-transfer-linear-20261212.json`（4 模型 × 4 档 × 10 题）、`docs/measurements/algebra-transfer-floor-20261212.json`、`docs/measurements/mixed-logic-tiny-{5675,1691,563}-20261212-seed-0.json`、`docs/measurements/mixed-logic-floor-{w6,w5,w3,w4-lr10}-20261212-seed-0.json`、`docs/measurements/mixed-logic-deep-{tiny-1691,floor-w6,floor-w5}-20261212.json`。权重在 `outputs/mixed-logic-tiny-*` 与 `outputs/mixed-logic-floor-*`。
