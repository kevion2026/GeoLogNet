# 随源码发布的检查点 / Released checkpoints

本目录只包含两个模型，用于让读者能立刻复现 README 中关于神经元自路由的对比，而不必先花几分钟训练。其余实验权重
不随仓库分发（`outputs/` 已在 `.gitignore` 中排除），可用 `tools/` 下的脚本重新生成。

This directory holds exactly two models, so that the neuron-routing comparison quoted in the README can be inspected
immediately instead of after a training run. All other experiment weights are not distributed (see `outputs/` in
`.gitignore`) and can be regenerated with the scripts in `tools/`.

## 两个模型 / The two models

| | `algebra-gln-dense` | `algebra-gln-neuron-routing` |
|---|---|---|
| 神经元自路由 / `route_rounds` | 0（关闭 / off） | 3（开启 / on） |
| GLN 参数量 / parameters | 40,617 | 65,594 |
| 训练集 `train_acc` | 1.000 | 1.000 |
| 留出指数准确率 / held-out exponent | 0.824 (n=34) | **0.912** (n=34) |
| 8 跳链成功率 / 8-hop chain | 0.600 | **0.800** |
| 每步耗时（CPU, batch=172） | 18.3 ms | 115.0 ms |

两者是**同一配方的两个臂**，除 `route_rounds` 外完全相同：字母表 26 个符号、GLN 宽度 48、`message_rounds=3`、
`route_fanout=4`、`value_channels=24`、`consequent_input=False`、`commit_predicted=True`、AdamW 学习率 3e-3、
6000 步、seed=0、16 个训练指数 + 3 个留出指数 + 留出运算 `times3`。

Both are **arms of one recipe**, identical except for `route_rounds`: 26 symbols, GLN width 48, `message_rounds=3`,
`route_fanout=4`, `value_channels=24`, `consequent_input=False`, `commit_predicted=True`, AdamW at 3e-3, 6,000 steps,
seed 0, 16 training exponents plus 3 held-out exponents plus the held-out operation `times3`.

上表中的数字是**单种子**结果。架构层面的比较来自三种子的配对网格（6000 步，当前代码复跑值）：留出准确率均值
0.883 → 0.892，8 跳链均值 0.617 → **0.633**——两项差值都落在种子极差之内，因此这两个权重支持的结论是
**"+61.5% 参数不掉点"**，而不是"路由带来增益"。单看某一个种子不足以判定任何一种结论，参见
[../docs/algebra-gln-numeric-20261213.md](../docs/algebra-gln-numeric-20261213.md)。

The table above is a **single seed**. The architectural comparison is the three-seed matched grid at 6,000 steps,
re-measured under the current code: held-out mean 0.883 → 0.892 and 8-hop chain mean 0.617 → **0.633**. Both
differences sit inside the seed range, so what these weights support is "**no regression at +61.5% parameters**",
not "routing buys accuracy". One seed on its own is not evidence of either.

> **⚠️ 2026-12-13 撤回**：本节此前引用三种子均值 0.873 → 0.892、chain8 0.567 → **0.717**，并据此暗示路由带来
> +0.150 的串联增益。用发布版驱动逐格重跑后，18 个 held / chain8 / `op_acc` 单元格数字只有 8 个逐位复现，
> chain8 的配对差实际是 **+0.016**，该增益**撤回**。线程数已排除（位移最大的 seed 1 在 8 线程下两臂仍回到
> 0.912 / 0.167 / 0.600 与 0.912 / 0.333 / 0.500，与单线程逐位相同），所以发布值属于一个已不存在的代码状态。
> 可复现数字见
> [../docs/neuron-self-routing-20261213.md](../docs/neuron-self-routing-20261213.md) §6.1a，以及 §7.6 的
> `learned` 臂：留出 0.912 / 0.912 / 0.853（均值 0.892），chain8 0.800 / 0.500 / 0.600（均值 **0.633**）。

> **⚠️ Retracted (2026-12-13)**: this section used to quote three-seed means of 0.873 → 0.892 held and
> 0.567 → **0.717** chain8, implying a +0.150 chaining gain from routing. Re-running the published driver cell by
> cell reproduces only 8 of its 18 held / chain8 / `op_acc` figures, and the paired chain8 difference is
> **+0.016** — the gain is **retracted**. Thread count is excluded (seed 1, whose cells moved most, returns
> 0.912 / 0.167 / 0.600 and 0.912 / 0.333 / 0.500 at 8 threads, digit-identical to one thread), so the published
> cells belonged to a code state that no longer exists.
> Reproducible figures: §6.1a of [../docs/neuron-self-routing-20261213.md](../docs/neuron-self-routing-20261213.md),
> and the `learned` arm of §7.6 — held 0.912 / 0.912 / 0.853 (mean 0.892), chain8 0.800 / 0.500 / 0.600
> (mean **0.633**).

## 这些模型会、不会做什么 / What these models do and do not do

**会 / They do**

- 在极简形式化代数语言上，把"起始方程 + 许可操作"的变换**由 GLN 网络自己产出**：给定输入符号的数值特征与规则的
  前件，网络提交结论指数。算术合法性判定由工具侧给出。
  Produce the transformation **inside the GLN** on a minimal formal algebra: given numeric features of the input
  symbol and the rule's antecedent, the network commits the conclusion exponent. Arithmetic legality is checked
  tool-side.
- 对从未作为操作数出现过的指数带做外推（6000 步训练下连续 6 宽留出带可达 0.933，见主报告）。
  Extrapolate to exponent bands that never appeared as operands (0.933 on a six-wide held-out band at 6,000 steps).

**不会 / They do not**

- 不是通用算术器。数值表覆盖的是训练时的值域；越界、反向运算与乘法的留出表现明显更弱（`times3` 约 0.17–0.33，
  样本只有 8 条）。
  Not a general arithmetic engine. The magnitude table covers the training range; out-of-range values, the reverse
  direction, and multiplication are clearly weaker (about 0.17–0.33 on `times3`, with only 8 samples).
- 不含语言建模能力，与 `GeoLogNetForCausalLM` 是两条独立的训练路径。
  No language capability: these are a separate training path from `GeoLogNetForCausalLM`.
- 尚未接入文本入口 `tools/infer_mixed_logic.py`，路由结论在头级别（`model.gln`）验证。
  Not wired into the text entry point; routing is validated at head level.

## 文件构成 / Contents of each folder

```text
mixed_logic_config.json   MixedLogicConfig 的全部字段 / every MixedLogicConfig field
mixed_logic_model.pt      state_dict（含数值表 symbol_values，已注册为 buffer）
                          state_dict, including the symbol_values magnitude table (a registered buffer)
```

数值表存在权重里，因此加载后无需再提供代数定义即可复现同样的输入编码。

The magnitude table is stored inside the weights, so a loaded model reproduces the same input encoding without an
external algebra definition.

## 加载 / Loading

```python
from geolognet import MixedProofReasoner

model = MixedProofReasoner.from_pretrained('checkpoints/algebra-gln-neuron-routing').eval()
print(model.config.route_rounds, tuple(model.symbol_values.shape))  # 3  (26, 24)
```

## 实测路由拓扑 / The measured routing topology

**中文** 在这份权重上逐轮捕获被选中的边（88 条真实训练转移、`symbols=26`、`route_fanout=4`；
`python -m tools.probe_route_topology --perturb`，边集合由核自身的 `selection()` 还原）：

| 轮次 | 每个样本到达的目标数 | 全批有入边的神经元 | top-6 占全部入边 | 自环 | 目的地 Jaccard | 有效接收者 | 打分离散度 | 入选边界间隔 |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.12 / 26 | 6 / 26 | 1.000 | 3.8% | 0.656 | 5.43 | 3.281 | 0.091 |
| 1 | 4.44 / 26 | 9 / 26 | 0.887 | 3.7% | 0.536 | 7.10 | 3.643 | 0.487 |
| 2 | 5.19 / 26 | 18 / 26 | 0.876 | 4.1% | 0.427 | 8.19 | 3.684 | 0.085 |

**English** Edges selected by this weight, captured round by round (88 real training transitions; `symbols=26`, `route_fanout=4`; `python -m tools.probe_route_topology --perturb`, the edge set recovered through the kernel's own `selection()`):

| Round | Destinations reached per sample | Neurons with any incoming edge | Top-6 share of incoming edges | Self-loops | Destination Jaccard | Effective receivers | Score dispersion | Selection margin |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.12 / 26 | 6 / 26 | 1.000 | 3.8% | 0.656 | 5.43 | 3.281 | 0.091 |
| 1 | 4.44 / 26 | 9 / 26 | 0.887 | 3.7% | 0.536 | 7.10 | 3.643 | 0.487 |
| 2 | 5.19 / 26 | 18 / 26 | 0.876 | 4.1% | 0.427 | 8.19 | 3.684 | 0.085 |

**中文** 关键对照：把同一配置的核换成**未训练**权重、喂同样的 88 条转移，目的地 Jaccard 恰好 **1.000**、
全批只有 4 个接收者、打分离散度 0.002–0.006、边界间隔 ≤0.010——一个**完全固定**的稀疏骨干。但把同一个
未训练核改喂**不相关的随机状态**，26 个槽位全部成为接收者、top-6 占 0.318、Jaccard 0.100。所以塌缩来自
**任务状态的几何 + 平坦打分场上 `topk` 的序号破平**，不是机制偏爱枢纽。训练把离散度抬高两个数量级、
Jaccard 从 1.000 降到 0.43–0.66、有效接收者从 4.00 升到 5.43–8.19，第 2 轮全批并集到 18/26；抹掉幅值块
后 88/88 条转移的目的地集合都变化（Jaccard 0.000）。结论：这份权重是**一条窄的、部分随输入变化的稀疏
骨干上的三轮带门控汇聚**——既不是固定骨干，也还不是内容寻址图。**2026-12-13 追加干预实验后，后半句要再收紧
一步**：`tools/ablate_route_selection.py` 在不改权重的前提下删掉全部选边，34 条留出答案**一条不变**；把每个输入
换成别的输入的集合，同样一条不变；整段跳过路由块才掉 0.088 留出 / 0.125 chain8。也就是说这份权重的增益来自路由
块新增的每槽循环重写，"选了哪些边"目前测不出因果作用。引用这份权重时请连同本节与
[技术报告 §7.6–§7.7](../docs/neuron-self-routing-20261213.md) 一起说明。

**English** The decisive control: with the *untrained* kernel of this same configuration, fed the same 88
transitions, the destination Jaccard is exactly **1.000**, only 4 neurons receive traffic anywhere in the
batch, dispersion is 0.002–0.006 and the boundary margin ≤0.010 — a **fully fixed** sparse backbone. Feed
that same untrained kernel **uncorrelated random states** instead and all 26 slots become receivers, the
top-six share falls to 0.318 and Jaccard to 0.100. So the collapse comes from **the geometry of the task
states plus `topk`'s index tie-breaking on a near-flat score field**, not from the mechanism preferring
hubs. Training lifts dispersion by two orders of magnitude, drops Jaccard from 1.000 to 0.43–0.66, raises
effective receivers from 4.00 to 5.43–8.19, and moves the destination set of 88/88 transitions when the
magnitude block is erased (Jaccard 0.000). These weights are therefore *three rounds of gated aggregation
over a narrow, partly input-dependent sparse backbone* — neither a fixed backbone nor yet a
content-addressed graph. **A follow-up intervention, dated 2026-12-13, tightens the second half**: with
`tools/ablate_route_selection.py` the weights are untouched and only the executed edge set is replaced —
deleting every edge leaves all 34 held-out predictions identical, handing each input another input's set
does the same, and only skipping the routing block costs 0.088 held and 0.125 chain8. Whatever these
weights gained, it came from the per-slot rewrite the block adds, not from which edges it selected. Please
report this, together with [the technical report §7.6–§7.7](../docs/neuron-self-routing-20261213.md),
alongside any use of them.

> **⚠️ 本节上一版的表格数字（7.28 / 8 / 0.927 / 离散度 1.135）同样作废**，原因不是结论而是探针：hook 按调用
> 顺序触发，`forward` 每轮先 `route_send` 再 `route_score`，旧工具把 `[B,S,8]` 的 send 张量当成打分场统计，
> 分母仍印 26——"8 / 26 个接收者"其实是 8 个通道。修正后接收者为 6、top-6 占比为 1.000，"随机输入同样塌到
> 6–7 个"那句也随之作废。抓到它的是"已提交 JSON 必须等于现场重测"这条回归断言。

> **⚠️ An earlier version of this table (7.28 / 8 / 0.927 / dispersion 1.135) is void for a different
> reason: the probe, not the conclusion.** Forward hooks fire in call order and `forward` calls
> `route_send` before `route_score`, so the old tool summarised the `[B,S,8]` send activations as if they
> were the score field while printing `symbols=26` as the denominator — "8 / 26 receivers" was 8 channels.
> Corrected, round 0 has 6 receivers and a 1.000 top-six share, and the claim that random states concentrate
> the same way does not survive. The regression assertion comparing the committed JSON against a fresh probe
> is what caught it.

> **⚠️ 更早版本本节写的是"未训练核 26 个神经元全部参与、top-6 占 30%，故集中是训练结果"，已撤回**：那条对照用了不同的字母表规模（`symbols=30`）与不同的分母（逐样本而非全批），无法用已提交的探针复现。补齐同配置对照后结论相反。
> **⚠️ An earlier version of this section claimed the concentration was learned, citing an untrained reference of 26/26 neurons and a 30% top-six share. Withdrawn:** that reference used a different alphabet size (`symbols=30`) and a different denominator (per-sample, not per-batch), and does not reproduce under the committed probe. With a matched control the conclusion reverses.



## 重新生成 / Regenerating

```bash
python -m tools.train_algebra_release
# 指定输出位置与种子 / choose a folder and seed
python -m tools.train_algebra_release --seed 1 --checkpoints .tmp/seed1
```

测量件写入 `docs/measurements/algebra-release-checkpoints-20261213.json`，包含环境（Python / torch 版本）、完整配方、
两个臂的全部指标与参数量差值。

The run also writes `docs/measurements/algebra-release-checkpoints-20261213.json`, recording the environment, the full
recipe, every metric for both arms, and the parameter delta.

## 许可 / License

与代码相同：[MIT](../LICENSE)。/ The same MIT license as the code.
