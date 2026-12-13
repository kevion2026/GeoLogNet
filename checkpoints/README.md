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

上表中的数字是**单种子**结果。架构结论来自三种子的配对网格（6000 步）：留出准确率均值 0.873 → 0.892（种子极差
0.088 → 0.030），8 跳链均值 0.567 → **0.717**。单看某一个种子不足以判定增益，参见
[../docs/algebra-gln-numeric-20261213.md](../docs/algebra-gln-numeric-20261213.md)。

The table above is a **single seed**. The architectural claim comes from the three-seed matched grid at 6,000 steps:
held-out mean 0.873 → 0.892 (seed range 0.088 → 0.030) and 8-hop chain mean 0.567 → **0.717**. One seed on its own is
not evidence of a gain.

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
`python -m tools.probe_route_topology`）：

| 轮次 | 每个样本到达的目标数 | 全批有入边的神经元 | top-6 占全部入边 | 自环 | 打分离散度 | 入选边界间隔 |
|---|---|---|---|---|---|---|
| 0 | 7.28 / 26 | 8 / 26 | 0.927 | 4.0% | 1.135 | 0.212 |
| 1 | 7.25 / 26 | 8 / 26 | 0.953 | 4.0% | 1.409 | 0.318 |
| 2 | 7.30 / 26 | 8 / 26 | 0.927 | 4.2% | 1.432 | 0.253 |

**English** Edges selected by this weight, captured round by round (88 real training transitions; `symbols=26`, `route_fanout=4`; `python -m tools.probe_route_topology`):

| Round | Destinations reached per sample | Neurons with any incoming edge | Top-6 share of incoming edges | Self-loops | Score dispersion | Selection margin |
|---|---|---|---|---|---|---|
| 0 | 7.28 / 26 | 8 / 26 | 0.927 | 4.0% | 1.135 | 0.212 |
| 1 | 7.25 / 26 | 8 / 26 | 0.953 | 4.0% | 1.409 | 0.318 |
| 2 | 7.30 / 26 | 8 / 26 | 0.927 | 4.2% | 1.432 | 0.253 |

**中文** 关键对照：把同一配置的核换成**未训练**权重、喂同样的 88 条转移，接收者只剩 5 个、top-6 占
1.000、打分离散度仅 0.10、边界间隔 0.02；再喂**随机状态**（打乱输入相关性）仍是 6–7 个接收者、
top-6 占 0.996–1.000。也就是说**流量塌到少数枢纽发生在训练之前**：打分场接近平坦时 `topk` 退化为
"按序号取前几个"。训练把离散度抬高约 11 倍、接收者从 5 提到 8，但没有让路由变成内容寻址的图。
因此这份权重的正确描述是：在一条**大致固定的稀疏骨干**上做三轮带权重汇聚。引用这份权重时请连同本节
与[技术报告 §7](../docs/neuron-self-routing-20261213.md) 一起说明。

**English** The decisive control: with the *untrained* kernel of this same configuration, fed the same 88
transitions, only 5 neurons receive traffic, the top six hold 1.000 of incoming edges, score dispersion is
0.10 and the boundary margin 0.02; fed **random** states it concentrates just as hard (6–7 receivers,
top-6 share 0.996–1.000). The hub therefore exists **before training** — with a nearly flat score field,
`topk` degenerates into taking the lowest indices. Training raises dispersion about 11× and receivers from
5 to 8, but does not turn routing into a content-addressed graph. The correct description of these weights
is *three rounds of weighted aggregation over a largely fixed sparse backbone*. Please report this, together
with [the technical report §7](../docs/neuron-self-routing-20261213.md), alongside any use of them.

> **⚠️ 早先版本本节写的是"未训练核 26 个神经元全部参与、top-6 占 30%，故集中是训练结果"，已撤回**：那条对照用了不同的字母表规模（`symbols=30`）与不同的分母（逐样本而非全批），无法用已提交的探针复现。补齐同配置对照后结论相反。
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
