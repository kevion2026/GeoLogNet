# 在 `route_rounds > 0` 下重训主线基准：参数涨了，结果一位没动

日期：2026-12-15。承接[神经元自路由技术报告](neuron-self-routing-20261213.md) §7.7 与[代数报告](algebra-gln-numeric-20261213.md)
“尚未完成”清单里的那一条：主线的混合逻辑传播基准（1–8 跳串行链）**从未在路由打开的状态下重训**，所以此前所有
“路由不承重”的结论都来自代数头级别（`model.gln`）的测量，没有一条来自端到端搜索。本轮补上这个对照。

一句话结论：**同一配方、同一批题、同一随机种子，只把 `route_rounds` 从 0 改成 3，1–8 跳与 3 跳基准的成功率、读取数、
路由动作数逐位相同；代价是 +11,585 个 GLN 参数（18,121 → 29,706）。** 唯一的差别在 4 个干扰项的桶上，而且方向是变差
（多读 0.8 次、多 2.8 次路由动作）。

**Abstract (EN).** The mainline mixed-logic benchmark had never been retrained with routing switched on, so every
"routing does not carry weight" claim came from head-level algebra measurements rather than from a real search. This
report closes that gap with the smallest comparison that can settle it: same recipe, same problems, same seed, with
`route_rounds` the only variable (0 vs 3, `learned` topology, fanout 4, width 8). Routing is live in the trained arm —
`route_score` runs three times per forward and the consequent logits differ from the dense arm by up to 32.79 — yet
`strict_success`, `clean_success`, average reads and average route actions reproduce digit for digit on every one of
the eight hop buckets and on the three-hop baseline, at a cost of +11,585 GLN parameters (18,121 → 29,706). The only
cell that moves is the four-distractor bucket, and it moves the wrong way (+0.80 reads, +2.78 route actions). One
seed, one recipe: this is a measurement of that cell, not a verdict on the mechanism.

## 配方

两臂共用 `tools/train_mixed_logic.py` 的全部默认训练配方（`--problems 40 --held 40 --chain-per-cell 8
--control-events 24`，GLN 240 / 路由器 150 / 控制头 100 轮、每子阶段 50 轮），种子 0。唯一变量是路由开关：

| 臂 | 命令差异 | 参数（总 / GLN） | 每次前向的 `route_score` 调用 |
| --- | --- | --- | --- |
| dense | 无（`route_rounds=0`，原始 sum-pooling） | 18,828 / 18,121 | 0（模块不构建） |
| routed | `--route-rounds 3 --route-fanout 4 --route-width 8` | 30,413 / 29,706 | 3 |

“只差一个开关”这句话是可以核验的：两臂的训练脚本都写 `route_*` 到报告配置，检查点里的 `mixed_logic_config.json`
分别记 0 与 3。routed 臂的路由块**确实在执行**——在 `route_score` 上挂 forward hook，单次前向调用 3 次；同一份
随机输入下两臂的 `consequent_logits` 最大绝对差 32.79，说明差异真的流进了读出层，不是“开关写了但没接线”。

## 结果

30 道题一组、每组 60 题，覆盖 1–8 跳串行链、3 跳基准与 4 干扰项。表中数字为 `strict_success / clean_success`，
括号内是该组平均读取数与平均路由动作数：

| 组 | dense | routed | 差值 |
| --- | --- | --- | --- |
| hops1 | 1.000 / 1.000（3.60 / 5.07） | 1.000 / 1.000（3.60 / 5.07） | 0 |
| hops2 | 1.000 / 1.000（6.10 / 13.80） | 1.000 / 1.000（6.10 / 13.80） | 0 |
| hops3 | 1.000 / 1.000（8.33 / 23.33） | 1.000 / 1.000（8.33 / 23.33） | 0 |
| hops4 | 1.000 / 1.000（10.75 / 33.82） | 1.000 / 1.000（10.75 / 33.82） | 0 |
| hops5 | 1.000 / 1.000（12.55 / 44.35） | 1.000 / 1.000（12.55 / 44.35） | 0 |
| hops6 | 1.000 / 1.000（15.42 / 57.87） | 1.000 / 1.000（15.42 / 57.87） | 0 |
| hops7 | 1.000 / 1.000（17.23 / 67.57） | 1.000 / 1.000（17.23 / 67.57） | 0 |
| hops8 | 1.000 / 1.000（19.35 / 79.30） | 1.000 / 1.000（19.35 / 79.30） | 0 |
| base3 | 1.000 / 1.000（8.28 / 23.30） | 1.000 / 1.000（8.28 / 23.30） | 0 |
| distract4 | 1.000 / 1.000（14.13 / 52.55） | 1.000 / 1.000（14.93 / 55.33） | 读取 +0.80、路由 +2.78 |

完整数字（含 `positive_recall`、`false_proof_rate`、`refused_backtracks`）在
[测量 JSON](measurements/route-retrain-20261215.json) 里，`difference` 字段就是上表最后两列的来源。

## 怎么读这个结果

- **这不是“路由无效”的证明，而是“路由在端到端搜索里还没有可测收益”的又一次复现。** 拓扑臂、入度上限臂与
  推理期删边干预此前都得出了同一方向的结论（见技术报告 §7.6/§7.7），本轮第一次把它放到真实搜索轨迹上复核：
  连“读了多少次”这种最细的记账都没有动。
- **成功率已经饱和，因此这张表只能靠过程量分辨两臂。** 两臂留出集都是 1.000，`clean_success` 与
  `false_proof_rate` 没有余量可用；能分开它们的只有读取数、路由动作数与 4 干扰项那一组的退化。
- **+64% 的 GLN 参数换来的是 0 收益加一处退化。** 18,121 → 29,706（+11,585）是一笔真实成本；在 `distract4` 上
  多读 0.8 次意味着路由带来的上下文改写让模型在干扰项更多时更难判断“读够了”。
- **一处必须说明的巧合**：hops1–8 的读取与路由动作数逐位相同，看起来像“两臂在同一条轨迹上”。它们的
  `consequent_logits` 最大差 32.79，所以并非同一条轨迹被复用；只是在这些串行链上，路由改写后的状态没有改变
  “该读哪个地址、该不该接受”的任何一次判定。这个结论只在 26 符号、二元 Horn、串行链与 4 干扰项的形状上成立。

## 限制

- **单种子、单配方**。种子 0 的两臂差异为 0，不等于三个种子上都是 0；本表不宣称任何方向上的稳定性。
- 成功率的噪声底：留出 1 行 = 0.029，单格运算 = 0.167，链题 1 条 = 0.050。本轮所有差值为 0 或落在 1 条链题
  （0.0167）量级，因此“差值”一词只能按过程量解读。
- 路由开关的 2 臂只覆盖 `learned` 拓扑、`fanout=4`、`width=8`、`gru` 写回；`frozen`/`random`/`inbound_cap` 的
  端到端重训仍未做。
- 训练脚本此前根本没有路由参数（`MixedLogicConfig(...)` 只传 6 个字段），所以“从未重训”的根因是**入口缺失**，
  不是没跑。本轮同时补上了这个入口与它的两项测试（`TrainingSwitchTests`）。

## 复现

```powershell
Set-Location <此仓库的克隆目录>
$env:PYTHONPATH = (Get-Location).Path
$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'

# 两臂，只差一个开关；CPU 单线程，每臂约 4–6 分钟
python -m tools.train_mixed_logic --problems 40 --held 40 --chain-per-cell 8 --control-events 24 `
  --seed 0 --output outputs/route-arm-dense-20261215
python -m tools.train_mixed_logic --problems 40 --held 40 --chain-per-cell 8 --control-events 24 `
  --seed 0 --route-rounds 3 --route-fanout 4 --route-width 8 --output outputs/route-arm-learned-20261215
```

```powershell
# 同批题对比；group 的种子与 tools.eval_mixed_logic 一致，因此数字与仓库其它报告可比
python -m tools.eval_mixed_logic --checkpoints outputs/route-arm-dense-20261215 --seeds 0 --count 60 `
  --extra learned=outputs/route-arm-learned-20261215/seed-0
```