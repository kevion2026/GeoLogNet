# 变更日志 / Changelog

本项目的所有重要变更都记录在此文件。

格式遵循 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [语义化版本](https://semver.org/lang/zh-CN/)。

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow
[Semantic Versioning](https://semver.org/).

判定标准：**影响已发表数字或公开接口的改动才算作版本变更**；文档措辞与实验报告的更正不单列版本，直接在
`docs/` 对应文件中以 ⚠️ 更正块记录。

A change gets a version entry when it alters a published figure or the public interface. Wording changes and
corrections to experiment reports are not versions; they are recorded as ⚠️ correction blocks inside `docs/`.

---

## [0.2.0] - 2026-12-13

神经元级自路由 / Neuron-level self-routing.

### Added / 新增

- **`MixedLogicConfig.route_rounds` / `route_width` / `route_fanout`：GLN 核内的神经元级稀疏转发。** 每对有序神经元经
  拼接 + MLP 打分，硬 top-k 选边，边权 `sigmoid` 且**跨目标不归一化**。不是注意力：不存在 query·key 点积，也没有
  softmax。默认 `route_rounds=0` 时相关模块不创建，旧路径逐位不变。
  **`MixedLogicConfig.route_rounds` / `route_width` / `route_fanout`: neuron-level sparse forwarding inside the GLN
  core.** Each ordered neuron pair is scored by an MLP over the concatenation of two projections, a hard top-k keeps
  the edges, and the `sigmoid` weights are **not normalised across destinations**. It is not attention: there is no
  query·key product and no softmax. With the default `route_rounds=0` the modules are never created and the old path
  stays bit-identical.
- **等预算配对对比工具 `tools/compare_algebra_routing.py`**：除 `route_rounds` 外所有条件相同，报告均值与极差，
  并显式标注差值是否超出种子噪声。
  **`tools/compare_algebra_routing.py`**: a matched-budget pairwise driver that varies only `route_rounds` and reports
  mean, range, and whether the gap exceeds seed noise.
- **发布检查点与生成脚本 `tools/train_algebra_release.py`**：`checkpoints/algebra-gln-dense`（40,617 参数）与
  `checkpoints/algebra-gln-neuron-routing`（65,594 参数），同一 6000 步配方，仅路由开关不同。
  **`tools/train_algebra_release.py`** and the two released checkpoints, produced from one 6,000-step recipe that
  differs only in the routing switch.
- **`tests/test_neuron_routing.py`（13 项）**：锁定默认关闭、扇出精确、目标不重复、非自环为主、梯度到达路由参数、
  `route_fanout > symbols` 报错、数值表随检查点往返、缺表时报错等不变量。
  **`tests/test_neuron_routing.py` (13 tests)**: pins the invariants — off by default, exact fan-out, distinct
  destinations, not self-centred, gradients reaching the routing tensors, validation of `route_fanout`, and the
  magnitude table surviving a round-trip or failing loudly.
- **测量件** `docs/measurements/algebra-routing-compare-20261213.json`（1500/3500 步网格）与
  `algebra-routing-compare6k-20261213.json`（6000 步收敛对照）。
  Measurement files for the under-trained grid and the converged comparison.
- **路由拓扑探针 `tools/probe_route_topology.py`**：GLN 核只返回两个头输出、不返回选中的边，因此该工具用
  forward hook 复算 `topk` 掩码，输出每轮的每样本目标数、全批接收者、top-q 入边占比、自环率、打分离散度
  与入选边界间隔，并提供 `--untrained` 与 `--random-inputs` 两个对照臂。配套测量件
  `route-topology-{released,untrained,untrained-random}-20261213.json`。
  **`tools/probe_route_topology.py`**: the kernel returns only its two heads, so this tool hooks `route_score` /
  `route_send` and re-derives the top-k mask, reporting per-round destinations per sample, batch receivers, top-q
  incoming share, self-loop rate, score dispersion and selection margin, with `--untrained` and `--random-inputs`
  controls. Measurements committed alongside.
- **技术报告 `docs/neuron-self-routing-20261213.md`**（英文，完整架构 + 机制形式化 + 全部代数实验 + 对照与限制）。
  **`docs/neuron-self-routing-20261213.md`**: the full English technical report on the mechanism.
- **持续集成** `.github/workflows/tests.yml`：Linux 与 Windows，Python 3.11 与 3.13，运行全套 unittest 加两个静态检查。
  **CI**: `.github/workflows/tests.yml` runs the full unittest suite plus both static checks on Linux and Windows.

### Changed / 变更

- **数值编码表 `symbol_values` 现为注册的 buffer**，随 `save_pretrained` 写入 `state_dict`。此前它是普通属性，
  保存的检查点不含数值表，重载后结论头会在**全零表**上打分——静默产出垃圾预测。
  **`symbol_values` is now a registered buffer** and therefore part of `state_dict`. It used to be a plain attribute,
  so a saved checkpoint carried no magnitude table and the reloaded model scored conclusions against an
  **all-zero table**, silently producing garbage.
- **缺表行为由静默改为报错**：`value_channels > 0` 而数值表为空时抛出 `ValueError`，不再返回全零。
  **A missing table now fails loudly**: with `value_channels > 0` and an empty table the code raises `ValueError`
  instead of returning zeros.
- **检查点格式选择由"格式优先"改为"新鲜度优先"**。`from_pretrained` 过去总是先读 `model.safetensors`；若在缺少
  safetensors 的环境下重新保存，旧的 safetensors 文件会盖掉刚写入的权重。现在两个文件同时存在时取修改时间较新者。
  **Weight-format selection moved from format-priority to freshness-priority.** `from_pretrained` always preferred
  `model.safetensors`, so re-saving without safetensors installed let an abandoned checkpoint override the weights just
  written. When both files exist, the newer one now wins.
- **测试套件的临时目录统一使用 `ignore_cleanup_errors=True`**，消除 Windows 上 26 个与本意无关的清理错误。
  **Test temp folders now pass `ignore_cleanup_errors=True`**, removing 26 Windows cleanup errors unrelated to what
  the tests were asserting.
- **撤回一处路由解释**：README 与模型卡此前称"发布权重学到的拓扑塌成枢纽，而未训练同构核 26 个神经元全部参与
  （top-6 占 30%），故集中是训练结果"。该未训练对照取自 `symbols=30` 且分母为逐样本而非全批，无法用已提交探针复现。
  同配置同统计量的对照显示未训练核**更**集中（5/26 接收者、top-6 占 1.000，随机输入亦然），因此枢纽来自初始化
  与打分几何，而非优化器选择；链式增益的归因相应改为"固定稀疏骨干上的带权重分阶段汇聚"。原文保留并加 ⚠️ 更正块。
  **Withdrawn interpretation of the routing topology.** The README and model card stated that hub concentration was a
  learned property, citing an untrained reference that used all 26 neurons with a 30% top-six share. That reference came
  from a different alphabet size (`symbols=30`) and a different denominator (per-sample rather than per-batch) and does
  not reproduce under the committed probe. With a matched control the untrained kernel is *more* concentrated
  (5/26 receivers, top-six share 1.000, also on random inputs), so the hub is an artefact of initialisation and score
  geometry. The chain gain is now attributed to weighted staged aggregation over a largely fixed sparse backbone.
  The original text is kept with a ⚠️ correction block.

### Fixed / 修复

- 全库测试从 `Ran 392 / 26 errors` 变为 `Ran 406 / OK (skipped=1)`，**首次 0 error、0 failure**。
  The suite went from `Ran 392 / 26 errors` to `Ran 406 / OK (skipped=1)`: **zero errors, zero failures** for the first time.
- 修复 `tools/algebra_memory_chain.py` 中链式评测对非法操作 `break` 后仍记为 `clean` 的问题，该缺陷曾把 4/8/16 跳
  的账本成功率虚报为 0.825/0.775/0.800。修正后为 0.850/0.700/0.625。
  Fixed the chain evaluation treating a `break` on an illegal operation as a clean run, which had inflated the
  ledger-carried success rates at 4/8/16 hops from the true 0.850/0.700/0.625 to 0.825/0.775/0.800.

### Known limitations / 已知限制

- 两个决定性对照未跑：**冻结拓扑**（目标集合固定为未训练时的选择，只训 gate 权重）与**随机固定子集**
  （用随机 \(k\) 元组替代 `route_score` 的 top-\(k\)）。由于集中现象在初始化就存在，这两个实验才能判定
  "可学习的选择"是否真的有贡献；在此之前 8 跳链的增益只能归因于子集式带权重汇聚。
  Two decisive control arms are unrun: **frozen topology** (destinations fixed at their untrained selection, only the
  gate weights trained) and **random fixed subsets** (a random \(k\)-tuple replacing `route_score`'s top-\(k\)). Because
  the concentration predates training, only these can establish whether the *learnable* selection contributes anything;
  until then the chain gain is attributable to subset-selective weighted aggregation.
- 自路由在**头级别**（直接调用 `model.gln`）验证，尚未接入 `tools/infer_mixed_logic.py` 文本入口，也未与
  `verify_certificate` 的复算语义（`commit_predicted`）对齐。
  Self-routing is validated at head level (`model.gln`) and is not yet reachable from `tools/infer_mixed_logic.py`,
  nor reconciled with `verify_certificate` under `commit_predicted`.
- 主线传播基准（48/128/256 跳深链、1,136 参数下界）未在 `route_rounds > 0` 下重训，因此"主线无退化"仅由默认关闭保证。
  The mainline benchmarks have not been retrained with `route_rounds > 0`; "no regression on the mainline" is guaranteed
  only by the feature being off by default.
- 训练成本随 `batch × symbols² × route_rounds` 增长：CPU、batch=172 时每步 18.3 ms（route=0）→ 115.0 ms（route=3）。
  Training cost grows with `batch × symbols² × route_rounds`: on CPU at batch 172, 18.3 ms per step becomes 115.0 ms.

---

## [0.1.0] - 2026-12-12

### Added / 新增

- `geolognet.mixed_logic`：合取/析取规则的前向链适配器（GLN 18,121 参数、路由器 707 参数），与等式/有向模型共用
  同一个执行器；三种子在各自 240 道留出题目上完成全部正例证明、错误证明数 0。
  `geolognet.mixed_logic`: a forward-chaining adapter for conjunction and disjunction (18,121 GLN parameters, 707
  router parameters) on the same executor; three seeds complete every positive proof on 240 held-out problems each.
- 长链控制修复：控制标签改为在真实执行轨迹上重标，训练显式铺开为 1–8 跳串行链；144 道链题按跳数分桶后每桶
  `clean_success` 1.000、`control_errors` 0。此前 5–7 跳上存在 34–60/60 道"目标不在自己知识集里却宣布完成"。
  Long-chain control fix: control labels are relabelled on the real execution trace and training is spread explicitly
  over 1–8 hop chains, giving `clean_success` 1.000 and `control_errors` 0 in every depth bucket of the 144 chain
  problems. Before this, 34–60 of 60 problems at 5–7 hops declared completion with the goal outside their own set.
- `geolognet.mixed_memory`：分段续推 + 引理记忆，把深度上限从 26 符号（二元链 12 跳）移开；权重与参数量不变的前提下
  256 跳（513 符号）串行链证书复算通过，耗时 1.26 秒。
  `geolognet.mixed_memory`: segmented continuation with a lemma ledger moves the depth ceiling past the 26-symbol
  alphabet (12 hops for binary chains); a 256-hop (513-symbol) serial chain passes certificate re-computation in
  1.26 s with unchanged weights.
- 参数下界实验：1,136 参数（现役的 1/16.6）保持训练域 1–8 跳每桶 1.000，并在 48/128/256 跳上与 18,828 参数逐项相同；
  762 参数起全线归零。失效形状为"什么都不证"（`positive_recall` 0.0）而非乱证。
  Parameter-floor experiment: 1,136 parameters keep 1–8 hop chains at 1.000 and match the 18,828-parameter model on
  48/128/256 hops; everything from 762 parameters down collapses. The failure shape is proving nothing, not proving
  nonsense.

### Corrected / 更正

- `docs/algebra-transfer-tiny-20261212.md` 中"`strict` 1.000 即代数迁移能力"的表述被推翻：当时规则编码直接包含目标
  结论，模型可以抄回。切断该通道后 1.000 消失。原文保留并加 ⚠️ 更正块。
  The claim that "`strict` 1.000 demonstrates algebraic transfer" was withdrawn: the rule encoding contained the target
  conclusion, so the model copied it. The figure vanished once that channel was cut. The original text is kept with a
  ⚠️ correction block.
- 温度计编码存在差一错误（值 `v` 得到 `v+1` 个 1），使预测指数恒偏高 +1；修正后留出准确率 0.829 → 0.902，错误分布
  由全正转为对称。
  The thermometer encoding was off by one (value `v` produced `v+1` ones), biasing every predicted exponent by +1.
  Fixing it moved held-out accuracy from 0.829 to 0.902 and turned an all-positive error distribution into a
  symmetric one.

[0.2.0]: https://github.com/kevion2026/GeoLogNet/releases/tag/v0.2.0
[0.1.0]: https://github.com/kevion2026/GeoLogNet/commits/main
