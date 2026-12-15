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

## [0.3.2] - 2026-12-15

### Added / 新增

- **加载期开关按"是否改动参数集"分级**。`MixedProofReasoner.from_pretrained(path, **overrides)` 现在接受
  `route_rounds`、`route_fanout`、`route_incoming_norm`、`route_inbound_cap`：这四个在 `learned` 核上都是零参数开关——
  路由的五个模块每轮复用，轮数变多只是多走几遍同一组权重。会改动参数集或张量形状的（`route_rounds` 在 0 与非 0
  之间切换、`route_width`、`route_rewrite`、`route_topology`，以及给 dense 检查点开路由）一律在 `from_pretrained`
  处点名拒绝，不交给 `load_state_dict` 静默重初始化；键集合比对作为清单不完整时的兜底。`tools/infer_mixed_logic.py`
  同步暴露 `--route-rounds/--route-fanout/--route-incoming-norm/--route-inbound-cap`。
  **分量**：把发布权重从 3 轮走到 6 轮，66,301 个参数逐个张量相同，`route_score` 实际执行 6 次——报告 §3.2 的
  "通信深度是独立旋钮"由此变成可执行断言，而不是构造参数时的说法。任何已发表准确率与参数表都没有改动。
  **Checkpoint switches are now graded by what they cost.** `MixedProofReasoner.from_pretrained(path, **overrides)`
  accepts `route_rounds`, `route_fanout`, `route_incoming_norm` and `route_inbound_cap`, all of which are
  parameter-free on a `learned` kernel: the five routing modules are reapplied each round, so a higher round count
  walks the same weights further. Anything that adds, removes or resizes a tensor — `route_rounds` across zero,
  `route_width`, `route_rewrite`, `route_topology`, or switching routing on for the dense checkpoint — is refused by
  name instead of being answered by a silent reinitialisation, with a key-set comparison as the backstop. The four
  switches are also exposed as CLI flags on `tools/infer_mixed_logic.py`. Walking the released weights from 3 rounds
  to 6 leaves all 66,301 parameters identical tensor by tensor while the scorer executes six times, which turns §3.2's
  "communication depth is its own knob" into an executable claim. No published figure or parameter count changed.
- **训练入口能开路由了**。`tools/train_mixed_logic.py` 新增 `--route-rounds`（默认 0，保持固定核）、
  `--route-fanout`、`--route-width`、`--route-topology`、`--route-incoming-norm`、`--route-inbound-cap`、
  `--route-rewrite`，逐项落进 `MixedLogicConfig` 并被写进报告配置。此前训练脚本只传 6 个字段，"route0 vs route3"
  的两臂对照根本无从跑起——这是"主线基准在 `route_rounds > 0` 下重训"那条未完成项的前置。默认值逐项保持旧行为。
  **The training entry point can turn routing on.** `tools/train_mixed_logic.py` gains `--route-rounds` (0 by
  default, keeping the fixed kernel), `--route-fanout`, `--route-width`, `--route-topology`,
  `--route-incoming-norm`, `--route-inbound-cap` and `--route-rewrite`, each forwarded into `MixedLogicConfig` and
  recorded in the report. Until now the trainer passed six fields and a "route0 vs route3" arm comparison could not
  be run at all, which is the precondition for the outstanding retrain of the main benchmark under routing. Every
  default preserves the old behaviour.
- 新增 `CheckpointOverrideTests` 9 项、证书诚实性 3 项、`TrainingSwitchTests` 2 项与空栈契约 2 项，全套因此为
  **448 项、0 failure、0 error（1 跳过）**；README 徽标、`CONTRIBUTING.md` 与两份报告的计数已按 448 同步。
  **Nine `CheckpointOverrideTests`, three certificate-honesty tests, two `TrainingSwitchTests` and two empty-stack
  contract tests added**, bringing the suite to **448 tests, 0 failures, 0 errors** (1 skip); the README badge,
  `CONTRIBUTING.md` and both reports now carry 448.

### Fixed / 修复

- **深度证明的证书可以把网络没做过的推导记在它名下**。`DeepMixedProver.prove` 在每段成功后，对 `batch` 里每条规则
  无条件按规则自身的 `(kind, left, right, consequent)` 记一条引理。默认模式（`commit_predicted=False`）下这不构成
  问题，因为 `infer` 只在 `derived == node.consequent` 时提交；但 `commit_predicted=True` 的检查点让 GLN 自己命名
  结论、从不读 `consequent` 字段，此时只要段末目标字母落在 `report.known` 里，就会签出一份"网络从没走过那两步"的
  证书，而 `verify_certificate` 照常通过——它复算的是规则集，不是轨迹。现在每条计划的规则都必须在 `trace.derived`
  里有一条 `sources[0]` 指向该规则节点、`added` 含该结论字母的提交记录，否则整段判 `segment_failed`、不写任何
  引理，`failures` 点名缺哪几条。按节点地址而不是符号集合判定，所以"字母对了但来自别的节点"同样被拒。
  **已发表数字不受影响**：`mixed-logic-depth-control-20261212/seed-0` 在 48/128/256 跳上改动前后逐项相同
  （`proved`/`verified` 均为真，引理 48/128/256，段 6/16/32），因为它走的是默认分支。
  **A deep-proof certificate could credit the network with derivations it never made.** After each successful
  segment `prove` recorded one lemma per planned rule, borrowing the rule's own
  `(kind, left, right, consequent)`. Under the default `commit_predicted=False` that is sound, because `infer`
  only commits when `derived == node.consequent`; but a `commit_predicted=True` checkpoint names its own
  conclusion and never reads that field, so a segment ending `proved` on the goal letter alone still produced a
  certificate claiming two intermediate steps — and `verify_certificate` passed it, since it replays the rule
  set rather than the trace. A lemma is now recorded only when `trace.derived` contains a commit whose
  `sources[0]` is that rule's node and whose `added` holds that rule's conclusion letter; otherwise the segment
  is `segment_failed`, no lemma is written, and `failures` names the missing rules. The test is on the node
  address, so a right letter arriving from the wrong node is refused too. Published figures are unchanged:
  `mixed-logic-depth-control-20261212/seed-0` reproduces identically at 48/128/256 hops before and after
  (proved and verified, 48/128/256 lemmas, 6/16/32 segments), because it takes the default branch.
- **空栈上的 `BACKTRACK` 曾把一次已走完的搜索报成 `control_error`**。控制头在“栈空且已无可读候选”这一状态上会给出
  BACKTRACK（2–3 节点题上就足够显形），执行器按约定把这种非法动作变成 `control_error`，于是负例既没有证明也没有
  “没证出来”这个答案。现在执行器拒绝该动作、计入新的 `trace.refused_backtracks`，并以 `not_proved` 收尾；**不**替换成
  手写读取（那是 `test_bad_control_is_not_replaced_by_a_handwritten_policy` 禁止的）。同一批 60 道 1 跳题、同一批权重：
  seed-0 与 seed-2 的 `clean_success` 0.867 → **1.000**、`control_errors` 8 → 0、`refused_backtracks` = 8，seed-1 保持
  1.000；被拒绝次数与消失的错误数逐位相等，说明改的是后果不是判断。2–8 跳每桶仍 1.000（refused 全 0），48/128/256 跳
  深链输出与引理数不变。评测报告新增 `refused_backtracks` 字段，让“头判错了但答案仍对”这件事保持可见。
  **仍未修**：控制头本身在该状态照旧给 BACKTRACK；要真正修需把这一样本形状放进第 4 阶段采集并重训，会改动全部控制
  头数字，故单列。
  **A `BACKTRACK` on an empty stack used to report a finished search as `control_error`.** The control head asks to
  backtrack in the "empty stack, nothing left to read" state — visible even on 2–3 node problems — and the executor
  turned that illegal move into `control_error`, so a negative problem got neither a proof nor the answer "no proof
  found". The executor now refuses the move, counts it in the new `trace.refused_backtracks` and ends as
  `not_proved`; it does **not** substitute a handwritten read, which
  `test_bad_control_is_not_replaced_by_a_handwritten_policy` forbids. On the same 60 one-hop problems with the same
  weights, `clean_success` for seed-0 and seed-2 goes 0.867 → **1.000** with `control_errors` 8 → 0 and eight
  refusals each, while seed-1 stays at 1.000; the refusal count equals the number of rewritten errors, which is what
  makes this a change of consequence rather than of judgement. Depths 2–8 stay at 1.000 per bucket with no refusals,
  and the 48/128/256-hop deep proofs keep their output and lemma counts. Evaluation reports carry a
  `refused_backtracks` field so "the head was wrong and the answer was right anyway" stays visible. Still unfixed:
  the head keeps predicting BACKTRACK there; repairing it needs that sample shape in the stage-4 corpus and a
  retrain, which would move every control figure, so it is listed separately.

### Verification / 验证

- **主线基准第一次在路由打开下重训，两臂逐位相同**。同配方、同批题、种子 0，只把 `route_rounds` 从 0 改成 3：
  1–8 跳每桶与 3 跳基准的 `strict_success`/`clean_success`、平均读取数、平均路由动作数全部相同（如 8 跳
  19.35 读 / 79.30 路由），代价是 +11,585 个 GLN 参数（18,121 → 29,706）；唯一变化的 4 干扰项桶变差（+0.80 读）。
  路由确实在执行：`route_score` 每次前向调用 3 次，两臂 `consequent_logits` 最大差 32.79。数字与限制见
  [docs/route-retrain-20261215.md](docs/route-retrain-20261215.md) 与
  [测量 JSON](docs/measurements/route-retrain-20261215.json)。
  **The mainline benchmark was retrained with routing on, and the two arms tie digit for digit.** Same recipe, same
  problems, seed 0, with `route_rounds` the only change from 0 to 3: `strict_success`/`clean_success`, average reads
  and average route actions are identical in every 1–8 hop bucket and on the three-hop baseline (e.g. 19.35 reads and
  79.30 route actions at eight hops) for +11,585 GLN parameters (18,121 → 29,706); the only cell that moves is the
  four-distractor bucket, which gets worse (+0.80 reads). Routing really runs — `route_score` is called three times
  per forward and the consequent logits differ by up to 32.79. Figures and limits:
  [docs/route-retrain-20261215.md](docs/route-retrain-20261215.md).

- **CI 徽标由红转绿**。`v0.3.1`（`298a7b0`）的 `tests` 工作流 run 49100052595 在 ubuntu/3.13、ubuntu/3.11、windows/3.11、
  windows/3.13 四个矩阵组合全部通过；此前 `3e6c904`、`94252f3`、`ed8ab20` 三次运行都是 failure，也就是说徽标自 `v0.3.0`
  起就没绿过。曾以 `exit 132 (SIGILL)` 失败的 windows/3.11 在钉住 BLAS 线程数之后不再复现，但这只能说明当前配方下该组合
  稳定通过，不足以证明线程选择就是那次崩溃的成因。
  **The CI badge went green.** Run 49100052595 of the `tests` workflow passed all four matrix cells
  (ubuntu/3.13, ubuntu/3.11, windows/3.11, windows/3.13) on `v0.3.1` (`298a7b0`), after three consecutive failing runs
  (`3e6c904`, `94252f3`, `ed8ab20`) — the badge had been red since `v0.3.0`. The windows/3.11 job that died with
  `exit 132 (SIGILL)` no longer does once the BLAS thread counts are pinned, which shows the cell is stable under the
  current recipe but does not establish thread selection as the cause.
- **发布产物已在干净机器上验证**（Linux, Python 3.12.11, torch 2.15.0+cpu）。从 `v0.3.1` 标签克隆后按 CI 的安装步骤
  （`numpy` 加 `.[safetensors]`）运行全套：`Ran 434 tests ... OK (skipped=1)`；构建得 sdist 910,075 B 与 wheel 134,336 B，
  分别 `pip install --target` 之后 `geolognet.__version__ == 0.3.1`，`MixedProofReasoner.from_pretrained` 能加载发布检查点并报告
  `route_topology=learned`、26 符号、宽度 48、`route_fanout=4`，张量参数合计 66,301，其中 GLN 核 65,594（与报告 §6.3 表格的
  口径一致，差值 707 是两个头部）。在 `sys.path` 只包含安装目录、不含源码树的条件下 `tests.test_neuron_routing` 的 36 项全部通过，
  其中包含把已发表拓扑表钉在提交权重上的断言。
  **The release artifacts were verified on a clean machine** (Linux, Python 3.12.11, torch 2.15.0+cpu): a clone of the
  `v0.3.1` tag installed the way CI installs it (`numpy` plus `.[safetensors]`) runs `Ran 434 tests ... OK (skipped=1)`,
  and the built sdist (910,075 B) and wheel (134,336 B) each import as 0.3.1 when installed into a target directory.
  `MixedProofReasoner.from_pretrained` loads the released checkpoint through the installed package and reports
  `route_topology=learned`, 26 symbols, width 48, `route_fanout=4`, 66,301 tensor parameters in total of which 65,594
  are the GLN kernel — the scope of the table in §6.3 of the report, the 707 difference being the two heads. With `sys.path` limited to the
  installed directory and no source tree, all 36 `tests.test_neuron_routing` tests pass, including the assertions that
  pin the published topology table to the committed weights.

---

## [0.3.1] - 2026-12-13

跨平台发布验证 / Cross-platform release verification. `v0.3.0` 的 CI 在四种矩阵组合里红了三种，本补丁版处理它暴露的
三件事：一处按错误精度比较的回归测试、一处把"缺依赖"误报成"缺 safetensors"的静默降级、以及 CI 环境与"所有已发表
数字都在单线程下测得"这一前提不一致。公开接口与任何已发表度量数字都没有改动。
`v0.3.0`'s CI failed on three of four matrix cells. This patch addresses what that exposed: a regression assertion
comparing at the wrong precision, a silent format downgrade that blamed the wrong missing module, and a CI environment
inconsistent with the single-threaded conditions every published figure was measured under. No public interface and no
published measurement changed.

### Fixed / 修复

- **发布拓扑表的回归断言比的是不可能的精度**。`ReleasedTopologyClaims` 用 `places=2` 比较现场重测值与表值，而表值
  本身已经四舍五入到两位：在 Linux runner 上 round 2 的 `targets_per_sample` 读作 5.20，已发表是 5.19，差值恰是
  \(1/88\) —— 88 条转移里某一条的目的地出现了并列分重排，其余所有单元格（含 `receivers_batch` 与两个 share）逐位相同。
  断言改为以"边"为单位给容差（两条边宽），仍能抓住当初促成该测试的那次漂移（张量配对错误把 7.28 变成 4.12，量级是一整个
  十分位）。
  **The released-topology assertion demanded an impossible precision**: `places=2` compared a fresh measurement against
  a table value that is itself rounded to two places. On a Linux runner round 2 read 5.20 against the committed 5.19, a
  difference of exactly \(1/88\) — one tied score re-ordered inside `topk` for one of the 88 transitions — while every
  other cell, including `receivers_batch` and both shares, matched digit for digit. The bounds are now measured in
  edges (two wide), which still catches the drift the test exists for: the tensor-pairing bug it was written after moved
  `targets_per_sample` by a whole tenth (7.28 against 4.12).
- **缺哪个依赖被误报，而且降级是无声的**。`safetensors.torch` 在 numpy 缺失时抛 `ModuleNotFoundError`，被保存路径的
  `except ImportError` 吞掉并静默改写 `pytorch_model.bin`；对应测试还把原因写成「safetensors is unavailable」，而
  `safetensors` 其实装着（torch 的 CPU wheel 与 `safetensors` 都不声明 numpy，所以这是 `pip install` 环境的常态）。
  现在保存侧发出带真实缺失模块名的 `RuntimeWarning`，读取侧在拿不到阅读器时抛出点名模块的 `ImportError`（原先是裸的
  `ModuleNotFoundError`）。新增两项测试分别钉住这两条路径。
  **The missing dependency was misattributed, and the downgrade was silent**: `safetensors.torch` raises
  `ModuleNotFoundError` when numpy is absent, the save path swallowed it into `pytorch_model.bin`, and the matching test
  reported "safetensors is unavailable" on a machine where safetensors *is* installed (neither torch's CPU wheel nor
  safetensors declares numpy, so that is the ordinary `pip install` state). The writer now warns with the module that
  actually caused it and the reader raises an `ImportError` that names it, instead of a bare `ModuleNotFoundError`; two
  new tests pin both paths.
- **CI 环境与发布前提不一致**。工作流从不设置 `OMP/MKL/OPENBLAS_NUM_THREADS`，而 `docs/` 里每个数字都是在单线程下测的，
  现在在 workflow 的 `env` 里 pin 住。Windows/3.11 的 `exit 132 (SIGILL)` 是否出自 BLAS 线程选择尚未证实——pin 是这类崩溃的
  标准处置，若该作业仍然崩，就排除线程选择这个原因。CI 另外安装 `numpy` 与 `.[safetensors]`：否则跳过数与文档口径不一致
  （本机 1 项跳过 = 无 CUDA；缺 numpy 的环境是 3 项）。
  **CI did not match the conditions the figures were measured under**: the workflow set no thread limits while every
  published number came from a single-threaded run, so `OMP/MKL/OPENBLAS_NUM_THREADS` are now pinned in the job env.
  Whether the Windows/3.11 `exit 132 (SIGILL)` came from BLAS thread selection is unproven — pinning is the standard
  mitigation, and if that job still dies the cause is ruled out. CI also installs `numpy` and `.[safetensors]`, because
  otherwise the skip count contradicts the documentation (one skip here for the absent CUDA, three on a machine without
  numpy).

### Tests / 测试

- 全套 **434 项、0 failure、0 error**，在 Linux（Python 3.12）与本机 Windows（3.13）上均为绿；跳过项随可选依赖变化：
  装了 `numpy` + `safetensors` 时 1 项（无 CUDA），缺 numpy 时 3 项（另两项保护 safetensors 的写入与读取分支）。
  **434 tests, 0 failures, 0 errors**, green on Linux (Python 3.12) and on the author's Windows box (3.13); the skip
  count tracks optional dependencies — 1 (no CUDA) with `numpy` and `safetensors` installed, 3 without numpy.

---

## [0.3.0] - 2026-12-13

路由动态性的对照与度量 / Controls and metrics for routing dynamism. 这一版把 §7.6–§7.8 的对照、探针与两个写回开关
带进公开接口，并修正了随 0.2.0 发布的一处度量缺陷；`v0.2.0` 标签缺的东西（拓扑探针修正与「学习枢纽」读法的撤回）
全部包含在内。
This release carries the §7.6–§7.8 controls, probes and the two write-rule switches into the public interface, and
corrects a measurement defect shipped with 0.2.0. Everything missing from the `v0.2.0` tag — the topology-probe fix
and the retraction of the learned-hub reading — is included here.

### Changed / 结论修订

- **§6.1 的表头效应撤回复核完成：18 个单元格数字里 8 个逐位复现，chain8 的 +0.150 变成 +0.016。** 用该表自己
  的驱动逐格重跑（一格一进程、`OMP_NUM_THREADS=1`）得到稠密臂逐种子 0.824 / 0.912 / 0.912（均值 0.883，
  chain8 0.617）、路由臂 0.912 / 0.912 / 0.853（均值 0.892，chain8 0.633）；留出与 chain8 各只有 3/6 格复现，
  `op_acc` 只有 2/6，没有任何一格三项全中。六个单元格现在全部出自发布驱动本身（seed 0/2 的路由臂走
  `outputs/route3-only-20261213.py`，复用同一个 `run_cell` 与同一条 RNG 流），且三种子都与 §7.6 网格的
  `learned/cap0` 格逐位相同——两套工具测的是同一个量。线程数不是原因：位移最大的 seed 1 在 8 线程下两臂仍回到
  0.912 / 0.167 / 0.600 与 0.912 / 0.333 / 0.500，与单线程逐位相同而与发布值 0.882 / 0.500 / 0.500、
  0.882 / 0.500 / 0.750 不同，因此发布单元格属于一个已不存在的代码状态。README、`checkpoints/README.md`、
  §6.1/§6.1a/§6.2/§6.4、§1.2 C2 与摘要均已按可复现值改写，测量件
  `docs/measurements/algebra-routing-recheck-20261213.json`（含 `reproduction` 逐项对照、`thread_control`、
  `grid_agreement` 与每格来源）。seed 0 的路由臂（发布权重依赖的那一行）复跑仍为 0.912 / 0.800，§6.3 保住。
  **The §6.1 headline is retracted after a full re-measurement: 8 of 18 cell figures reproduce, and the +0.150
  chain8 gap is +0.016.** Re-running that table's own driver cell by cell (one process per cell,
  `OMP_NUM_THREADS=1`) gives dense 0.824 / 0.912 / 0.912 (mean 0.883, chain8 0.617) and routing 0.912 / 0.912 /
  0.853 (mean 0.892, chain8 0.633); three of six cells reproduce on held-out and three on chain8, two of six on
  `op_acc`, and no cell reproduces all three. Thread count is not the cause: seed 1, whose cells moved most,
  re-run at 8 threads returns 0.912 / 0.167 / 0.600 and 0.912 / 0.333 / 0.500 — identical to one thread, not to
  the published 0.882 / 0.500 / 0.500 and 0.882 / 0.500 / 0.750 — so the published cells belonged to a code state
  that no longer exists. The README, `checkpoints/README.md`, §6.1/§6.1a/§6.2/§6.4, §1.2 C2 and the abstract now
  carry the reproducible values, with `algebra-routing-recheck-20261213.json` recording the per-figure
  comparison, the thread control, and each cell's provenance.

- **§6.1 的 seed 1 单元格在当前代码下不复现（首次发现，已被上一条取代）。** 用该表自己的驱动重跑 seed 1 得到稠密臂
  0.912 / chain8 0.600、路由臂 0.912 / chain8 **0.500**，而表中记录的是 0.882 / 0.500 与 0.882 / **0.750**；
  seed 0 两个臂仍逐位复现（§6.3）。路由侧 0.500 与 §7.6 网格中同种子的 `learned` 格完全一致，说明是代码变更后
  的漂移而非网格工具差异。这是第一次发现该问题，完整复跑与撤回见上一条。
  **The seed-1 cell of §6.1 does not reproduce under the current code and the three-seed means are being
  recomputed.** Re-running that table's own driver for seed 1 returns dense 0.912 / chain8 0.600 and routing
  0.912 / chain8 **0.500** against the recorded 0.882 / 0.500 and 0.882 / **0.750**, while seed 0 still reproduces
  bit-for-bit in both arms (§6.3). The routing value equals the §7.6 `learned` cell at the same seed, so the drift
  comes from code changes rather than from the grid tooling. This was the first observation of the problem; the
  entry above is the completed re-measurement.

- **§7.6 对照网格出结果，结论是否定性的；新增 §7.7 推理期干预。** 冻结拓扑臂三种子追平学习臂（留出 0.883 对
  0.892、chain8 0.600 对 0.633，均在种子极差内），随机固定集合臂崩到 0.108；入度上限=2 三种子（12/12 格已入库）
  在 seed 0 把目的地 Jaccard 从 0.470 压到 0.169、有效接收者从 7.4 抬到 23.6 而留出/chain8 逐位不变，seed 2 反而
  收紧到 0.508 同样逐位不变，seed 1 掉 0.294 留出——不涨链、也不免费。新工具 `tools/ablate_route_selection.py` 在权重
  不变的前提下替换实际执行的边集：删光所有边后 **34 条留出答案一条不变**（`moved = 0`），而整段跳过路由块掉
  0.088 留出 / 0.125 chain8，错配（把别的输入的集合发给当前输入）同样为 0。因此已发布检查点上路由块的价值来自
  每槽位的循环重写，不是来自选了哪些边；报告 §1.2 增补 C4、摘要改写、§8.7 更新，并把验收标准写进 §7.7：任何
  动态化改动之后，"删光边"必须显著差于"照常选边"。测量件
  `docs/measurements/route-selection-ablation-20261213.json`、`docs/measurements/route-slot-split-20261213.json`、
  `docs/measurements/algebra-route-controls-20261213.json`；回归断言 `SelectionSensitivityTests`（+1 项）。
  **The §7.6 control grid came back negative and §7.7 adds an inference-time intervention.** Frozen ties learned across
  three seeds (held 0.883 vs 0.892, chain8 0.600 vs 0.633, both inside the seed spread), the random fixed set collapses
  to 0.108, and an inbound cap of 2 (all twelve cells now in) halves destination Jaccard at seed 0 (0.470 → 0.169)
  and triples effective receivers (7.4 → 23.6) with held-out and chain8 identical to the learned cell, concentrates it
  at seed 2 (0.272 → 0.508) with the same identical outcome, and costs 0.294 held-out at seed 1 — no chain gain, not
  free either. The new `tools/ablate_route_selection.py` replaces the executed edge set with
  the weights untouched: deleting every edge leaves **all 34 held-out predictions identical**, while skipping the routing
  block costs 0.088 held and 0.125 chain8, and mispairing each input with another input's set also moves nothing. The
  released block therefore contributes through its per-slot rewrite, not through its selection. Abstract and §1.2 (new
  C4) rewritten, §8.7 updated, and §7.7 records the acceptance test any dynamism change must pass. Measurements and a
  regression assertion added; the suite stood at **419 tests, 0 failures, 0 errors (1 skip)** after that round, with the README badge,
  `CONTRIBUTING.md` and both reports' counts following it (the current total is in the write-rule entry below).

### Added / 新增

- **`MixedLogicConfig.route_topology`（`learned` / `frozen` / `random`）与 `route_topology_seed`**：后两个取值把每轮的
  目的地**集合**固定下来——`frozen` 冻结未训练打分场在批次均值上选出的 top-k，`random` 用一次均匀置换抽取——只留
  门控权重可训。这是回答"动态选择本身有没有因果价值"所必需的控制臂。默认 `learned` 与已发布路径逐位相同，
  **不新增任何 checkpoint 键**（`route_mask` buffer 只在固定集合臂上分配），因此已发布权重仍以 `strict=True` 加载。
  **`MixedLogicConfig.route_topology` (`learned` / `frozen` / `random`) with `route_topology_seed`**: the latter two pin
  each round's destination *set* — `frozen` holds the batch-mean top-k chosen by the untrained score field, `random`
  draws it once from a uniform permutation — leaving only the gate weights trainable. These are the arms that decide
  whether the dynamic part of routing has causal value. The default `learned` path is bit-identical and adds **no
  checkpoint keys** (`route_mask` is allocated only for the fixed-set arms), so released weights still load strictly.
- **`MixedLogicConfig.route_inbound_cap`**：目的地侧入度上限，只允许**剪掉**已被提供的边、不允许凭空生成，
  `0`（默认）即已发布的不设限行为。用于检验 §7.1 的枢纽集中是否可被目标侧竞争打散。
  **`MixedLogicConfig.route_inbound_cap`**: a destination-side in-degree limit that may only prune offered edges and
  never invent one; `0` (default) is the published uncapped behaviour. Tests whether the hub concentration is
  dispersible by destination-side competition.
- **`MixedGLNKernel.selection()`**：边集合的唯一产生处，`forward` 与探针共用同一函数，因此报告出来的拓扑就是被执行
  的那张图，而不是可能漂移的复算。
  **`MixedGLNKernel.selection()`**: the single place the edge set is produced, shared by `forward` and the probe, so a
  reported topology is the executed graph rather than a re-derivation that can drift from it.
- **动态性度量**：探针与对比网格里每轮新增目的地 Jaccard（两样本目的地集合的平均重叠，1.0 即固定骨干）、接收者熵与
  有效接收者数 `exp(H)`；`probe_route_topology --perturb` 抹掉幅值块后重新路由并差分目的地集合。
  `compare_algebra_routing` 现在为每个单元同时保存训练后的图、**同种子未训练对照**的图与扰动敏感度。
  **Dynamism metrics**: per-round destination Jaccard, receiver entropy and effective receivers `exp(H)` in both the
  probe and the grid; `--perturb` blanks the magnitude block and diffs the destination sets. Each grid cell now carries
  its trained graph, the **same-seed untrained** control graph, and perturbation sensitivity, because any "training
  produced structure X" claim needs a control measured with the identical statistic.
- **`tests/test_neuron_routing.py` 扩到 25 项**：新增固定集合臂、入度上限、探针静态读数（`frozen`/`random` 的 Jaccard
  必须恰为 1.0）、冻结拓扑随检查点往返，以及把 §7 已发表表格钉在提交权重上的三条断言。
  **`tests/test_neuron_routing.py` grows to 25 tests**: fixed-set arms, the in-degree cap, the probe reading a static
  arm as fully static (Jaccard exactly 1.0), a frozen topology round-tripping with its checkpoint, plus three
  assertions pinning the published §7 table to the committed weights.
- **`MixedLogicConfig.route_incoming_norm`（`none` / `mean` / `rms`）与 `route_rewrite`（`gru` / `bounded`）**：前者在目的
  地聚合之后按入度或 RMS 缩放 `incoming`，后者把写回换成 `hidden + sigmoid(route_accept(hidden)) * tanh(routed)`，
  让上下文只能限幅地推动状态而不是定义状态。动机是新探针量出来的断点：已发布臂喂进重写器的上下文是状态的
  43.2–53.9 倍，更新门 43–52% 贴边、候选 41–44% 饱和，**traffic delivery 只有 0.012**——被选中边的信号在写回门口
  就死了，这正是 §7.7 里"删光边答案不变"的机制。两个开关彼此独立，可以只开一个归因。默认 `none` + `gru` 与已发
  布路径逐位相同、不新增 checkpoint 键；`bounded` 臂不再分配 GRUCell（路由参数 46,922，对发布的 65,594、稠密
  40,617），所以两种写回权重互不重叠、不能互相加载。
  **`MixedLogicConfig.route_incoming_norm` (`none` / `mean` / `rms`) with `route_rewrite` (`gru` / `bounded`)**: the
  first rescales the destination aggregate by in-degree or RMS, the second replaces the rewrite with
  `hidden + sigmoid(route_accept(hidden)) * tanh(routed)` so the context can bound a move instead of defining it. The
  reason is the measured handoff: on the released arm the context is 43.2–53.9x the state, 43–52% of update gates sit
  at an extreme and 41–44% of candidates are saturated, and **traffic delivery is 0.012** — the selected edges die at
  the rewrite, which is the mechanism behind §7.7's "deleting every edge changes nothing". The switches are
  independent so either fix can be attributed alone. Defaults (`none` + `gru`) are bit-identical and add no checkpoint
  keys; a `bounded` arm allocates no GRUCell (46,922 routing parameters against 65,594 published and 40,617 dense),
  so the two write rules carry disjoint weights.
- **`tools/probe_route_rewrite.py`**：逐轮报告门饱和、传输（喂入信号里依赖流量那部分的 RMS）与投递（写入状态之后同
  一差分的 RMS 除以传输），对照是"把每条边删掉"的同一次前向；GRU 的三个门由模块自身权重重算，并先用
  `gate_reconstruction_max_abs` 证明重算与该模块输出一致，之后才采信任何派生数字。已发布权重的测量件为
  `docs/measurements/route-rewrite-released-20261213.json`（报告 §7.8）。
  **`tools/probe_route_rewrite.py`**: per-round gate saturation, transmission (RMS of the traffic-dependent part of the
  signal the write actually reads) and delivery (the same difference measured after the write, divided by transmission),
  against a pass with every edge deleted. The GRU's gate fields are recomputed from the module's own weights and only
  trusted after `gate_reconstruction_max_abs` shows the reconstruction matches that module. Released numbers live in
  `docs/measurements/route-rewrite-released-20261213.json` (§7.8 of the routing report).
- **`compare_algebra_routing` 新增 `--incoming-norms` / `--rewrites` / `--save-arms`**：臂名只追加非默认的片段，
  `--save-arms` 把每个单元格按臂名存成检查点，让对照臂在跑完之后仍可被探针和消融复检，而不是只在自己的运行结束
  时读一次数。
  **`compare_algebra_routing` gains `--incoming-norms` / `--rewrites` / `--save-arms`**: arm labels carry only the
  non-default segment, and `--save-arms` keeps every cell's checkpoint so a control arm can be probed and ablated after
  the fact instead of only being read out at the end of its own run.
- **`tests/test_neuron_routing.py` 扩到 36 项**：新增 `RouteWriteRuleTests`（默认值同时关掉两条规则、非法开关组合
  被拒、归一化只压上下文不动边集、`bounded` 写回限幅且无流量时恒等、`bounded` 检查点往返），以及
  `SelectionAblationArmTests`（`shuffle` 臂整批调用不得返回恒等分配、逐行打分必须持续换集合、`reset` 后游走可复现、
  参照只有一行时报错）。这里**没有**灵敏度阈值断言：随机初始化下把上下文放大 100 倍后 `gru/none` 的对数仍移动 0.61
  （`outputs/scan-write-transmission-20261213.py`），说明塌缩是训练造成的而非幅值强加的，因此任何取自过载扫描的阈值
  都不成立。全套因此为 **429 项、0 failure、0 error（1 跳过）**，README 徽标、`CONTRIBUTING.md` 与两份报告的计数已按
  实跑数字同步。
  **`tests/test_neuron_routing.py` grows to 36 tests**: `RouteWriteRuleTests` covers the defaults keeping both rules off,
  invalid switch combinations rejected, a norm bounding the overloaded context without touching the graph, the bounded
  write capping the move and acting as the identity without traffic, and a bounded checkpoint round-tripping;
  `SelectionAblationArmTests` covers the inference-time ablation arm returning genuine mispairings (never identity on a
  full-batch call, still moving under per-row scoring, reproducible after `reset`, raising on a one-row reference). There is
  deliberately **no** sensitivity-threshold assertion: at random init a 100x overloaded context still moves the `gru/none`
  logits by 0.61, so the collapse is something training does rather than something magnitude forces, and no threshold
  derived from that overload would hold. The suite is now **429 tests, 0 failures, 0 errors (1 skip)**, and the README badge,
  `CONTRIBUTING.md` and both reports' counts carry that measured figure.

### Fixed / 修复

- **版本声明互相矛盾**：`geolognet.__version__` 一直停在 `0.1.0`，而 `pyproject.toml` 已是 `0.2.0`，
  `CITATION.cff` 也是 `0.2.0`——装上 0.2.0 的 wheel 会自报一个既不对应任何变更日志小节、也不对应任何标签的版本号。
  三处现在统一为 `0.3.0`，并由 `tests/test_library_regressions.py::ReleaseMetadataTest` 钉住（包版本 == pyproject ==
  CITATION，且变更日志里必须有对应该版本的带日期小节）。
  **The version declarations contradicted each other**: `geolognet.__version__` was still `0.1.0` while
  `pyproject.toml` and `CITATION.cff` said `0.2.0`, so an installed 0.2.0 wheel reported a version that matched no
  changelog section and no tag. All three now read `0.3.0`, pinned by `ReleaseMetadataTest` (package version ==
  pyproject == CITATION, and CHANGELOG must carry a dated section for it).
- **源码包缺少复现所需的全部文件**：此前没有 `MANIFEST.in`，`sdist` 只装走 `geolognet/`、`tests/` 与 README/LICENSE，
  也就是说从源码包安装的人拿不到 README 里那些命令所依赖的 `tools/`，也拿不到任何一份报告。补上后源码包 907 KB，含
  `docs/`(99)、`tools/`(63)、`tests/`(21)、`geolognet/`(17) 与 `checkpoints/README.md`。wheel 在本机构建时连续撞上
  「目录删除之后仍在」的文件系统缺陷（`WinError 145`），因此 wheel 侧改到发布标签的干净克隆上验证。
  **The sdist was missing everything needed to reproduce the published figures**: without a `MANIFEST.in` it carried only
  the package, the tests and README/LICENSE, so installing from source left a reader without the `tools/` modules the
  README runs and without any report. It now ships 907 KB including `docs/` (99 files), `tools/` (63), `tests/` (21),
  `geolognet/` (17) and the checkpoint card. Building the wheel here kept hitting the local filesystem's "directory is
  not empty after deletion" defect (`WinError 145`), so the wheel is verified from a clean checkout of the tag instead.
- 发布收尾新增 `ReleaseMetadataTest` 3 项，全套为 **432 项、0 failure、0 error（1 跳过）**；徽标与各处计数已按 432 同步。
  The release closes with three added `ReleaseMetadataTest` cases; the suite measured **432 tests, 0 failures, 0 errors
  (1 skip)**, and the badge and every count in the docs carry that figure.
- **仓库里写死了作者机器的绝对路径**：`tools/corpus_stats.py`、`tools/profile_corpus_quality.py`、
  `tools/probe_router_specialisation.py` 把「桌面下 GeoLogNet 仓库旁边的 `outputs\...`」这一台机器的绝对路径当作语料
  默认位置，两份报告的复现命令里也带着同一个路径。现在改为「仓库旁边的 `outputs/`」作为默认值、可用 `GEOLOGNET_DATA`
  覆盖，文档里的命令改用占位。顺带修掉 `probe_router_specialisation.py` 的 `sys.path` 拼接：它多加了一段
  `dist-geolognet`，指向一个不存在的目录，只在「从仓库根运行」时才没暴露出来。
  `ReleaseMetadataTest` 扫描包、工具、测试、工作流与文档，任何再出现的机器本地路径都会让 CI 变红；
  `docs/measurements/` 下的原始记录按「已发表度量不可改写」保留原样（当前只剩
  `expert-update-20261205.json` 的 7 个字段带机器路径，已在测试注释中点名）。
  **The repository shipped the author's absolute paths**: three tools defaulted their corpus location to a
  machine-specific path under the author's Desktop (`...\GeoLogNet\outputs\...`), and two reports repeated it in
  their reproduction blocks.
  Defaults are now the `outputs/` folder beside a checkout, overridable with `GEOLOGNET_DATA`, and the docs use a
  placeholder. This also fixes the `sys.path` splice in `probe_router_specialisation.py`, which appended a second
  `dist-geolognet` segment and resolved to a directory that does not exist — invisible only because the tool is run
  from the repository root. `ReleaseMetadataTest` scans the package, tools, tests, workflows and prose so any
  re-appearance fails CI; raw records under `docs/measurements/` stay byte-for-byte as produced, per the rule that a
  published measurement is not edited (one archived record, `expert-update-20261205.json`, still carries the layout,
  named in the test's comment).
- **推理期消融的 `shuffle` 臂静默退化为恒等（随 §7.7 一起发布过）**：`set_selection` 的行分配把计数器按 `rows` 推进，
  而 `run()` 的探测批恰好是那 70 条合法训练转移——与捕获参照同长，于是 `(index + rows) % 70 == index`，整批调用把
  每行自己的边集还给了它（逐行实测 70/70、三轮全中）。后果是已发布的 `shuffle` 行里 `destination_jaccard /
  effective_receivers / receivers` **字面上就是 `learned` 的数**，准确率列测的也是恒等分配。修正后
  `train_acc 0.986 → 1.000`、`moved 0 → 1`，其余各臂逐位不变；计数器另改为每次测量循环前复位，两次连跑产出字节
  相同的 JSON。**科学结论不变**：那三列是批级置换统计，对整行重排从定义上不可见，因此它们从来不能用作"配对是否
  承重"的证据，能用的只有 `moved` 与准确率列；删光所有边仍然 0 行答案变化，§7.7(i) 成立。
  **The `shuffle` arm of the inference-time ablation silently measured the identity (published in §7.7)**: the row
  assignment advanced a counter by `rows`, and the measured batch was the 70 legal training transitions — the same length
  as the captured reference — so `(index + rows) % 70 == index` and every row got its own set back, verified row by row.
  The published arm's `destination_jaccard / effective_receivers / receivers` were therefore literally the `learned`
  numbers, and its accuracy columns described an identity assignment. Corrected, `train_acc 0.986 → 1.000` and
  `moved 0 → 1`; every other arm is unchanged, and the walk now rewinds before each measurement loop so two consecutive
  runs emit a byte-identical JSON. **The finding stands**: those three columns are batch-level permutation statistics and
  cannot see a re-assignment across rows by construction, so only `moved` and the accuracy columns measure pairing — and
  deleting every edge still moves zero answers, exactly as §7.7(i) states.

- **对比网格在单种子时不再把差值判成"超出噪声"**：每格只有 1 个种子时极差按定义为 0，于是任何差都会被印成
  `above noise`。`summarise` 现在带上 `seeds`，判定行在任一组不足 2 个种子时输出 `not decidable from one seed`。
  **The routing grid no longer calls a gap "above noise" at a single seed**: with one seed the spread is 0 by
  construction, so every difference looked significant. `summarise` now reports `seeds` per arm and the verdict line
  prints `not decidable from one seed` when either side has fewer than two.
- **路由拓扑探针的张量配对错误（随 0.2.0 发布）**：forward hook 按调用顺序触发，`forward` 每轮先 `route_send` 再
  `route_score`，而旧工具把每轮第一个捕获项当作打分场，于是 §7.1 整表描述的是 `[B, S, 8]` 的 send 激活、分母却按
  `symbols=26` 印出。修正后接收者 8→6、top-6 占比 0.927→1.000、每样本目标数 7.28→4.12，且"随机输入同样塌缩"的
  说法被推翻（随机状态臂实际张开到 26 个接收者）。三份测量件已重测，
  `docs/neuron-self-routing-20261213.md` §7.2、`docs/algebra-gln-numeric-20261213.md` §7、两个 README 均已更正。
  **A tensor-pairing bug in the topology probe shipped with 0.2.0**: hooks fire in call order and `forward` calls
  `route_send` before `route_score`, so the tool summarised the `[B, S, 8]` send activations as the score field while
  printing 26 as the denominator. Corrected, round-0 receivers go 8→6, the top-six share 0.927→1.000, destinations per
  sample 7.28→4.12, and the "random inputs collapse too" claim is retracted (that arm disperses to all 26 receivers).
  All three measurement files re-run and every table carrying the old figures corrected.

- **`tools/probe_route_rewrite.py` 的 `incoming_rms` 语义修正**：核的真实顺序是先求和、按 `mean`/`rms` 归一、再送进
  `route_ctx`（`geolognet/mixed_logic.py`），而工具原先上报的是重算的未归一化求和。`norm=none` 下两者相等，所以已发布
  臂的读数不变；归一化臂则会误导。现在 hook 捕获的是 `route_ctx` 的输入，`incoming_rms` 报告该模块实际读到的量（已剥掉
  metadata 列），并新增 `incoming_sum_rms`（原始和）与 `state_carried_forward_max_abs`（校验 `bounded` 重构出的 `new`
  是否等于下一轮的 `hidden`）；docstring 伪码与表头同步。发布权重上的复跑与
  `docs/measurements/route-rewrite-released-20261213.json` 逐位一致。
  **A measurement fix in `tools/probe_route_rewrite.py`**: the kernel sums incoming traffic, normalises it with
  `mean`/`rms` and only then feeds `route_ctx`, but the tool reported a recomputed unnormalised sum. The two coincide at
  `norm=none`, which is why the released arm was unaffected; a normalised arm would have been misreported. The hook now
  captures the actual input of `route_ctx`, `incoming_rms` is what that module reads (metadata columns stripped), and
  `incoming_sum_rms` plus `state_carried_forward_max_abs` were added, with the docstring pseudocode and the table header
  kept in step. Re-running on the released weights reproduces
  `docs/measurements/route-rewrite-released-20261213.json` digit for digit.
- **`v0.2.0` 标签不含拓扑探针的修正（并更正本文件上一条记录）**：本条第一次写下时称"标签提交实跑 409、徽标 406
  偏低"，那是 `12904ca` 的数字；`v0.2.0` 实际剥离到 `e2a379c`，其干净检出实跑 **Ran 406, OK (skipped=1)**，与它自带的
  `unittest-406` 徽标逐位相符，徽标没有错。错的是发布范围：`12904ca` 修掉了拓扑探针的张量配对错误并撤回"学习枢纽"
  读法，而它不在标签之内，所以 **v0.2.0 的标签页展示的仍是那组已撤回的拓扑数字**，只有 `main` 携带更正。是否把标签
  前移或另起一个版本由维护者决定；本次推送不改写已公开的标签。
  **The `v0.2.0` tag does not contain the topology-probe correction, and an earlier note in this file was wrong about the
  counts**: as first written this entry claimed the tagged commit ran 409 against a 406 badge. That measurement belongs to
  `12904ca`; the tag peels to `e2a379c`, whose clean checkout runs **Ran 406, OK (skipped=1)** and matches its own
  `unittest-406` badge digit for digit, so the badge was never wrong. What is wrong is the release scope: `12904ca` fixes the
  tensor-pairing bug in the topology probe and retracts the learned-hub reading, and it is not reachable from the tag, so
  **the v0.2.0 tag page still shows the retracted topology figures** while only `main` carries the correction. Whether to
  advance the tag or cut a new version is the maintainer's call; this push does not rewrite a published tag.
- **权重新鲜度测试不再依赖删除行为**：`test_newer_weights_file_wins_when_both_formats_are_present` 原先假设
  `save_pretrained` 的旧格式文件删除会静默失败，在本机删除成功时直接 `FileNotFoundError`。改为显式复制一份
  safetensors 制造共存，被测对象回到加载规则本身。
  **The weights-freshness test no longer depends on delete behaviour**: it assumed the stale weight file survived
  `save_pretrained`, and errored with `FileNotFoundError` on a filesystem where the unlink succeeds. Coexistence is
  now manufactured with an explicit copy, so the assertion tests the loader rather than the filesystem.
- 该轮收尾时全套为 **418 项、0 failure、0 error（1 跳过）**；README 徽标、`CONTRIBUTING.md` 与两份报告的测试计数随之同步。
  The suite stood at **418 tests, 0 failures, 0 errors (1 skip)** at the close of that round; the README badge, `CONTRIBUTING.md` and both reports'
  counts were updated to match.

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

[Unreleased]: https://github.com/kevion2026/GeoLogNet/compare/v0.3.2...HEAD
[0.3.2]: https://github.com/kevion2026/GeoLogNet/releases/tag/v0.3.2
[0.3.1]: https://github.com/kevion2026/GeoLogNet/releases/tag/v0.3.1
[0.3.0]: https://github.com/kevion2026/GeoLogNet/releases/tag/v0.3.0
[0.2.0]: https://github.com/kevion2026/GeoLogNet/releases/tag/v0.2.0
[0.1.0]: https://github.com/kevion2026/GeoLogNet/commits/main
