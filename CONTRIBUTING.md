# 贡献指南 / Contributing to GeoLogNet

感谢你对本项目的兴趣。这份文档说明参与方式，以及本项目对"什么算作证据"的具体要求——后者比普通开源项目更严格，因为仓库的主体是实验结论。

Thanks for your interest. This document covers how to contribute and, more importantly, what this repository counts as evidence — a stricter bar than most projects, because the repository is mostly experimental claims.

## 目录 / Contents

- [行为准则 / Code of conduct](#行为准则--code-of-conduct)
- [参与方式 / Ways to contribute](#参与方式--ways-to-contribute)
- [开发环境 / Development environment](#开发环境--development-environment)
- [提交前必须通过 / Before you open a pull request](#提交前必须通过--before-you-open-a-pull-request)
- [代码风格 / Code style](#代码风格--code-style)
- [实验与结论的标准 / Standards for experiments and claims](#实验与结论的标准--standards-for-experiments-and-claims)
- [检查点与数据 / Checkpoints and data](#检查点与数据--checkpoints-and-data)
- [报告问题 / Reporting a problem](#报告问题--reporting-a-problem)
- [许可 / License](#许可--license)

## 行为准则 / Code of conduct

所有贡献者须遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。争议或不当行为请按其中的方式报告。

All participants are expected to honour [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report unacceptable behaviour as described there.

## 参与方式 / Ways to contribute

**中文**

- **复现并反馈数字。** 仓库里每个数字都标了复现命令。跑不通、或跑出来的数字与文档不符，都是值得记录的 issue——这类反馈比新想法更有价值。
- **补充测试。** 已有 432 个测试；针对边界条件（预算耗尽、空栈、字母表越界、检查点往返）的补充测试直接欢迎。
- **修 bug。** 无需事先商量，直接提 PR，说明现象与最小复现即可。
- **架构改动。** 请先开 issue 讨论，因为这类改动需要配套的多种子对照实验，成本不低。

**English**

- **Reproduce and report numbers.** Every figure in the repository names its reproduction command. "It does not run" or "the number is different" is a valuable issue — often more valuable than a new idea.
- **Add tests.** The suite holds 432 tests; coverage for edge conditions (budget exhaustion, empty stack, alphabet overflow, checkpoint round-trips) is directly welcome.
- **Fix bugs.** No prior discussion needed; open a pull request describing the symptom and a minimal reproduction.
- **Change the architecture.** Open an issue first. Such a change must come with a matched multi-seed comparison, which is a real cost.

## 开发环境 / Development environment

```bash
git clone https://github.com/kevion2026/GeoLogNet.git
cd GeoLogNet
python -m venv .venv
# Windows / Windows
.venv\Scripts\activate
# Linux, macOS / Linux, macOS
source .venv/bin/activate

pip install -e .
python -m unittest discover -s tests -t .
```

唯一必需依赖是 `torch>=2.0`。`safetensors` 可选。测试不需要 pytest。所有实验都能在一台普通 CPU 机器上完成，无需 GPU。

The only required dependency is `torch>=2.0`. `safetensors` is optional. The test suite does not need pytest. Every experiment runs on ordinary CPU hardware; no GPU is required.

## 提交前必须通过 / Before you open a pull request

```bash
python -m unittest discover -s tests -t .
python -m tools.check_static
python -m tools.check_library_contract
```

**中文** 三条都必须干净。`check_static` 扫描仓库内的静态契约（例如导入顺序、未使用符号、文档索引完整性），`check_library_contract` 校验公开接口与检查点兼容性。

**English** All three must be clean. `check_static` enforces repository-wide static contracts (import order, unused symbols, documentation index integrity), and `check_library_contract` validates the public interface and checkpoint compatibility.

如果某条测试在你的平台上因为环境原因失败（例如 Windows 上临时目录删除挂起），请在 PR 里注明失败的具体条目与平台，不要通过删测试或放宽断言来让它变绿。

If a test fails on your machine for environmental reasons (for example a Windows temp-directory delete that never takes effect), note the exact failing test and platform in the pull request. Do not make it green by deleting the test or weakening the assertion.

## 代码风格 / Code style

- 行宽约 100 列，4 空格缩进，与现有文件保持一致。/ About 100 columns, 4-space indent, consistent with existing files.
- 注释与文档字符串用英文；面向读者的文档用中英双语。/ Comments and docstrings in English; user-facing documentation bilingual.
- 不新增运行时依赖。需要工具函数时优先放在 `tools/`，不要塞进 `geolognet/`。/ No new runtime dependencies. Helpers belong in `tools/`, not in the `geolognet/` package.
- 新增一个架构开关时，必须满足两条：**默认值使旧行为逐位不变**；已有检查点缺少该字段时能落到默认值（`from_pretrained` 依赖这一性质保持向后兼容）。/ A new architecture switch must satisfy two rules: the default leaves the old behaviour bit-identical, and an existing checkpoint lacking the field must fall back to the default (`from_pretrained` relies on this for backward compatibility).
- 模型中影响预测的张量必须是 buffer 或 parameter，不能是普通属性——否则会掉出 `state_dict`，保存后静默丢失。/ Any tensor that affects predictions must be a buffer or a parameter, never a plain attribute — otherwise it falls out of `state_dict` and is silently lost on reload.

## 实验与结论的标准 / Standards for experiments and claims

这是本项目最重要的一节。仓库自身的历史教训是：泛化数字对训练步数极端敏感（同一配置 5000 步 0.089、6000 步 0.933），单种子结论曾经给出过完全相反的方向。

This is the most important section. The repository learned the hard way that generalisation numbers depend violently on the step count (0.089 at 5000 steps, 0.933 at 6000 for the same configuration), and that a single-seed conclusion has pointed the wrong way before.

1. **多种子。** 至少 3 个种子，并同时报告均值与极差。/ **Multiple seeds.** At least three, reporting both the mean and the range.
2. **配对比较。** 比较架构改动时，除被考察的开关外所有条件必须相同：同种子、同步数、同字母表、同数据划分、同学习率。/ **Matched pairs.** When comparing an architecture change, everything except the switch under test must be identical: seed, steps, alphabet, data split, learning rate.
3. **收敛后再比。** 两侧 `train_acc` 未同时达到 1.000 之前，留出数字不构成结论。/ **Compare after convergence.** Held-out numbers are not a conclusion until `train_acc` is 1.000 on both arms.
4. **区分噪声与效应。** 若差值小于任一组的种子极差，必须写作"落在噪声内"，不得声称增益。/ **Separate noise from effect.** If the gap is smaller than either arm's seed range, report it as within noise and do not claim a gain.
5. **报告代价。** 参数增量、每步耗时、内存增长都要给出，否则比较不完整。/ **Report the cost.** Parameter delta, milliseconds per step, and memory growth are part of the comparison.
6. **更正而非删除。** 撤回一个结论时，在原报告里加显眼的 ⚠️ 更正块并说明错在哪里、如何发现，保留原始数字。/ **Correct, do not delete.** Withdrawing a claim means adding a visible ⚠️ correction block in the original report explaining the error and how it was found, keeping the original figures.

测量 JSON 提交到 `docs/measurements/`，文件名与报告日期一致，并在 `docs/README.md` 索引中登记。/ Commit measurement JSON to `docs/measurements/`, named consistently with the report date, and register it in the `docs/README.md` index.

## 检查点与数据 / Checkpoints and data

**中文** 除 `checkpoints/` 下明确登记的模型外，训练权重不进仓库；`outputs/` 已在 `.gitignore` 中排除。需要发布新检查点时，必须同时提供生成它的脚本（参考 `tools/train_algebra_release.py`）与其测量件。

**English** Beyond the models explicitly registered under `checkpoints/`, trained weights do not enter the repository; `outputs/` is excluded via `.gitignore`. Publishing a new checkpoint requires the script that produced it (see `tools/train_algebra_release.py`) together with its measurement file.

## 报告问题 / Reporting a problem

请使用 issue 模板，并包含：

Please use an issue template and include:

- 完整命令（含参数与种子）/ The exact command, with arguments and seed
- `python --version`、`torch.__version__`、操作系统 / `python --version`, `torch.__version__`, OS
- 期望与实际输出 / Expected versus actual output
- 若涉及正确率，请附 `train_acc`，否则无法判断是否收敛 / For accuracy problems, include `train_acc`; without it the result cannot be interpreted

## 许可 / License

提交即表示你同意你的贡献以 [MIT](LICENSE) 许可分发，与本项目其余部分一致。

Contributing implies you agree that your contribution is distributed under the [MIT license](LICENSE), the same terms as the rest of the project.
