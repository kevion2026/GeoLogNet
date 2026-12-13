# 安全策略 / Security Policy

## 受支持版本 / Supported versions

| 版本 / Version | 是否受支持 / Supported |
|---|---|
| 0.2.x | ✅ |
| < 0.2.0 | ❌ 不再修补 / not patched |

安全修复只针对最新发布版本。由于本仓库以研究代码为主，历史实验结果不会为了对齐新版本而重跑；引用数字时请注明版本。

Security fixes target the latest release only. Because this repository is primarily research code, historical
experiment numbers are not re-run to match a new release; cite the version alongside any figure you quote.

## 如何报告漏洞 / Reporting a vulnerability

**请勿公开提 issue。** 请通过 GitHub 的私密漏洞报告通道提交：
[Security → Report a vulnerability](https://github.com/kevion2026/GeoLogNet/security/advisories/new)。

**Please do not open a public issue.** Use GitHub's private vulnerability reporting:
[Security → Report a vulnerability](https://github.com/kevion2026/GeoLogNet/security/advisories/new).

欢迎包含最小复现脚本；由于所有实验均可在 CPU 上复现，无需特殊硬件。

A minimal reproduction script is welcome; every experiment runs on CPU, so no special hardware is needed.

## 本项目的威胁模型 / Threat model for this project

### 1. 加载不受信任的检查点 / Loading untrusted checkpoints

`torch.save` 的产物是 pickle 数据，默认情况下 `torch.load` 会在反序列化时执行任意代码。因此本库内所有
`from_pretrained` 都以 `weights_only=True` 加载权重文件，只接受张量与有限的基础类型。

A `torch.save` payload is pickled data, and `torch.load` executes arbitrary code while unpickling it by default.
Every `from_pretrained` in this package therefore loads with `weights_only=True`, accepting tensors and a small set
of primitive types only.

即便如此，**请勿加载来源不明的检查点**。`weights_only` 限制的是反序列化能力，不是文件的完整性；本仓库不对
第三方权重作任何背书。

That is not a licence to load arbitrary files. `weights_only` bounds what deserialisation can do; it says nothing
about integrity, and this repository endorses no third-party weights. The only checkpoints distributed here are the
two listed in [checkpoints/README.md](checkpoints/README.md).

### 2. 资源耗尽 / Resource exhaustion

执行器带有 `max_reads`、`max_route_actions`、`max_rounds`、`max_stack` 预算，目的是**正确性**——让"没算完"成为可区分
的状态——而不是拒绝服务防护。这些上限不会限制单次调用的墙上时间或内存：

The executor carries `max_reads`, `max_route_actions`, `max_rounds`, and `max_stack` budgets. Their purpose is
**correctness** — making "did not finish" a distinguishable outcome — not denial-of-service defence. They do not bound
wall-clock time or memory for a single call:

- 问题规模（符号数、节点数）由调用方给出，超大输入会线性放大状态与候选池。
  Problem size (symbols, nodes) comes from the caller, and oversized inputs scale the state and candidate pool with it.
- 开启 `route_rounds` 后，核的单步成本随 `batch × symbols² × route_rounds` 增长。
  With `route_rounds` enabled, the kernel's per-step cost grows with `batch × symbols² × route_rounds`.

若在面向用户的进程中调用本库，请在外部对输入规模与执行时间设硬限制。

If you call this library from a user-facing process, impose your own limits on input size and execution time.

### 3. 结论误用 / Misuse of conclusions

这是本项目最需要防范的风险：**库返回的状态字段不是逻辑判定**。

This is the risk the project itself creates, and it is about interpretation rather than code: **the status field is
not a logical verdict**.

- `proved` 是模型的自报状态，**不能**当作证明成立的依据。需要证书时使用 `verify_certificate` 独立复算，本仓库所有
  对外报告的结论都取自复算结果。
  `proved` is the model's self-report and must not be treated as a proof. Where a certificate is needed, recompute it
  with `verify_certificate`; every figure this repository publishes comes from that recomputation.
- `not_proved` 表示本次搜索没有成功，**不是**否定证书；把问题交给更长的预算或另一种搜索可能就会成功。
  `not_proved` means this search did not succeed. It is **not** a certificate of negation.
- `budget_exhausted` 表示执行未完成，与命题真假无关。
  `budget_exhausted` means the run stopped early and says nothing about truth.

本库的能力范围限于仓库文档所测试过的受限形式化任务，不适用于法律、医疗、安全决策等场景下的自动推理。

The demonstrated capability is confined to the restricted formal tasks the documentation tests. Do not use this for
automated reasoning in legal, medical, safety, or similar decisions.

### 4. 依赖与数据 / Dependencies and data

- 运行时依赖只有 `torch`；`safetensors` 可选。库本身不联网、不遥测、不写用户目录之外的文件。
  The only runtime dependency is `torch`, with `safetensors` optional. The library makes no network calls, collects no
  telemetry, and writes outside the working directory only where the caller asks it to.
- 仓库不含个人数据。实验数据是合成题目的准确率与轨迹统计。
  The repository holds no personal data; the experiment files are accuracy figures and trace statistics over synthetic
  problems.

## 已知的安全相关变更 / Security-relevant changes

- 0.2.0：`GeoLogNetForCausalLM.from_pretrained` 改用 `weights_only=True`，与包内其它加载路径一致；同时修正"旧格式
  检查点覆盖新权重"的加载优先级问题（详见 [CHANGELOG.md](CHANGELOG.md)）。
  In 0.2.0, `GeoLogNetForCausalLM.from_pretrained` loads with `weights_only=True` like the rest of the package, and the
  loader no longer lets a stale-format checkpoint override freshly written weights (see [CHANGELOG.md](CHANGELOG.md)).
