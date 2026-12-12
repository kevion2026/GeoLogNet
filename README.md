# GeoLogNet

GeoLogNet 的强逻辑路径以 **共享参数的多轮稀疏传播** 为基础：GLN 产生中间状态并决定继续、回退或完成；Transformer 只提供整数地址。轮次随问题变化，计算预算耗尽时返回未完成。

[基础框架与接口](docs/propagation-framework.md) · [多轮传播实验](docs/iterative-propagation-20261212.md) · [GLN/Transformer 职责边界](docs/proof-cooperation-20261212.md)

`RecurrentPropagationFramework` 是与具体任务无关的执行底座；`IterativeProofReasoner` 是当前的形式化事实适配器。完整运行、单轮运行、暂停续跑和快照分支都经过同一个执行器。扩展事实表示或增加逻辑规则时，不需要重写预算、工作区、回退和去重流程。

```python
from geolognet import IterativeProofConfig, IterativeProofReasoner, ProofFact

# 随机初始化仅演示接口；推理能力需要训练权重。
model = IterativeProofReasoner(IterativeProofConfig()).eval()
session = model.start_reasoning(
    [ProofFact(0, 1, 1), ProofFact(1, 2, 1)],
    ProofFact(0, 2, 1),
)
model.advance_reasoning(session, rounds=1)
result = model.run_reasoning(session)  # 从当前轮继续，预算不会重置
print(result.status, result.trace.rounds)
```

当前适配器支持结构化等式和有向关系；固定字母 ID、重命名等变特征和显式控制监督都是输入先验。三个训练种子通过了 1,280 道固定形式化题，包含二十跳与分叉死路；这不代表 AND/OR、量词或一般强逻辑已经解决。权重和完整训练输出保存在本地 `outputs/`，源码中提供复现工具。

| 实验记录 | 范围与结果 |
|---|---|
| [自适应多轮执行](docs/iterative-propagation-20261212.md) | GLN 学习继续/回退/完成，Transformer 仍只选址 |
| [结构化神经证明](docs/proof-cooperation-20261212.md) | 单步计算、完整事实节点、证明来源及职责消融 |
| [四类逻辑压力测试](docs/strong-logic-transformer-20261209.md) | 原 token 模式约 50.46%，保留失败分析 |
| [旧协作控制器](docs/transformer-cooperation-20261209.md) | token 模型的全动作控制器，保留检查点兼容 |
| [离散传播方案](docs/sparse-neural-propagation-plan.md) | 初始设计、硬预算与旧路径记录 |

## Compatible causal language model

A sparse graph causal language model in PyTorch. It keeps the usual causal-LM contract —
`input_ids` in, logits out — but replaces full self-attention with bounded sparse
propagation, runs prompt reasoning once per request instead of at every token, and holds
long context in a hierarchical memory read by one or two hops of retrieval.

The package is used the way a Transformers model is:

```python
import torch
from geolognet import SparseGraphConfig, GeoLogNetForCausalLM, GenerationConfig, generate

config = SparseGraphConfig(hidden_size=256, cluster_count=64, idea_codes=8)
model = GeoLogNetForCausalLM(config)

ids = torch.tensor([[5, 9, 13, 21]])
out = model(ids, labels=ids)
out.loss.backward()

article = generate(model, ids, GenerationConfig(max_new_tokens=200, temperature=0.0))
print(article.finished, article.new_tokens)
```

This is an **architecture, not a trained model**. An untrained instance emits noise; the
reports under `docs/` state exactly what was measured and what was not.

## Install

```bash
pip install -e .          # from a checkout
pip install .             # or install the package
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0. `safetensors` is optional and used when present.

## Neural propagation update (2026-12-09)

New configs enable `structured_memory=True`: ordered recurrent leaf encoding,
multiple learned key/summary slots, actual parent-to-child second-hop reads, and
original-token copy evidence. Both hops share `retrieval_max_spans`; selected
summary nodes share `retrieval_read_spans`. Token scoring is bounded separately
by `retrieval_read_spans * leaf_tokens`, and active token edges by `exact_read_tokens`.
Unchanged session leaves reuse encodings until model weights, device, dtype or
the leaf changes. Configs missing this field retain the old mean-memory path.

Generation fixes the initial prompt plan while the workspace and reply state keep
updating. Train prompt/answer examples with the same explicit boundary:

```python
out = model(ids, labels=labels, prompt_length=prompt_tokens, idea_index=chosen_code)
# For matching cached inference:
model.eval()
cached = model.prefill(prompt_ids, prompt_length=prompt_tokens, idea_index=chosen_code)
```

Without `prompt_length` or `reasoned_prefix`, `forward` and `prefill` continue a
plain causal LM stream. If training uses a discrete idea, use the same per-example
code throughout the article; the default expected embedding is not identical to
sampling a code. Variable prompt boundaries currently require bucketing batches.

Local reads now exclude invalid neighbors, expand using original position
addresses and learn soft weights within the selected set. Hard top-k membership
remains discrete. New configs use `propagation_chunk=64` for bounded query-side
intermediates. `output_recurrence=False` enables an output-GRU ablation; it is not
the default and no quality improvement is claimed.

See [implementation and verification](docs/neural-propagation-20261209.md) for
scope, remaining limitations and reproducible checks. No trained-quality claim
is made for the new modules.

## Layout

```
geolognet/          the library
  configuration_geolognet.py   config, validation, save/load
  modeling_geolognet.py        model, sparse propagation, expert layouts, cache
  generation_geolognet.py      prefill/decode loop, sampling, sessions
  memory.py                    hierarchical memory, two-hop retriever
  capability.py                token evidence, bindings, scope stack, deliberation, plan coverage
tests/              library test suite (168 tests, no external data)
tools/              experiment and verification scripts (see docs/)
docs/              measured reports: cost, ablations, baselines, code review
```

## What differs from a Transformer

| | Transformer | GeoLogNet |
|---|---|---|
| Long range | full self-attention, O(n²) | sparse propagation over a bounded candidate pool, O(n) |
| Prompt | re-attended at every token | reasoned once, then a context vector seeds the token loop |
| Long context | the KV cache | recent window + committed leaf blocks + merged parents, read by retrieval |
| Stopping | an entry in the token softmax | its own head, decided before the body is normalised |
| Variety | sampling temperature | plus a discrete idea code drawn once per article from its own random stream |

Key configuration knobs:

```python
SparseGraphConfig(
    expert_layout="lowrank",   # "independent" (default) | "shared" | "lowrank"
    expert_rank=16,            # per-expert adapter rank for the lowrank layout
    expert_update="gated_rms", # nonlinear, normalised expert update (new config default)
    expert_residual_init=0.25, # initial update RMS / residual RMS; learned per token
    propagation_chunk=64,      # bounds the [B,L,P,D] candidate tensor
)
```

The expert update adds a SiLU and a learned token gate, with only `hidden_size + 1`
extra parameters and no additional active experts. Old configs without the new field
retain the `legacy` update, so loading a checkpoint does not silently change its function.
The initial 25% ratio controls signal scale; it does not assert a 25% quality contribution.

Earlier legacy measurements on CPU (4 threads); full tables in `docs/architecture-and-cost.md`:

| lever | effect |
|---|---|
| `propagation_chunk=64` | prefill peak **4.878 → 0.901 GiB** (−81.5%, bit-identical output) |
| `expert_layout="lowrank"` | parameters **105M → 17.4M** (−83%), 367.9 → 66.3 MiB on disk |
| `expert_layout="shared"` | decode P95 **5.87 → 4.73 ms** (−19.4%) |

## Honest scope

These are measurements, not claims:

* **Against a parameter-matched small Transformer there is no significant quality
  advantage once compute is equalised.** At equal parameters and equal steps GeoLogNet
  looks better by ~0.30 bits-per-byte, but it costs 3.6× more per training step
  (158 ms vs 44 ms), so that comparison hands it 3.6× the compute. At equal wall clock the
  difference is not significant at either scale tested, and the Transformer sits on the
  quality-versus-cost Pareto front. See `docs/transformer-baseline.md`.
* The low-rank expert layout is a **resource** win (83% fewer parameters), not a measured
  quality win; across two scales and six seed-paired comparisons the difference was not
  significant.
* Evidence covers one Chinese corpus, 22K training tokens, 0.3–5M parameters, three seeds
  and byte-level modelling. There is no evidence here for multilingual, code, reasoning,
  tool-use or safety behaviour.

## Verify it yourself

Every command writes its output under `.check/`, which is git-ignored, so running them
leaves the working tree clean.

```bash
python -m tools.check_architecture                      # 168 checks, no optimizer updates
python -m tools.audit_invariants .check/inv.json         # 9 invariant groups, 27 geometries
python -m tools.probe_causality .check/causality.json    # every target checked; exit 1 on failure
python -m tools.check_library_contract                   # docs match the code
python tools/check_static.py geolognet/*.py              # undefined names, dead params, dead code
```

Experiment harnesses (all CPU-runnable):

```bash
python -m tools.bench_incremental .check/bench.json       # incremental vs re-encode cost
python -m tools.bench_architectures .check/latency.json   # per-layout latency and memory
python -m tools.measure_peak .check/peak.json --lengths 512,1024,2048
python -m tools.compare_experts .check/experts.json --corpus <corpus.json> \
    --layouts independent,shared,lowrank,transformer --scales 1.0,2.0 --equal-time
python -m tools.analyse_comparison .check/experts.json .check/analysis.json  # paired CI, Pareto
```

`compare_experts` needs a text corpus: a JSON file with `train`/`validation` splits whose
rows carry a `text` field, or a plain `.txt` file. The library does not ship one.

## Licence

MIT. See `LICENSE`.

The 2026-12-05 library bug fixes and reproducible checks are documented in
[the audit report](docs/library-audit-2026-12-05.md).

The nonlinear expert update, the 0.74% signal probe, three-seed training controls,
costs and compatibility are documented in [the expert update report](docs/expert-update.md).

The architecture-only code/math/writing extension adds token-level evidence,
recurrent bindings, a soft scope stack, tied deliberation and coverage-aware planning.
It is enabled for new configs; earlier checkpoints retain their previous computation.
No training or task-quality claim accompanies this change. See the
[architecture design and structural validation](docs/capability-architecture.md).
