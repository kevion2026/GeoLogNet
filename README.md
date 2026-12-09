# GeoLogNet

> **当前协作模式：** 新建离散模型默认由[Transformer 全权控制路由](docs/transformer-cooperation-20261209.md)，GLN 执行稀疏神经消息与状态更新。使用 `propagation_architecture="discrete", discrete_router="transformer"`；旧检查点保留原策略。正式通用控制器已接入训练和缓存生成，尚无训练后的能力结论。

> **离散方案已有可运行参考实现：** 设置 `propagation_architecture="discrete"`。包含硬地址路由、离散控制、多轮神经传播及训练入口；新路径不使用历史 Q/K/V 或注意力加权读出。见[使用与实现报告](docs/discrete-propagation-implementation.md)、[架构方案](docs/sparse-neural-propagation-plan.md)及[训练方案](docs/discrete-routing-training.md)。默认 `legacy` 保留现有模型；固定主干备选已撤回。新架构尚无训练后的能力结论。

> **形式化小模型实验：** [等式传递训练与泛化测试](docs/equality-experiment-20261209.md)。已完成两种任务、各 3 个种子的训练；自主判断约 50%，端点补全在未训练变量上约 16.7%。教师路径下的补全高分只作读取/复制诊断，当前未证明自主推理成功。

> **辅助路由实验：** [2,403 参数 Transformer 路由器](docs/equality-route-helper-20261209.md)已训练并接入旧 GLN。在带精确符号描述的形式化两跳测试中，未训练变量的端点补全提高到 100%；有明确的输入先验、额外训练/索引成本与深度限制，尚非自然语言能力结论。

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
