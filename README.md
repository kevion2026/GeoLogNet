# GeoLogNet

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

## Layout

```
geolognet/          the library (5 modules, ~1.9k lines)
  configuration_geolognet.py   config, validation, save/load
  modeling_geolognet.py        model, sparse propagation, expert layouts, cache
  generation_geolognet.py      prefill/decode loop, sampling, sessions
  memory.py                    hierarchical memory, two-hop retriever
tests/              library test suite (98 tests, no external data)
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
    propagation_chunk=64,      # bounds the [B,L,P,D] candidate tensor
)
```

Measured on CPU (4 threads); full tables in `docs/architecture-and-cost.md`:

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
python -m unittest tests.test_geolognet_library          # 98 tests
python -m tools.audit_invariants .check/inv.json         # 9 invariant groups, 27 geometries
python -m tools.probe_causality .check/causality.json    # must print "causal", leak 0.0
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
