# GeoLogNet 因果语言模型 API

本文描述兼容的因果语言模型接口。当前循环稀疏推理框架与结构化证明入口见[项目首页](../README.md)和[文档目录](../docs/README.md)。

A sparse graph causal language model with a Transformers-style interface.

GeoLogNet is **not** a Transformer. It keeps the causal-LM contract — `input_ids` in,
logits out — but replaces full self-attention with bounded sparse propagation, runs
prompt reasoning once per request instead of at every token, and holds long context in a
hierarchical memory read by one or two hops of retrieval.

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

## Install

```bash
pip install -e .
```

Only `torch` is required. `safetensors` is optional and used when present.

## What makes it different from a Transformer

| | Transformer | GeoLogNet |
| --- | --- | --- |
| Long range | full self-attention, O(n²) | sparse propagation over a bounded candidate pool, O(n) |
| Prompt handling | re-attended at every token | reasoned once, then a context vector seeds the token loop |
| Long context | the KV cache | recent window + committed leaf blocks + merged parents, read by retrieval |
| Stopping | an entry in the token softmax | its own head, decided before the body distribution is normalised |
| Variety | sampling temperature | plus a discrete idea code drawn once per article from its own random stream |

## Expert layouts

Three interchangeable layouts sit behind one interface. They are chosen by
`SparseGraphConfig(expert_layout=...)` and are the main weight/cost knob.

New configs use `expert_update="gated_rms"`: SiLU inside the expert, fan-in
initialisation, and a learned per-token amplitude on the normalised update direction.
It starts at 25% of that token's residual RMS and can learn down toward zero or up
toward 100%. This is a signal-size control, not a measure of model quality. It adds
only `hidden_size + 1` parameters and keeps the same top-k active-expert budget.
Old checkpoint configs without this field load as `legacy`, preserving their function.
The tables below describe the earlier **legacy** measurements.

```python
config = SparseGraphConfig(expert_update="gated_rms", expert_residual_init=0.25)
# Explicit previous behaviour, including checkpoint-compatible parameter shapes:
legacy = SparseGraphConfig(expert_update="legacy")
```

| layout | structure | params (default geometry) | on-disk FP32 |
| --- | --- | --- | --- |
| `independent` | one up/down pair per expert | 105,074,824 | 400.8 MiB |
| `shared` | one dense shared pair | 14,159,944 | 54.0 MiB |
| `lowrank` | shared pair + per-expert low-rank adapter | 17,387,656 | 66.3 MiB |

Measured on 4 CPU threads at `prompt=1024, decode=32`:

| layout | decode P50 | decode P95 | peak |
| --- | --- | --- | --- |
| `independent` | 3.58 ms | 5.87 ms | 0.721 GiB |
| `lowrank` | 3.41 ms | 5.14 ms | 0.736 GiB |
| `shared` | 2.76 ms | 4.73 ms | 0.737 GiB |

**Quality caveat, measured not assumed.** Across 3 seeds and two training lengths, the
difference between `lowrank` and `independent` was not statistically significant
(600 steps: −0.0285 bpb, 95% CI [−0.0748, +0.0179]; 1500 steps reversed the sign at
+0.0223, CI [−0.0633, +0.1079]). Choose `lowrank` for the 83% parameter saving, not for
better language modelling. The measurements support this resource trade-off.

## Sparse propagation chunking

`propagation_chunk` bounds the `[B, L, P, D]` candidate tensor. At the default geometry
that tensor is 3.00 GiB in FP32 and grows linearly with input length, so it dominates
prefilling memory.

| input length | chunk=0 | chunk=64 | reduction |
| --- | --- | --- | --- |
| 512 | 1.597 GiB | 0.722 GiB | 54.8% |
| 1024 | 2.718 GiB | 0.768 GiB | 71.7% |
| 2048 | 4.878 GiB | 0.901 GiB | 81.5% |

Chunking is bit-identical to the unchunked path: the maximum logit difference is
**0.000e+00**, far inside the `atol=1e-5, rtol=1e-4` tolerance.

```python
# low-resource deployment
config = SparseGraphConfig(expert_layout="lowrank", expert_rank=16, propagation_chunk=64)

# lowest latency
config = SparseGraphConfig(expert_layout="shared", propagation_chunk=64)

# previous behaviour (the default, so old checkpoints load unchanged)
config = SparseGraphConfig()
```

## API

The surface deliberately mirrors `transformers`:

```python
from geolognet import SparseGraphConfig, GeoLogNetForCausalLM

config = SparseGraphConfig(hidden_size=128, cluster_count=16)
config.save_pretrained("run/")
model = GeoLogNetForCausalLM(config)
model.save_pretrained("run/")

loaded = GeoLogNetForCausalLM.from_pretrained("run/")   # config + weights
```

### Forward

```python
output = model(input_ids, labels=labels, attention_mask=mask)
output.logits              # [B, L, vocab]
output.stop_probability    # [B, L], a Bernoulli probability, not a softmax entry
output.loss                # body cross-entropy plus the stop loss
output.hidden_states, output.plan
```

### Generation

```python
from geolognet import GenerationConfig, generate

config = GenerationConfig(
    max_new_tokens=512,
    temperature=0.0,          # 0 means greedy
    top_k=16, top_p=0.95, repetition_penalty=1.1,
    stop_threshold=0.5,       # stop when p_stop reaches this
    plan_id=None,             # force one idea code
    banned_ideas=(),          # codes already shown, so regenerate differs
    seed=1234,                # body stream
    idea_seed=99,             # idea stream, independent of the body
)

out = generate(model, ids, config, on_text=print)
out.sequences       # ids
out.finished        # "eos" or "budget"
out.idea_index      # which branch this article was written from
```

`seed` and `idea_seed` are separate streams on purpose: pinning one reproduces that part
alone, so an experiment can vary the idea while holding the wording fixed.

**Cost.** Generation prefills once and then feeds one token per step through
`decode_step()`. Measured on 4 CPU threads at `hidden_size=128, pool_size=128`:

| budget | incremental ms/token | re-encode ms/token | speedup |
| --- | --- | --- | --- |
| 16 | 4.47 | 10.66 | 2.39× |
| 32 | 4.17 | 15.02 | 3.60× |
| 64 | 3.85 | 20.76 | 5.39× |
| 128 | 4.04 | 33.07 | 8.18× |

The incremental cost is flat in sequence length; the re-encode path grows with it. The
benchmark is `tools/bench_incremental.py`, and it reports the streaming text decode cost
separately because that work belongs to the tokenizer, not the model.

### Sessions

```python
from geolognet import HierarchicalMemory, GenerationConfig, generate

memory = HierarchicalMemory(model.config)
first = generate(model, prompt_a, GenerationConfig(max_new_tokens=64), session=memory)
second = generate(model, prompt_b, GenerationConfig(max_new_tokens=64), session=memory)
memory.stats()   # tokens accumulate in order across turns
```

The session is read as a bounded snapshot at the start of a request and appended **only
after** the request completes, so a failed run cannot corrupt the conversation. Its
positions are monotonic and separate from the per-request cache positions, which continue
to index the finite position-embedding table. Two calls without a session are isolated.

### Idea codes

`plan_id` forces a branch. `banned_ideas` excludes branches already shown, which is what
makes a "regenerate" request produce a *different* article instead of the most probable
one again:

```python
seen = []
for _ in range(6):
    out = generate(model, ids, GenerationConfig(max_new_tokens=200, banned_ideas=seen))
    seen.append(out.idea_index)          # six different codes, six different articles
```

### Memory and retrieval

```python
from geolognet import HierarchicalMemory

memory = HierarchicalMemory(model.config)
memory.set_decoder(tokenizer.decode)
for position, token in enumerate(encoded):
    memory.add(token, position)
memory.stats()          # committed leaves, parents, relations
memory.find("灰雀")     # token positions of a phrase
```

Retrieval scores committed nodes, follows entity edges on a second hop when a learned
gate says it is worth it, and keeps both the old and the new version of an updated
relation with its validity range.

## Architecture notes

**Sparse propagation.** Each position reads a bounded pool of earlier positions: the
immediately preceding tokens, fixed strides, the start of the text, and repeats of its own
token. Cost per token therefore does not grow with sequence length.

**Two stages.** Stage one encodes the prompt once. Stage two is per token: a GRU carries
local order, neuron clusters add sparse capacity, and retrieval supplies the long range.
The paragraph vector and the idea code enter the next-token signal directly — routing them
only into the stop head is the failure mode where a plan looks implemented but cannot
change a single word.

**Two residual layers.** Local order first (causal convolution), then sparse capacity plus
the memory readout, each with its own residual so either can be ablated alone.

**Stopping.** A separate head sees the plan, the paragraph state and how much of the
article remains. Because it is not an entry in the body softmax, a correct continuation is
never penalised for the article being close to its end.

**Causality.** Every mechanism satisfies the causal-LM invariant: the logits at position
`i` cannot depend on any token after `i`. This is not free — an earlier version pooled the
whole sequence into one summary and broadcast it to every position, which leaked the future
into the past. Training still converged on the leaked signal, so the defect was invisible
without an explicit probe. `tools/probe_causality.py` measures it, and the test suite
asserts a zero leak.

## Recurrent workspace for code, reasoning and writing

New configs enable `capability_core=True`. A bounded token trace keeps original ids
and contextual vectors, selecting addresses by token identity, token pairs and a
fixed semantic hash before scoring at most `exact_read_tokens` candidates. A learned
copy mixture can preserve names and numbers from the selected evidence. It is not
an exhaustive search or a guarantee of correct copying.

An evolving key/value workspace and a bounded soft stack carry bindings and nesting.
A tied recurrent cell performs `deliberation_steps` internal updates before the
vocabulary head. A segment state and coverage-aware selection over all plan slots
replace the single averaged-plan bottleneck on this path. Expert routing also sees
the prompt plan. No external model, parser, calculator or execution service is used.

```python
config = SparseGraphConfig(
    capability_core=True,
    workspace_slots=8, scope_depth=8,
    deliberation_steps=2, deliberation_rank=32,
    trace_buckets=64, trace_bucket_slots=4, exact_read_tokens=16,
    slow_state_stride=32,
    propagation_chunk=64,
)
```

These are architectural affordances, not measured code/math/writing skills. No
training was run for this change. The default geometry adds 1,282,441 parameters
(1.22%) and carries an additional token-level cache; recurrent prefill and decoding
cost more. Old saved configs without the new field load with `capability_core=False`.
The maximum context remains `max_position_embeddings`; this change does not assert
length generalisation beyond trained positions. When enabled, output logits are
normalised log probabilities of the learned vocabulary/copy mixture.

## Tests

```bash
python -m tools.check_architecture               # no optimizer updates; skips fitting test
python -m unittest tests.test_capability_core     # 20 workspace architecture tests
python -m tools.probe_causality out.json          # sampled causality check; exit 1 on failure
python -m tools.check_library_contract            # docs match the code
python -m tools.bench_incremental bench.json      # incremental vs re-encode cost
python -m tools.bench_architectures latency.json  # per-layout latency and memory
python -m tools.compare_experts experts.json --corpus corpus.json  # bpb per layout
python -m tools.analyse_comparison experts.json analysis.json      # paired CI, Pareto
```

The suite covers the config contract, the forward shape and finiteness, **causality**,
that **every parameter receives gradient** (an unused mechanism is a bug, not a detail),
that **the idea code measurably moves the logits**, idea selection and exclusion,
**incremental decoding matching the full forward**, session isolation and cross-turn
appending, bounded candidate selection, generation reproducibility and cutoff reporting,
save/load equality, and memory eviction keeping every reported position addressable.

## Evaluation scope and limitations

* This is the architecture, not a trained model. It produces coherent Chinese only after
  training on a text corpus; an untrained instance emits noise.
* The two-hop path is implemented, bounded, and wired into the loss, but whether it beats a
  single hop on a real corpus is an empirical question this library does not answer. The
  retrieval prototype in the research tree measured no gain on synthetic tasks.
* Parameter count is set by `hidden_size` and `cluster_count`. The research checkpoints
  reach ~5×10⁸ parameters through wider cluster banks; scale `cluster_count` and
  `cluster_width` for comparable capacity.
* **Session evidence influences predictions but does not dominate them.** A session span is
  an embedding mean lifted into the hidden scale (~0.1 of a hidden state), so on an
  untrained model it shifts the logits by order 1e-3 — enough to be measurable, not enough
  to flip a greedy argmax. Training is what turns that channel into usable recall.
* **The low-rank expert layout is a resource win, not a quality win.** At the tested scale
  its language-modelling difference from independent experts was not significant, and the
  sign reversed between 600 and 1500 training steps. Treat it as an 83% parameter saving.
* **Against a parameter-matched small Transformer there is no significant quality
  advantage once compute is equalised.** At the same parameters and the same step count
  GeoLogNet looks better by 0.30 bpb, but it also costs 3.6× more per training step
  (158 ms vs 44 ms), so that comparison hands it 3.6× the compute. At equal wall clock the
  difference is not significant at either scale tested (0.3M and 1.4–5M parameters), and the
  Transformer sits on the quality-versus-cost Pareto front. The supported conclusion is "no
  measured difference at this scale", not "better architecture".
* **Quality evidence is narrow.** The comparison covers one Chinese corpus, 22K training
  tokens, two parameter scales, three seeds and byte-level modelling. There is no evidence
  in this repository for multilingual, code, reasoning, tool-use or safety behaviour.
* **Retrieval ceilings are per query.** At most `retrieval_max_spans` candidates are
  selected before any vector is read, and at most `retrieval_read_spans` are read. The
  standalone `retrieve()` follows valid relations only among nodes that are already in that
  bounded pool; the generation path's block readout does not consult the relation graph at
  all. Those are two different behaviours and the docs state them separately rather than
  implying the generator follows edges.
