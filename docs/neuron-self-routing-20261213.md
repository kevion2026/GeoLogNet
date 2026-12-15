# Attention-free neuron-level self-routing in a recurrent symbolic propagation core

**Architecture, matched-budget measurements, and the hub-collapse caveat**

Technical report. GeoLogNet v0.3.1 (tag `v0.3.1`), 2026-12-13.
Artifacts: code `geolognet/mixed_logic.py`, released weights `checkpoints/`, raw measurements `docs/measurements/algebra-routing-compare6k-20261213.json` and `docs/measurements/algebra-release-checkpoints-20261213.json`.
Every number in this report was produced by the commands in §11 on a single CPU machine and is reproducible bit-for-bit with the released checkpoints.

---

## Abstract

Transformer-style attention computes a dense, normalised mixture over all positions; Mixture-of-Experts routes whole tokens to whole experts. Both choose *what to look at* at a granularity coarser than the computation that actually carries the result. This report describes **neuron-level self-routing**, a communication mechanism added to the recurrent core of GeoLogNet in which each symbol slot — a single recurrent unit holding one item of knowledge — decides for itself which few other slots to hand its processed state to, once per routing round, with no attention block anywhere in the path.

The mechanism has three properties that are jointly unusual. Edge scores come from a multilayer perceptron applied to the *concatenation* of the two endpoints' own projected states, so the score is neither a query–key product nor symmetric in its arguments. Selection is a hard per-source top-\(k\), and the surviving gates are **not renormalised**, so a source may broadcast to several targets and a target may sum an unbounded number of incoming states instead of forming a convex blend. Communication depth is an explicit, tunable hyperparameter (`route_rounds`) independent of the number of recurrent update rounds.

We evaluate the mechanism under a deliberately hostile protocol: an algebraic transition task in a minimal formal language, where the answer symbol is absent from the network's input and the network's own prediction is what the executor commits, so an echoed label scores zero. Matched-budget, paired across three seeds and fixed at a converged step count, neuron-level routing changes single-step held-out accuracy from 0.883 to 0.892 and end-to-end 8-hop self-composed chains from 0.617 to 0.633, both differences inside the seed spread, so this report makes **no** accuracy claim for the mechanism. The routing path costs exactly 24,977 parameters (+61.5%), is free at the batch sizes used by the executor, and costs up to \(6.3\times\) wall-clock in the dense-training regime.

Finally, and most usefully, we instrument the *learned* topology rather than only the accuracy. Probing the released routing weights round by round shows the mechanism is live — self-loops take only ≈4% of the fan-out budget, and messages do cross slots — but that its graph is narrow: a batch of 88 real transitions reaches 4.12–5.19 distinct destinations per sample out of a \(26\times4\)-edge budget, 6–18 of 26 slots receive anything, and the top six absorb 88–100% of incoming edges. The controls decide the interpretation. An untrained kernel of identical configuration, fed the same transitions, has a destination Jaccard of exactly 1.000 across the batch with 4 effective receivers — a fixed backbone, before any gradient step — while the same untrained kernel fed random states disperses over all 26 slots. The narrowness on task inputs is therefore an artefact of the input geometry and the initial score field, and what training adds is dispersion (per-sample Jaccard 0.656 → 0.427 across rounds, effective receivers 5.43 → 8.19), not an escape from the small set.

We then push past description into intervention, because a description of the graph cannot say whether the graph is what produces the answer. Freezing the executed edge set to a fixed backbone, handing every input *another* input's destination set, and deleting every edge at inference all leave all 34 held-out predictions unchanged on the released checkpoint — while removing the routing block altogether costs 0.088 held-out and 0.125 chain, and substituting an untrained edge set moves 4 of 34 predictions. The routing block is therefore load-bearing through its per-slot recurrent rewrite, not through its selection (§7.7). The control grid trained from scratch agrees: the frozen arm ties the learned arm inside the seed spread (0.883 vs 0.892 held, 0.600 vs 0.633 chain8), the random-set arm collapses to 0.108, and an inbound cap that halves destination overlap and triples effective receivers leaves two of the three cells digit-identical to the learned cell and costs 0.294 held-out in the third — nearly the behaviour an inert selection term predicts. The consequence is a target rather than a retraction: the correct attribution of the chain gain is *not* "content-addressed pairwise exchange" but "weighted staged aggregation through a sparse backbone", the input-dependence the mechanism does have is measurable and training-produced, and the open problem is to make the chosen traffic matter. §7.7 states the falsifiable acceptance test any such change must pass.

---

## 1. Introduction

### 1.1 Where routing decisions are usually made

There are three dominant ways for a neural network to decide which information reaches which computation:

1. **Attention** scores every pair of positions with a query–key product, normalises the scores into a convex mixture, and reads a weighted sum. It is dense, symmetric in structure, and always lets every element see every other element.
2. **Mixture-of-Experts** routing sends a token's entire representation to one or a few expert *modules*. The unit being routed is a token; the units doing the selecting are learned gate parameters shared across the layer.
3. **Fixed pooling.** A recurrent symbolic core — the family this project's kernel belongs to — commonly summarises a knowledge set by summing or averaging all slots, then feeds that single global vector back to every slot. Every slot receives the *same* mixture. There is no routing decision to make, hence no decision to learn.

Option 3 is what our own kernel did before this work, and it is what the class docstring still says: *"Neural Horn satisfaction. Fixed aggregation over symbol rows, no attention."* Sum-pooling is sufficient to count satisfied antecedents (it is a count, so AND/OR thresholds the same statistic differently), but it is a bottleneck for anything that needs item *i*'s state to reach item *j* specifically.

### 1.2 The claim

We introduce **neuron-level self-routing**: the routed unit is a single recurrent slot, and the decision-maker is a small learned function of that slot's own state. Each round, every slot offers a compressed version of what it knows, every slot advertises what it is willing to accept, an MLP judges each ordered pair, and the source keeps its best \(k\) destinations by hard selection. There is no attention block, no query–key dot product, no softmax over destinations, and no separate router module consulted by the core.

The claim is deliberately narrow. We claim that:

- **(C1)** the mechanism is implementable inside a recurrent symbolic core without introducing attention, at a parameter cost that is exactly attributable and small in absolute terms;
- **(C2)** under a matched, converged, multi-seed protocol it degrades neither single-step accuracy nor
  self-composed chain accuracy. It used to claim more: the +0.150 chain8 gap of §6.1 re-measures as +0.016
  under the current code, inside the seed spread, and is retracted in §6.1a. C2 is therefore a
  *non-regression* statement at +61.5% parameters, not a gain statement.
- **(C3)** what it actually does is measurable, and in our released model the concentration of traffic onto a few destinations is present *before* training, so the gain must be attributed to subset-selective weighted aggregation rather than to learned content-addressed exchange (§7);
- **(C4)** the selection can be *deleted* at inference — every edge removed, or one fixed set pinned, or each input handed another input's set — without changing any of the 34 held-out predictions, so the released checkpoint's benefit comes from the per-slot rewrite the routing block adds, and the dynamic part of the mechanism is not yet load-bearing. §7.7 states this as the acceptance test the follow-up work has to pass rather than as a reason to drop it.

We do **not** claim state-of-the-art reasoning, we do not claim the mechanism substitutes for attention in language modelling (the language path of the repository is untouched and does not use it), and we do not claim it performs unbounded arithmetic (§8.3).

### 1.3 Why the task design matters here

An architecture claim about information routing is trivially faked by a leaky task. Two earlier measurements in this project were invalidated on exactly those grounds and are retracted in the accompanying report: with the answer symbol present as an input channel, a conclusion head scoring 1.000 on held-out transitions was a copier, not a reasoner; and a learned per-symbol identity embedding reduced the task to table lookup, which an MLP matched perfectly (train 1.000 / held-out exponent 0.000). The protocol in §5 therefore *hides* the conclusion channel (`consequent_input=False`) and *commits the network's own prediction* (`commit_predicted=True`), and additionally refuses to let a free identity embedding stand in for magnitude (§6.2). The configuration guard is enforced in code:

```python
if self.commit_predicted and self.consequent_input:
    raise ValueError('commit_predicted requires consequent_input=False, otherwise the '
                     'network is asked to commit a value it was handed')
```

### 1.4 Contributions

1. A precise specification of attention-free neuron-level self-routing, with the parameter accounting and complexity bounds (§3, §4).
2. A proof-of-non-equivalence with attention, stated as three structural properties rather than as rhetoric (§4.5).
3. Matched-budget, three-seed, paired measurements against a fixed-pooling reference, on both single-step generalisation and self-composed multi-hop chains, including the negative results that preceded them (§6).
4. Round-by-round instrumentation of the learned edge topology, and a code-level account of why hub collapse is the expected fixed point without a destination-side constraint (§7).
5. Two released checkpoints — the dense reference and the routing model — reproducible to the digit (§9, §11).

---

## 2. Background

### 2.1 The three-layer core

GeoLogNet's reasoning path is split so that a claim can always be attributed to exactly one layer.

| Layer | Object | Responsibility | Uses routing? |
|---|---|---|---|
| Rules and ledger | `LogicNode`, `Knowledge`, memory ledger | Holds premises, derived lemmas, and the ground structure of each step. Pure data. | no |
| **GLN kernel** | `MixedGLNKernel` | Reads the current knowledge set as one row per symbol and answers two questions: is this rule applicable, and which symbol follows. The only learned *inference* step. | **yes, optionally** |
| Control and conclusion heads | `MixedProofReasoner`, `MixedAddressTransformer` | Whether to continue, prove, backtrack or give up; which subtree to descend into. | retrieval-side only |

The routing mechanism described here lives entirely inside the second layer. The small Transformer in the third layer (`MixedAddressTransformer`, 8-wide, 2 heads) is a separate module used to select an address — a left/right/no-descent decision over subtree role histograms — and it is not a message-passing path between symbol slots. This report is about the path that has no attention in it.

### 2.2 Kernel before routing

A knowledge state is presented to the kernel as one row per symbol slot \(i \in \{1..S\}\):

\[
c_i = \big[\, \text{known}_i,\ \text{antecedent1}_i,\ \text{antecedent2}_i,\ \text{consequent}_i \,\big] \ \Vert\ v_i \ \in \mathbb{R}^{4 + V}
\]

The first four channels are the structural role channels. The optional block \(v_i \in \mathbb{R}^{V}\) (`value_channels`) carries magnitude features and is the only way a symbol's *value*, as opposed to its role, reaches the network. Alongside the rows, the kernel receives five structural metadata flags — `is_atom`, `is_and`, `is_or`, `has_antecedent_1`, `has_antecedent_2` — and never receives the goal symbol.

The pre-existing forward pass is:

\[
m_i = \text{message}(c_i), \qquad
z = \text{context}\Big(\big[\textstyle\sum_i m_i / \sqrt{S}\ \Vert\ \text{meta}\big]\Big)
\]

\[
h_i^{(0)} = m_i, \qquad
h_i^{(t+1)} = \text{GRU}\big(\,[\,m_i \Vert z\,],\ h_i^{(t)}\,\big) \quad\text{for } t = 0 .. R_m{-}1
\]

Every slot sees the *same* pooled summary \(z\). Two heads read the result: an applicability head over the pooled summary (2 classes) and a conclusion head over each row (1 logit per slot, i.e. "which symbol is this rule's consequent"). The class docstring's invariant still holds for the default configuration: no attention, no learned forwarding target, no fan-out.

---

## 3. Method: neuron-level self-routing

### 3.1 Definition

Given the post-message states \(h_i \in \mathbb{R}^{W}\), each routing round \(r = 1 .. R\) performs:

\[
s_i = \text{send}(h_i) \in \mathbb{R}^{d}, \qquad
u_j = \text{recv}(h_j) \in \mathbb{R}^{d}
\]

\[
\ell_{ij} = \text{score}\big(\,[\,s_i \Vert u_j\,]\big) \in \mathbb{R}
\qquad\text{(one score per ordered pair)}
\]

\[
\mathcal{E}_i = \operatorname{topk}_{j}\big(\ell_{ij},\ k\big), \qquad
\alpha_{ij} = \sigma(\ell_{ij}) \cdot \mathbb{1}[j \in \mathcal{E}_i]
\]

\[
\tilde{z}_j = \sum_{i=1}^{S} \alpha_{ij}\, s_i, \qquad
\rho_j = \text{rctx}\big(\,[\,\tilde{z}_j \Vert \text{meta}\,]\big) \in \mathbb{R}^{W}
\]

\[
h_j \leftarrow \text{GRU}\big(\,[\,h_j \Vert \rho_j\,],\ h_j\,\big)
\]

After \(R\) rounds the original pooled summary \(z\) and the two heads are unchanged; they now read a state that has also absorbed \(R\) rounds of selected, unnormalised neighbour traffic.

Two details of the definition are load-bearing and easy to lose:

- **The payload is the offer, not the hidden state.** What travels along an edge is \(s_i \in \mathbb{R}^d\) with \(d = 8 \ll W = 48\). The message budget per edge is one third of the slot width, so routing cannot substitute for a wider residual stream.
- **The mask is applied after the sigmoid, by multiplication.** \(\alpha_{ij}\) is exactly zero for a rejected edge, which is what makes the destination-side gradient asymmetry of §7.2 unavoidable.

### 3.2 Communication depth as its own knob

`message_rounds` (\(R_m\)) and `route_rounds` (\(R\)) are independent. \(R_m\) controls how many times each slot is refreshed against the global summary; \(R\) controls how many times a message may hop. An item's state can therefore travel a path of up to \(R\) edges per forward pass, while the per-slot compute stays constant. This is the property that made a multi-hop gain plausible before we measured it, and §6.4 shows it is where the measured effect lives.

### 3.3 Per-round complexity and edge density

Per forward pass, for a knowledge set of \(S\) slots, routing materialises \(S^2\) pair scores per round and \(k S\) surviving edges per round. With the released configuration (\(S = 26\), \(k = 4\), \(R = 3\)):

- candidate edges per sample per forward: \(R \cdot S \cdot k = 312\);
- scored ordered pairs per sample per forward: \(R \cdot S^2 = 2028\);
- per-round edge density: \(k/S = 15.4\%\).

The sparse-dense ratio is therefore \((S-k)/S = 84.6\%\) of ordered pairs are scored and discarded each round. The mechanism is *computationally* dense and *communicatively* sparse: its memory traffic is \(O(B S^2 d)\), which is exactly what §6.5 prices.

### 3.4 Parameter accounting

For \(W = 48\), \(d = 8\), metadata width 5, the routing path adds:

| Component | Shape | Parameters |
|---|---|---|
| `route_send` | Linear(48 → 8) | 392 |
| `route_recv` | Linear(48 → 8) | 392 |
| `route_score` | Linear(16 → 8), SiLU, Linear(8 → 1) | 145 |
| `route_ctx` | Linear(13 → 48), SiLU, Linear(48 → 48) | 3,024 |
| `route_update` | GRUCell(96 → 48) | 21,024 |
| **Total** | | **24,977** |

The released dense reference has 40,617 parameters and the routing model 65,594; the difference is 24,977, which matches the table term by term. Two observations follow. First, the selection logic is almost free and the absorption is not: the pair scorer plus the two endpoint projections together are 929 parameters (3.7% of the addition), while the destination-side context MLP and GRU update are 24,048 (96.3%). Second, because the scoring function is so small relative to the update, the mechanism's expressive burden sits in *which edges survive*, not in *how sharply they are scored* — and §7 shows that in practice the surviving set is decided largely at initialisation.

---

## 4. Why this is not attention (and not the others either)

We state this as structural properties of the implementation rather than as tone, because the distinction is checkable in code and was the point of the design.

**P1 — No bilinear form.** The score is \(\text{score}([s_i \Vert u_j])\) where `score` is a two-layer MLP with a nonlinearity in the middle. Attention computes \(q_i^{\top} k_j / \sqrt{d}\). Concretely: attention scores are *rank-bounded* by \(d\) and satisfy \(\ell_{ij}\) depending on the pair only through inner products of two linear images; our \(\ell_{ij}\) can express, e.g., "forward only if I am carrying a magnitude and the target is a `plus` operator", a predicate that no bilinear form over 8-dimensional projections represents exactly.

**P2 — Asymmetry by construction.** The concatenation is ordered, `cat(send_i, recv_j)`, so swapping endpoints presents the network with a different vector. Nothing in the path is required to be symmetric, and the role split (what I offer vs what you accept) is what makes a directed edge a first-class object rather than an emergent property of a symmetric similarity.

**P3 — No normalisation over destinations.** Attention applies softmax over \(j\), forcing each query's mixture to sum to one; a source that "wants" two targets must trade them off. Here \(\alpha_{ij}\) is a product of an uncalibrated sigmoid and a hard mask. A source can forward to all \(k\) targets at full weight, and a destination's input \(\tilde{z}_j = \sum_i \alpha_{ij} s_i\) is a plain sum whose norm grows with the number of sources that chose it. This is the difference between *broadcast* and *blend*. It is also the property that lets the hub phenomenon of §7 appear as a large-magnitude signal rather than being washed out by averaging.

**P4 — Selection is inside the recurrence, at slot granularity.** MoE routes a token's whole representation between parallel expert modules chosen by a gate that is external to the representation being routed. Here the same slot both decides and computes, and the state being routed is one slot's processed hidden vector, not a token's.

**P5 — No auxiliary routing objective.** There is no load-balancing loss, no entropy regulariser, no capacity factor, no token-drop protocol, and no Gumbel or straight-through relaxation. Top-\(k\) is exact, and its gradient consequences are stated in §7.2 rather than hidden behind a surrogate.

Table for orientation:

| Property | Attention | MoE top-\(k\) | Fixed pooling | **This work** |
|---|---|---|---|---|
| Unit routed | token/position | token | none (all pooled) | **one recurrent slot** |
| Score function | \(q^{\top}k/\sqrt d\) | gate MLP on token | — | MLP on **concatenated endpoint states** |
| Destinations per source | all (weighted) | 1–\(k\) experts | 1 global | exactly \(k\), hard top-\(k\) |
| Normalised | yes (softmax) | yes (renormalised) | n/a | **no** |
| Directed graph object | implicit | none | none | **explicit, enumerable per round** |
| Symmetric | yes | n/a | n/a | **no** |
| Needs \(O(S^2)\) scores | yes | no | no | **yes (training only)** |
| Communication depth | 1 layer = 1 hop | 1 layer = 1 hop | 0 (star) | **\(R\), explicit** |

---

## 5. Experimental protocol

### 5.1 The formal language

The task is exponent-law rewriting over \(x^e\). The alphabet is fixed: four addition steps, three subtraction steps, two multiplication steps.

| Operator | Effect on exponent | Legality |
|---|---|---|
| `plus1 … plus4` | \(e \mapsto e + a\) | result \(< E\) |
| `minus1 … minus3` | \(e \mapsto e - a\) | \(e \ge a\), result \(\ge 0\) |
| `times2`, `times3` | \(e \mapsto e \cdot a\) | result \(< E\) |

With \(E = 16\) states, the symbol set is \(S = E + |\text{ops}| + 1 = 16 + 9 + 1 = 26\): one slot per exponent, one per licensed operator, one discard slot. Each step is presented to the kernel as an AND-rule node \((\text{state}, \text{op}) \rightarrow \text{consequent}\) whose consequent channel is **zeroed**, so the answer appears nowhere in the input.

Magnitude is given to the network through a fixed thermometer code in the `value_channels` block. State slot \(e\) sets exactly \(e\) bits: \(\mathbb{1}[\text{index} < e]\). Operator slot for \((\text{kind}, a)\) sets \(|a|\) magnitude bits plus one of three kind bits. For \(E = 16\) and \(\max a = 4\), \(V = 16 + 5 + 3 = 24\), giving `coordinate_width` \(4 + 24 = 28\), matching the released configuration exactly.

The choice of code is not cosmetic and was corrected mid-project: writing \(\mathbb{1}[\text{index} \le e]\) gives each value \(e+1\) bits, so adding operand and increment yields \(e+a+2\) against a correct slot holding \(e+a+1\), a *guaranteed* \(+1\) overshoot. The resulting error spectrum was diagnostic — every miss at \(+1\) or \(+2\), never negative. After the fix the error spectrum became symmetric (−2, −1, +2) and held-out accuracy rose from 0.829 to 0.902 under the same recipe. Off-by-one bugs in a numeric encoding are invisible to accuracy and visible in the sign distribution of errors.

Legality checking stays outside the network by design: the question under test is who performs the *transformation*, not who owns a bounds table.

### 5.2 Splits

Every \((\text{state}, \text{op})\) pair is labelled legal/illegal and assigned to one fold:

- **train**: the 88 pairs the model is fitted on (\(E = 16\), `held_exponents=3`, `held_op=times3`);
- **exponent**: legal pairs whose *operand exponent* was never seen as an operand (\(e \bmod 3 = 1\), i.e. \(e \in \{1,4,7,10,13\}\)), 34 pairs. Every value in the fold still lies in the thermometer range and has trained neighbours; this fold tests **interpolation inside a trained operator**;
- **op**: legal pairs using an operator never trained with (`times3`), which tests **transfer to an unseen operator** (a doubling-to-tripling step).

We report all three, and §8 is largely about not overreading the first one.

### 5.3 Metrics

| Metric | Definition |
|---|---|
| `train_acc` | conclusion accuracy on the 88 trained pairs; the convergence gate |
| `held` (exponent) | conclusion accuracy on the 34 unseen-operand pairs |
| `op_acc` | conclusion accuracy on unseen-operator pairs |
| `legality` | applicability-head accuracy, including illegal (out-of-domain) pairs |
| `chain8` | trials (of 20) where 8 consecutive legal steps are all correct, **each step fed the network's own previous output** — no teacher forcing, no Python-side value |

`chain8` is the mechanism-relevant metric: an error at hop \(t\) makes the remainder of the trial wrong, so it measures whether representations survive being composed. Only operators legal at the current value are sampled, so a trial genuinely attempts 8 transformations. (An earlier version terminated a chain on an illegal draw and still recorded it as a clean run, inflating 4/8/16-hop figures to 0.825/0.775/0.800; corrected and re-measured.)

### 5.4 Paired design

The comparison arms differ in exactly one config field (`route_rounds` 0 vs 3) and share seed, step count, learning rate, alphabet size, width, message rounds, fan-out, held-out design and trial count. Adam, learning rate \(3\times10^{-3}\), gradient-norm clip 1.0, loss \(0.5\cdot\text{BCE}(\text{applicable}) + \text{CE}(\text{consequent})\) over legal pairs, evaluated on the full tensorised batch. We train only `model.gln`, i.e. the kernel.

We additionally require **convergence before comparison**: the arm is only eligible for a conclusion if `train_acc = 1.000` in both arms. This rule exists because it was violated before it was stated, with instructive consequences (§6.4).

### 5.5 Environment

Python 3.13.17, `torch 2.15.0+cpu`, Windows 11 (10.0.26300), CPU only, single process. No GPU was used at any point; all timings are wall-clock on that machine and are reported as ratios rather than absolutes.

---

## 6. Results

### 6.1 Main paired comparison, converged, three seeds

Step count 6000, alphabet \(E = 16\), held-out \(n = 34\), 20 chain trials, seed swept over \(\{0,1,2\}\).
**Ten of the eighteen held-out / chain8 / `op_acc` figures below do not reproduce under the current code, and
no cell reproduces on all three; §6.1a is the table to cite.**

| Arm | Params | Seed | train | **held** | op_acc | held legality | **chain8** |
|---|---|---|---|---|---|---|---|
| fixed pooling (`route_rounds=0`) | 40,617 | 0 | 1.000 | 0.824 | 0.167 | 1.000 | 0.600 |
| | | 1 | 1.000 | 0.882 | 0.500 | 0.971 | 0.500 |
| | | 2 | 1.000 | 0.912 | 0.500 | 1.000 | 0.600 |
| | | **mean** | 1.000 | **0.873** | 0.389 | 0.990 | **0.567** |
| **neuron self-routing (`route_rounds=3`)** | 65,594 | 0 | 1.000 | **0.912** | 0.333 | 1.000 | **0.800** |
| | | 1 | 1.000 | 0.882 | 0.500 | 1.000 | **0.750** |
| | | 2 | 1.000 | 0.882 | 0.167 | 0.971 | 0.600 |
| | | **mean** | 1.000 | **0.892** | 0.333 | 0.990 | **0.717** |
| **Δ (mean)** | **+24,977 (+61.5%)** | | 0.000 | **+0.019** | −0.056 | 0.000 | **+0.150** |
| **seed range** | | | | 0.088 → **0.030** | | | 0.100 → 0.200 |

### 6.1a The same grid re-measured under the current code, and the retraction it forces

Re-running this table's own driver cell by cell (`--exponents 16 --steps 6000`, one process per seed, every
cell reaching `train_acc` = 1.000) reproduces six of its twelve held-out / chain8 numbers — eight of eighteen
once the `op_acc` column is included — and moves the rest:

| Seed | dense, published → re-measured (held / chain8) | routing, published → re-measured (held / chain8) |
|---|---|---|
| 0 | 0.824 / 0.600 → 0.824 / **0.650** | 0.912 / 0.800 → 0.912 / 0.800 ✓ |
| 1 | 0.882 / 0.500 → **0.912 / 0.600** | 0.882 / 0.750 → **0.912 / 0.500** |
| 2 | 0.912 / 0.600 → 0.912 / 0.600 ✓ | 0.882 / 0.600 → **0.853** / 0.600 |
| **mean** | 0.873 / 0.567 → **0.883 / 0.617** | 0.892 / 0.717 → **0.892 / 0.633** |

| | held | chain8 | seed range (held) | seed range (chain8) |
|---|---|---|---|---|
| Δ (routing − dense), published | +0.019 | **+0.150** | 0.088 / 0.030 | 0.100 / 0.200 |
| Δ (routing − dense), re-measured | **+0.009** | **+0.016** | 0.088 / 0.059 | 0.050 / 0.300 |

**The +0.150 chain8 effect is retracted.** Under the current code the paired difference is +0.009 held-out and
+0.016 on chain8 — inside the seed spread of either arm, and at \(n = 20\) trials +0.016 is one third of a
trial. The published table was not wrong arithmetic; it was a measurement of a code state that no longer
exists — the thread-count alternative is tested below and excluded — and the drift is not uniform across seeds
(on these two metrics, seed 0's routing cell and seed 2's dense cell reproduce exactly while seed 1 moves both
arms). Including the `op_acc` column, which resolves at one sample of six, raises the displacement to ten of
eighteen figures: eight reproduce, and no single cell reproduces on all three metrics. Any change to the RNG
stream — training shuffling, the order in which `chain` trials draw, or the magnitude-table fix in §8.9 — can do
this, which is precisely why §6.2's lesson applies to our own headline number.

Artifacts: `docs/measurements/algebra-routing-recheck-20261213.json` — this table per seed, a `reproduction`
block listing all eighteen published/re-measured pairs with the source of each, and a `thread_control` block.
Provenance is now uniform: every cell is the published driver's own output. The dense cells come from its
stdout (it writes its JSON only after both arms finish, and seeds 0 and 2 were stopped at the wall-clock limit),
seed 1's two cells from its completed JSON, and the routing cells for seeds 0 and 2 from
`outputs/route3-only-20261213.py`, a wrapper that calls the same `run_cell` for one arm per process — each cell
reseeds first, so the RNG stream is the driver's. Those three routing cells are also digit-identical to the
`learned/cap0` cells of `docs/measurements/algebra-route-controls-20261213.json` at all three seeds
(`grid_agreement` in the artifact), so §7.6's grid and §6.1's driver measure the same quantity and either may be
cited for the other — which is also what makes the re-measurement reproducible from the published repository,
since the wrapper script lives under the gitignored `outputs/`.

One candidate mechanism for the drift was tested rather than asserted: every re-run above used
`OMP_NUM_THREADS=1`, while the original measurement did not pin thread count, and CPU reduction order changes
summation in the GLN update. At \(n = 34\) held-out pairs and \(n = 20\) chain trials a single flipped argmax
is worth 0.029 and 0.050 — the same order as the observed displacement. **That explanation is excluded.** Seed
1, the seed whose cells moved most, was re-run through `tools/compare_algebra_routing.py` at 8 threads and
returned 0.912 / 0.167 / 0.600 (dense) and 0.912 / 0.333 / 0.500 (routing), digit-for-digit the same as the same
cells at one thread and still not the published 0.882 / 0.500 / 0.500 and 0.882 / 0.500 / 0.750. Two harnesses
and two thread counts therefore agree with each other and disagree with §6.1, which leaves the one remaining
explanation: those cells belonged to a code state that no longer exists. The same run is also the cleanest
demonstration of the rule this report keeps having to relearn — its footer prints "chain +0.100 … above noise"
because at a single seed the seed spread is zero by construction, so a one-seed verdict is vacuous even when the
tool labels it. Recorded in `thread_control` of
`docs/measurements/algebra-routing-recheck-20261213.json`. Seed 0's routing cell, the one row of §6.1 that the
released checkpoints depend on, was likewise re-run through the driver and came back 0.912 / 0.800 — the published
pair, at `train_acc` 1.000 — so §6.3's seed-0 comparison survives the retraction while the three-seed mean does
not.

What survives the retraction:

- **No regression.** Routing is never worse than the dense arm by more than noise, and every cell trains to
  1.000 — the +24,977 parameters do not cost accuracy.
- **The seed-0 pair of the released checkpoints still reproduces bit-for-bit**, both under
  `tools/train_algebra_release.py` (§6.3: 0.824 / 0.600 versus 0.912 / 0.800) and through §6.1's own driver
  (routing 0.912 / 0.800 at `train_acc` 1.000). That is a single seed, which §8.2 already says cannot carry an
  architectural claim; it is now also clear it is the *optimistic* end.
- **Everything in §7 stands**, because §7 measures the released weights and the grid arms, not §6.1's cells.
  §7.6's `learned` arm and §7.7's ablation are computed on the reproducible values above.
- **The mechanism's value is no longer an accuracy claim.** It is the execution property of §7 plus the
  attribution in §7.7: the routing block contributes a per-slot gated rewrite, its selection contributes
  nothing measurable yet, and the open problem is to make it.


Read honestly, three things appeared to happen at once. **This reading is superseded by §6.1a** and is kept
only so that the correction is auditable:

1. **Single-step accuracy is a tie.** +0.019 mean, well inside the ±0.044 seed spread of either arm. No claim here.
2. **~~Composition improves, and the distributions barely overlap.~~** As written this cited per-seed chain8 of 0.600 / 0.750 / 0.800 against a reference maximum of 0.600 and called the +0.150 "the strongest effect we have". §6.1a re-measures that shift as **+0.016** — a quarter of a chain trial — and the per-seed ordering becomes 1 improves, 1 falls, 1 ties. The claim is withdrawn; the arithmetic was never the problem, the cell was.
3. **~~Seed variance narrows on the held-out fold~~** (0.088 → 0.030), with the worst seed rising 0.824 → 0.882. Re-measured: the routing arm's range is **0.059**, not 0.030, and its worst seed (0.853) is *below* the published worst (0.882). The variance-narrowing observation does not survive either.

Unseen-operator accuracy (`op_acc`) showed **no improvement** in the published cells (0.389 → 0.333). The fold is tiny: `times3` is legal for exponents 0–5 only (6 · 3 = 18 leaves the domain), so the metric moves in sixths and the observed 0.167 / 0.333 / 0.500 correspond to 1, 2 and 3 correct pairs. §6.1a re-measures it as 0.167 → 0.333, i.e. one pair per seed in the other direction — and this is the column where four of six cells failed to reproduce, which is the whole point: at \(n = 6\) neither sign is arguable, and the published table reported it as though it were.

### 6.2 The measurement that preceded this one, and why it was wrong

A single point on a single seed is not an effect. The same mechanism was measured twice before the present protocol was adopted:

**(a) Unconverged grid** (`exponents=20`, paired seeds, `algebra-routing-compare-20261213.json`):

| Steps | Arm | Params | held mean | per-seed held | chain8 |
|---|---|---|---|---|---|
| 1500 | `route=0` | 40,809 | 0.215 | 0.089 / 0.133 / 0.422 | 0.000 |
| 1500 | `route=3` | 65,786 | **0.326** | 0.267 / 0.222 / 0.489 | 0.000 |
| 3500 | `route=0` | 40,809 | **0.585** | 0.133 / 0.778 / 0.844 | 0.200 |
| 3500 | `route=3` | 65,786 | 0.429 | 0.244 / 0.244 / 0.800 | 0.167 |

The step-count effect **flips sign** between 1500 and 3500 steps (+0.111 vs −0.156), and both are smaller than the seed range at that step count (0.333 and 0.711 respectively). The obstacle at 3500 steps was optimisation, not representation: `route=0`, seed 0 reached a *training* accuracy of only 0.067 while seeds 1 and 2 hit 1.000/0.989 — one seed in three had not converged at all. Any architecture comparison performed in that regime measures convergence timing, not the architecture. §6.1 exists because we moved to a step count where every cell has `train_acc = 1.000`.

**(b) A step-sensitivity incident that produced a retraction.** In a related gap-probe, a 6-wide contiguous held-out band scored 0.089 at 5000 steps and **0.933 at 6000 steps**, same seed, same split. The initial report concluded "the model only performs local interpolation". That conclusion is withdrawn: the number was noise from an unconverged model, and a continuous 6-wide hole contains no trained operand at all, so 0.933 cannot be neighbour interpolation. The methodological lesson is the one that matters for this paper, and it is why §5.4 exists: *on this task family, generalisation metrics are so step-sensitive that no single-seed, single-step number supports any directional claim.*

### 6.3 Released checkpoints, reproduced bit-for-bit

Both models are retrained from scratch by one command and reproduce every published cell exactly (seed 0, `route_rounds` 0 vs 3).

| | dense | neuron-routing | Δ |
|---|---|---|---|
| parameters | 40,617 | 65,594 | +24,977 |
| `train_acc` | 1.000 | 1.000 | 0 |
| held (exponent) | 0.824 | **0.912** | **+0.088** |
| op (`times3`, 6 pairs) | 0.167 | 0.333 | +0.167 |
| chain8 | 0.600 | **0.800** | **+0.200** |
| all legality scores | 1.000 | 1.000 | 0 |

Note the tension with §6.1: seed 0 is the arm in which routing helps *most* on the held fold (+0.088) and where `op_acc` helps too, while seeds 1 and 2 show a tie or a loss on `op_acc`. The released single-seed deltas are therefore the optimistic end of the distribution; the three-seed means are the ones to cite — and §6.1a now reads those means as a tie. Note also that "exactly" is harness-relative: the same seed-0 dense recipe measured through §6.1's driver returns chain8 0.650 rather than 0.600, one trial of 20, which is the resolution floor of this metric and the reason §8.2 asks for per-seed values.

### 6.4 What the effect is consistent with

This section was written when §6.1's chain8 gap looked like an effect. After §6.1a, **no metric moves outside
noise** — +0.009 held-out, +0.016 chain8, both smaller than the seed range of either arm — so what follows is
a reading of what the mechanism *would* be consistent with, not of a measured gain. The structural change is
specific: information can now traverse up to \(R\) explicit hops per forward pass, which is the property a
network needs when it must *carry its own previous output into a new computation* and not when a single step's
answer is recoverable from the pooled summary. That is the shape the surviving evidence points at: §7.7 locates
the block's contribution in the per-slot gated rewrite it adds, not in the edges it selects, and the experiment
that would decide whether communication depth earns accuracy is not another grid but §7.7's acceptance test
applied to a router whose traffic reaches the state. We would not expect a gain on `train_acc` either, and
observe none.

Which part of the mechanism earns that gain is a separate question, and §7 changes its answer: the released model's destination set is nearly input-independent, so the effect is best attributed to subset-selective, reweighted aggregation rather than to content-addressed routing.

### 6.5 Cost

CPU, \(S = 30\), \(W = 48\), \(k = 4\), one forward + backward pass.

| batch | `route=0` | `route=3` | `route=8` |
|---|---|---|---|
| 1 | 9.2 ms | 6.9 ms | — |
| 172 | 18.3 ms | 115.0 ms | 252.5 ms |

Working-set increment: ≈0 MiB at batch 1; +4.9 MiB at batch 172 with `route=3`; +202 MiB with `route=8`.

The cost is exactly what §3.3 predicts. The executor scores one candidate at a time (batch 1), and there the mechanism is free — the batch-1 difference sits inside measurement noise. Training over the full pair tensor pays for \(O(B S^2)\) pair evaluation: at \(B = 172\), \(S = 30\), 3 rounds, \(6.3\times\) wall-clock. Scaling in \(R\) is roughly linear (115 → 253 ms for 3 → 8 rounds) with memory growing superlinearly, so \(R\) is bounded by training-time memory rather than by any structural limit.

---

## 7. What the network actually learned — and what it did not

Accuracy alone would have let us tell a comfortable story. Instrumenting the released routing
weights, and then instrumenting the controls we did not expect to need, does not.

All three arms below are measured by `tools/probe_route_topology.py`, which hooks `route_score` (called
once per routing round, in order) and then asks the kernel itself for the edge set via
`MixedGLNKernel.selection()` — the same function `forward` calls — so the table describes the graph that
ran rather than a re-derivation that can drift from it. The released kernel does not return its selected
edges: `MixedKernelOutput` carries only the two head tensors, so without this tool the topology claim in
this section would be uncheckable by anyone else. Statistics are taken over the 88 transitions the arm
was trained on (70 of them legal; illegal steps are still real kernel inputs), for \(S = 26\), \(k = 4\),
\(R = 3\).

*targets/sample* = mean number of distinct destinations reached by the 26 sources of one transition
(against a per-source budget of \(k = 4\)); *receivers* = slots with at least one incoming edge across the
whole batch; *top-6 share* = their share of all incoming edges; *cut gap* = mean
\(|\ell_{(k)} - \ell_{(k+1)}|\) per source, the margin at the selection boundary; *logit std* = dispersion
of the score field. Two dynamism columns were added for this revision, because the shape numbers cannot
answer whether the destination *set* depends on the input: *dest Jaccard* = mean overlap between the
destination sets of two transitions in the batch (1.0 = the same slots for every input, no matter what
the score field says), and *eff. receivers* = \(\exp H\) over the batch-aggregated in-degree, which
distinguishes "eight hubs take everything" from "twenty slots are roughly equally busy".

### 7.1 Three arms, identical configuration

| Arm | Round | targets / sample | receivers (batch) | top-6 in-degree share | self-loops | dest Jaccard | eff. receivers | logit std | cut gap |
|---|---|---|---|---|---|---|---|---|---|
| **released (trained)** | 0 | 4.12 | 6 / 26 | 1.000 | 0.038 | 0.656 | 5.43 | 3.281 | 0.091 |
| | 1 | 4.44 | 9 / 26 | 0.887 | 0.037 | 0.536 | 7.10 | 3.643 | 0.487 |
| | 2 | 5.19 | 18 / 26 | 0.876 | 0.041 | 0.427 | 8.19 | 3.684 | 0.085 |
| *untrained, task inputs* | 0 | 4.00 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.002 | 0.001 |
| | 1 | 4.00 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.003 | 0.006 |
| | 2 | 4.00 | 4 / 26 | 1.000 | 0.038 | 1.000 | 4.00 | 0.006 | 0.010 |
| *untrained, random inputs* | 0 | 4.25 | 26 / 26 | 0.319 | 0.038 | 0.100 | 25.10 | 0.004 | 0.000 |
| | 1 | 4.00 | 26 / 26 | 0.318 | 0.038 | 0.094 | 25.14 | 0.004 | 0.003 |
| | 2 | 4.00 | 26 / 26 | 0.318 | 0.038 | 0.094 | 25.14 | 0.006 | 0.008 |

Five things follow, and the third and fourth changed this section's numbers when the probe was fixed
(§7.2).

**(a) The mechanism is live, and the fan-out budget is not spent on the sender.** Self-loops take
3.7–4.1% of the budget in every arm, so the worst-case design failure — each neuron forwarding to itself,
which would make routing an expensive no-op — is empirically absent. The other column needs care: because
`topk` returns unique indices, the \(k = 4\) edges of *one* source are distinct destinations by
construction, so per-source distinctness carries no information. The informative reading is per
*transition*: one input issues \(26 \times 4 = 104\) edges and they land on 4.12–5.19 different slots,
which is the collapse stated at its sharpest — the sources inside a transition overwhelmingly agree about
where to send.

**(b) Training genuinely increases content-dependence.** Score dispersion rises by about three orders of
magnitude (0.002–0.006 → 3.28–3.68) and the boundary margin from \(5\times10^{-4}\)–\(10^{-2}\) to
0.085–0.487. At initialisation the ranking is not merely flat, it is degenerate; after training the
decision is not.

**(c) The hub predates training, and more strongly than the first version of this table said.** An
untrained kernel of the *same configuration*, fed the task's own transitions, sends all 88 transitions to
the **same 4 slots**: destination Jaccard exactly 1.000, top-6 share 1.000, 4 effective receivers, in all
three rounds. Nothing about the destination set depends on the input at initialisation.

**(d) The collapse belongs to the task's states, not to the mechanism.** The control that separates these
two readings is the third arm: the same untrained kernel fed **random** states does *not* concentrate —
26 of 26 receivers, top-6 share 0.318, 25.1 effective receivers, Jaccard 0.094. So the init-time hub is
an interaction: real transition rows are near-collinear in the pair-score field (24 of the 28 input
channels are the same thermometer block, whose entries differ only by how many exponents are below the
operand), and a degenerate score field plus index-ordered `topk` tie-breaking selects the same few slots
for all of them. Training lifts the degeneracy (b) and widens the receiver union 4 → 6 → 9 → 18 across
rounds, but never past 18 of 26.

**(e) The trained selection is partly dynamic, the trained graph is still narrow.** Destination Jaccard
falls to 0.656 / 0.536 / 0.427 across rounds, so different transitions do route to different slot sets —
the earlier claim that "only the gate weights vary" was too strong, and it came from the wrong tensor
(§7.2). Erasing the magnitude block of every input moves the destination set of 88 of 88 transitions, with
mean Jaccard 0.000/0.000/0.002 (the same perturbation applied to the untrained arm gives 0.062/0.000/0.000,
i.e. there too the set moves but stays within a handful of index-adjacent slots). What remains true is the
capacity limit: round 0 puts 100% of the batch's traffic into 6 of 26 slots.

### 7.2 Retracting our own earlier readings

> **⚠️ Retracted (measurement).** The first version of the §7.1 table was computed on the wrong tensor.
> `tools/probe_route_topology.py` registered hooks on both `route_score` and `route_send` and then read
> `captured[2r]` as the score field, but forward hooks fire in call order, and `forward` calls
> `route_send` first. Every row therefore described the \([B, S, 8]\) `route_send` activations while
> printing \(S = 26\) as the denominator: "targets 7.28 / 26" was the count of touched *channels* out of 8,
> and "8 / 26 receivers" was 8 channels, not 8 of 26 slots. Corrected, the released arm has 6 (not 8)
> receivers in round 0 with top-6 share 1.000 (not 0.927), dispersion 3.28 (not 1.14), and the
> random-input arm disperses (26 receivers, 0.318) instead of concentrating. The retraction below stays in
> force, but its numbers are superseded by §7.1 as printed now. This survived review because the re-derivation
> in the tool was written to *mirror* `forward` rather than to call it; `selection()` is now the single
> source of truth for both, and `test_published_measurement_matches_a_fresh_probe` (§10) is what caught it.

> **⚠️ Retracted (earlier).** An internal report for this release stated that the released model had *learned*
> a hub: "6/26 receivers, top-6 absorbing 1.000, against 26/26 receivers and top-6 = 30.0% for an
> untrained kernel of identical configuration", concluding that concentration "is a training result, not
> a mechanism bias". That untrained figure was measured on a different alphabet size (\(S = 30\)) with a
> per-sample rather than per-batch share statistic, and it is **not reproducible** with the committed
> probe. Under the controlled comparison in §7.1 — same config, same statistic, same transitions — the
> untrained kernel is *more* concentrated than the trained one, not less. Table §7.1 supersedes that
> claim everywhere it appears. The self-loop measurement (≈4%) is unaffected and reproduces in all arms,
> in both the buggy and the fixed probe — which is why a wrong table can still look plausible.

The methodological point is worth stating plainly, because it cost us a headline: *any claim of the form
"training produced structure X" requires an untrained control measured with the identical statistic.* We
changed two things between arms — alphabet size and the denominator of the share — and those two changes
were the entire result.

### 7.3 What the chain gain then is evidence for

Read with §7.1, routing in the released model is best described as **weighted staged aggregation over a
narrow sparse backbone**: three rounds, each summing an unnormalised, input-weighted subset of
\(6\text{–}18\) destination slots. That is a real and different computation from the reference arm's
pooling, which sums *all* slots with equal weight:

\[
z = \textstyle\sum_{i=1}^{S} m_i \quad\text{(reference)}
\qquad\text{vs}\qquad
\tilde z_j = \textstyle\sum_{i} \alpha_{ij} s_i, \quad |\{j : \exists i,\ \alpha_{ij} > 0\}| = 6\text{–}18
\quad\text{(routing)}
\]

The added expressivity is therefore *subset-selective, reweighted integration* — not graph-style
communication between items. This reading was written against §6.1's original "+0.150 on self-composed
chains", which §6.1a re-measures as +0.016 inside the seed spread, so the accuracy pattern no longer supports
it: subset-selective integration is what the mechanism structurally adds, and whether it earns an accuracy
effect on this task family is now an open question rather than a measured one.

Two falsifiable predictions fell out of that reading, and both are now switches on `MixedLogicConfig`
rather than open questions, implemented for this revision and measured in §7.6:

1. **A frozen-topology arm** (`route_topology='frozen'`). The destination set is pinned to the one the
   untrained score field selects on the arm's own first batch, averaged over the batch so no single
   input decides it; the gates keep training. §7.1(e) narrows what this can show: since the trained sets
   already differ across inputs (Jaccard 0.43–0.66), a frozen arm that matches `learned` would mean the
   *input-specific* part of the selection is worthless, not that the selection is static.
2. **A random-subset arm** (`route_topology='random'`). A fixed \(k\)-subset per source, drawn from a
   uniform permutation with its own seed, scorer still trained for gate weights only. If it matches
   routing, the MLP is not doing the work — and since §7.1(d) shows the initial hub set is an artefact of
   near-collinear states rather than something the geometry prefers, this arm is also the test of whether
   dispersing the backbone *by itself* recovers the chain gain.

### 7.4 A lock-in account

The implementation explains why the initial hubs persist. Rejected edges have \(\alpha_{ij} = 0\)
*exactly* — the mask multiplies the sigmoid, so both the value and its derivative vanish. Hence:

- every source always keeps \(k\) edges, so `route_send` and the source-side scoring receive gradient
  uniformly across all slots — the offering side cannot starve;
- the accepting side of a slot is updated **only** when some other slot chose it. With the degenerate
  initial score field of §7.1(c) — Jaccard 1.000, four receivers — 22 of 26 slots are never chosen in
  round 0, so their `route_recv` parameters get no gradient at all, while the handful of winners
  accumulate gradient from every source that picked them.

The dynamics are self-reinforcing on the destination side from step one, which is exactly the shape of the
data: degenerate init selection (c) → dispersal only where the score field becomes content-dependent (b)
→ a 6-slot ceiling in round 0 even after training (e). This is a hypothesis about *dynamics*; the
concentration itself is measured.

Four interventions follow. (i) Cap incoming fan-in per destination — implemented as
`route_inbound_cap` and measured below. (ii) Add a coverage or entropy penalty on
\(\textstyle\sum_i \alpha_{ij}\) across destinations — not implemented, because §7.1(d) says the
degeneracy is largely an input-geometry problem, and the random-subset arm already tests the dispersed
backbone without adding a term to the objective. (iii) Sharpen or add temperature/margin to the score
field early in training, since §7.1(b) shows the boundary margin at init (\(5\times10^{-4}\)) is the
quantity that decides which slots ever get chosen — not implemented. (iv) Re-draw `route_recv`
periodically — not implemented. Each of (ii)–(iv) alters the routing objective, so each would require the
full paired three-seed grid of §6.1 to be comparable; (i) does not touch the objective, which is why it is
the one run here.

**(v) Make the traffic matter — added after §7.7, and it now outranks (ii)–(iv).** The measurements there
locate the binding constraint downstream of selection. With the trained weights, \(\vert\vert routed\vert\vert\)
has RMS 27.8–36.7, while the same slots with the edge set deleted score 0.106: the incoming term dominates
`route_ctx`'s input by more than two orders of magnitude. Yet deleting it changes no prediction, while
foreign traffic of comparable size — an untrained set, or every pair — changes 4–6 of 34. A signal that
large is not inert by accident: the optimiser appears to have calibrated the downstream read against the
one pattern its own selection produces, so the trained traffic carries no residual information and only
off-distribution traffic still moves the ranking. Concretely, \(\alpha_{ij} = \sigma(z_{ij})\cdot
\mathrm{keep}_{ij}\) is unnormalised and score dispersion is 3.28–3.68, so surviving gates saturate toward
1 and `incoming` is close to an unweighted sum of four senders at a magnitude no other kernel input has.
The candidates are therefore about magnitude and comparability, not about which slots are chosen:
normalise the gates per destination, rescale `incoming` before `route_ctx`, or give the rewrite a gate the
GRU cannot saturate past. Each alters the objective and needs §6.1's paired grid; the decision is §7.7's,
not the accuracy table's — after the change, deleting every edge must cost something.

### 7.5 A cheap diagnostic worth standardising

Producing §7.1 takes one hook, two forward passes and no training. We suggest that any neuron-level
routing claim be reported with, per round: targets per source, batch receivers, top-\(q\) incoming share,
self-loop rate, score dispersion, selection-boundary margin, and the two dynamism statistics — batch-wide
destination-set Jaccard and effective receivers — **for a trained arm, an untrained same-configuration
arm, an untrained arm on random inputs, and a perturbed-input arm**. Two lessons from this section are
attached to that recommendation rather than left in the prose. The last arm costs one extra forward pass
and is what located the collapse in the input geometry instead of the mechanism (§7.1(d)); and the
mask must come from the kernel's own `selection()`, because a probe that *re-implements* selection can be
confidently wrong for as long as the code it copies is (the first §7.1 was).

### 7.6 The control arms: does the dynamic part of routing earn its keep?

Everything above establishes that the released router is narrow and partly input-dependent. It does not
establish that the *input-dependence* is what buys the chain gain. Two arms do that, and they are the
reason this section exists before any further mechanism change: if a router whose destination set is
pinned scores the same, then the mechanism is a fixed sparse backbone with learnable gated aggregation,
and "self-routing" would be the wrong headline for it.

Protocol as §5.4/§6.1: `exponents=16` (26 slots), 88 training transitions, 6000 steps, lr
\(3\times10^{-3}\), three seeds (0/1/2), `train_acc` reported per cell so convergence is checkable rather
than assumed, chain8 = 20 self-fed trials, one config field differing per pair, each cell trained in its
own single-threaded process. `tools/compare_algebra_routing.py` writes each cell's accuracy *and* its
routing graph — trained, untrained at the same seed, and the magnitude-erased perturbation — into one
JSON, so no claim about what training did to the topology is stated without its control.

The four arms, and what each one can falsify:

| arm | switch | question it answers |
|---|---|---|
| learned (reference) | `route_topology='learned'` | the published mechanism: destination set from each round's top-\(k\) |
| frozen backbone | `route_topology='frozen'` | does it matter *which* destinations an input picks, or only that a row aggregates a gated subset of others? The set is captured from the untrained score field on the batch mean, then held; the gates keep training. |
| random backbone | `route_topology='random'` | same, with the set drawn from a uniform permutation instead of from initialisation — so a frozen arm that merely reproduces its own hub-collapse cannot pass as "a fixed backbone works" |
| capped learned | `route_inbound_cap=2` | is the narrowness a consequence of destination-side starvation, i.e. does limiting hubs disperse the graph and change accuracy? |

The decision rule stated in advance, so the outcome cannot be dressed up afterwards:

- If **frozen and random both reach the learned arm's chain8 within the seed spread**, the selection is
  not a policy. The architecture is then reported as *a fixed sparse backbone with learnable gated
  weighted-subset aggregation*, and the dynamism work below becomes an optional extension rather than the
  mechanism's claimed contribution.
- If **fixed arms lose by more than the seed spread**, the input-dependence has causal value and the
  complexity of making it dynamic is justified.
- If the **capped arm disperses the graph but does not improve chain8**, then hub concentration is not the
  binding constraint, and interventions aimed at it (§7.4ii–iv) should not be built.

Results, all twelve cells in (every cell reaches `train_acc` = 1.000, so §5.4's convergence precondition
holds and the held-out columns are comparable):

| arm | held-out exponent, per seed → mean | chain8, per seed → mean | trained Jaccard → effective receivers | same-seed untrained Jaccard → receivers |
|---|---|---|---|---|
| learned | 0.912, 0.912, 0.853 → **0.892** | 0.800, 0.500, 0.600 → **0.633** | 0.470 / 0.365 / 0.272 → 7.4, 13.4, 12.8 | 1.000 / 0.904 / 0.773 → 4.00, 4.4, 4.8 |
| frozen | 0.912, 0.824, 0.912 → **0.883** | 0.800, 0.400, 0.600 → **0.600** | 1.000 in every cell → 4.00 | 1.000 → 4.00 |
| random | 0.059, 0.147, 0.118 → **0.108** | 0.000, 0.050, 0.050 → **0.033** | 1.000 → 23.2–24.0 | 1.000 → 23.2–24.0 |
| capped \(k_{\text{in}}=2\) | 0.912, 0.618, 0.853 → **0.794** | 0.800, 0.400, 0.600 → **0.600** | 0.169 / 0.337 / 0.508 → 23.6, 24.1, 14.8 | 1.000 / 0.935 / 0.821 → 4.00, 4.7, 4.7 |

Topology columns are the last routing round, read from each cell's own JSON; the earlier one-seed version of
the capped row (0.169 → 23.6, "accuracy unchanged") is now the seed-0 member of a three-seed row.

Against the rule stated above, the outcome is not any single branch, and saying so is the point:

- **frozen ties learned** — \(\Delta\)held 0.009, \(\Delta\)chain8 0.033, against seed ranges of 0.059 and
  0.300 on the learned side and 0.088 and 0.400 on the frozen side. Destination-set *identity* fixed by
  training is enough; the input-dependence buys nothing measurable here.
- **random collapses** — 0.108 held versus 0.892, far outside any spread. So the first branch of the rule
  ("frozen *and* random both reach learned") does **not** fire: the fixed backbone is not interchangeable
  with any fixed backbone. The network depends on aggregating *those* slots.
- **the capped arm never improves and sometimes costs** — matched seed by seed against `learned`, the cap
  spreads the graph at seeds 0 and 1 (effective receivers 7.4 → 23.6 and 13.4 → 24.1, Jaccard 0.470 → 0.169
  and 0.365 → 0.337) and leaves seed 0's accuracy and chain *digit-identical* (0.912 / 0.800), while seed 1
  loses 0.294 held and 0.100 chain8. At seed 2 the cap does the opposite of what it is for: destination
  sets become less input-dependent (Jaccard 0.272 → 0.508, receivers 12.8 → 14.8) and the cell again scores
  exactly the learned cell (0.853 / 0.600). Mean \(\Delta\)chain8 is \(-0.033\), so branch three fires in
  its first half — bounding fan-in does not buy the chain gain — but the arm is not neutral, which the
  one-seed reading of this row claimed. The cell whose overlap fell most is the one that did not change, and
  the cell that lost accuracy is the one whose overlap barely moved (0.365 → 0.337): hub concentration is not
  the binding constraint, and `route_inbound_cap` is not a fix for it either. §7.4(ii)–(iv) should still not
  be built.

Read together, the three bullets are inconsistent with "the router needs to pick more varied destinations".
They are also not decisive: an accuracy grid retrains around whatever constraint is imposed, so it cannot
separate "the input-dependence carries the computation" from "the selection term does nothing and the
network relearns its neighbours". §7.7 settles that by deleting the edges at inference instead of
retraining around them.


### 7.7 Deleting the selection at inference: the selection is not what answers

`tools/ablate_route_selection.py` leaves the released weights untouched and replaces only the edge set the
kernel honours, then scores. `held` and `chain8` are the §5.3 numbers; `moved` is how many of the 34
held-out exponent predictions differ from the `learned` arm, which is the column that distinguishes "same
accuracy" from "same answers". The two topology columns are measured on the 70 *legal* training
transitions rather than on all 88 as in §7.1, which is why the reference row reads 0.482 / 7.03 instead of
0.427 / 8.19.

The correlational half, `probe_route_topology.py --slot-split`, is what prompted the intervention. Across
the three rounds, **0 of the 34 held-out exponent transitions have their own answer slot among the slots
the router sends to for that transition** — not in round 0, not in round 1, not in round 2. Batch-wide the
arm's graph reaches 6, 9 and 18 of 26 slots, and splitting the fold by whether the answer slot lies in
that union gives 0.857 inside versus 0.950 outside: the transitions whose answer the router never touches
are, if anything, the ones it gets right more often. A split can be misleading, so the arms below cut the
path instead of measuring it.

| arm | held | op | train | chain8 | legality | trained Jaccard | effective receivers | moved / 34 |
|---|---|---|---|---|---|---|---|---|
| `learned` | 0.912 | 0.333 | 1.000 | 0.792 | 1.000 | 0.482 | 7.03 | — |
| `learned/r2` | 0.912 | 0.333 | 1.000 | 0.792 | 1.000 | 0.564 | 6.92 | 0 |
| `learned/r1` | 0.912 | 0.333 | 1.000 | 0.792 | 0.941 | 0.642 | 5.41 | 0 |
| `learned/r0` (no routing block) | 0.824 | 0.333 | 0.971 | 0.667 | 0.912 | — | — | 3 |
| `none` (every edge deleted) | 0.912 | 0.333 | 1.000 | 0.792 | 1.000 | 1.000 | 1.00 | **0** |
| `pinned` (one fixed set, same fan-out) | 0.912 | 0.333 | 1.000 | 0.792 | 1.000 | 1.000 | 4.37 | 0 |
| `shuffle` (each input gets another input's set) | 0.912 | 0.333 | 1.000 | 0.792 | 1.000 | 0.482 | 7.03 | 1 |
| `random` (untrained set) | 0.824 | 0.167 | 0.971 | 0.667 | 0.941 | 1.000 | 23.66 | 4 |
| `dense` (every pair kept) | 0.824 | 0.500 | 0.929 | 0.708 | 0.941 | 1.000 | 26.00 | 6 |

> ⚠️ **Correction to the `shuffle` row (same day as §7.8).** The arm was not shuffling. Its row assignment
> walked a counter advanced by the batch size, and the probe batch is the 70 legal training transitions —
> exactly the length of the captured reference — so a full-batch call landed on a multiple of that length and
> handed every row its own edge set: the arm executed the learned graph, verified row by row (70/70 samples
> returned their own sets in all three rounds). The published row read `train 0.986 / moved 0`; measured with
> the arm repaired it reads `train 1.000 / moved 1`, and its two topology columns had been the learned arm's
> numbers. The tool also shared one counter across its four measurement loops, so the same weights could
> report different cells depending on how many passes ran first; each loop now rewinds, and two consecutive
> runs of the tool produce a byte-identical JSON. `tools/ablate_route_selection.py` carries the fix and
> `tests/test_neuron_routing.py::SelectionAblationArmTests` (5 tests) locks it: a full-batch call must not
> return any row's own set, per-row scoring must keep moving off it, the walk must reproduce after `reset`,
> and a one-row reference must raise instead of echoing.
>
> Two properties of the corrected row matter more than the digits. First, it still matches `learned` on
> `destination_jaccard` / `effective_receivers` / `receivers` **by construction**: those are batch-level
> permutation statistics — a column sum, an average over sample pairs, a share of a batch sum — so re-assigning
> whole sets across rows leaves them invariant. The topology columns are not evidence about pairing and never
> were; only `moved` and the accuracy columns measure that. Second, the one moved answer is wrong → wrong: held
> stays 0.912, so (i) survives intact — deleting every edge still moves nothing at all, and genuine mispairing
> moves one answer out of 34, against 4 for an untrained set and 6 for a dense one.

Five things follow, and the second is the headline of this report.

**(i) Removing the traffic changes no answer at all.** With the edge set forced empty, `incoming` is zero
for every slot, and all 34 held-out predictions are identical to the released arm — same held, same op,
same train, same chain8, zero rows moved. So on this checkpoint the selected edges do not carry the
conclusion. The addressing claim, which is the claim the mechanism was built to make, is not true of the
released model.

**(ii) The routing block still matters — through the rewrite, not the routing.** Skipping the block
entirely (`learned/r0`) costs 0.088 held and 0.125 chain8, and 3 of 34 predictions move. The difference
between `r0` and `none` is the GRU rewrite `route_update`, which fires on every slot whether or not that
slot received anything. The measured signal path confirms it: forcing the edge set empty changes
`route_ctx`'s output by 100% relative RMS (\(\vert\vert routed\vert\vert\) falls from 27.8–36.7 to 0.106)
and changes `hidden` by 51–64% relative RMS — and still changes *no* prediction. A wrong set (`random`)
moves 4 rows and a full set (`dense`) moves 6, so the channel is live: the problem is not that traffic
cannot reach the output, it is that the trained traffic and no traffic are indistinguishable to the head.

**(iii) This explains the §7.6 grid instead of contradicting it.** If the selection is inert, then no
manipulation of *which slots are selected per input* can move the accuracy — which is exactly what the
capped arm showed (Jaccard halved, receivers tripled, accuracy identical). It also bounds what the frozen
arm could ever have shown. The grid's conclusion therefore is not "dynamism is worthless"; it is "the
quantity the grid measures is not sensitive to dynamism in this network". The binding constraint sits
downstream of selection, in how much the chosen traffic is allowed to change the state.

**(iv) The acceptance test that follows.** Any mechanism change aimed at dynamism is to be judged by this
tool, not by held-out accuracy alone: after the change, `none` must be *worse* than `learned`, and `moved`
must be non-zero and larger than the seed spread. Until deleting every edge costs something, the dynamic
part of the architecture is decoration, and a report that leads with "self-routing" while the ablation
shows zero sensitivity would be leading with the wrong noun. The positioning stays where the user's
constraint puts it — the mechanism is the project's core, so the work is to make it load-bearing, not to
relabel it as a fixed backbone — but the target moves from *destination diversity* (already present:
0.272–0.470 against 0.773–1.000 untrained at the same seeds) to *destination influence*.

`docs/measurements/route-selection-ablation-20261213.json` holds this table, per-arm, with each arm's
topology columns; §11 gives the one-line reproduction.

### 7.8 Where the traffic dies: the handoff into the rewrite

§7.7(i) established that the selected edges carry nothing on the released checkpoint. That is an end-to-end
fact, not a mechanism, and the fix depends on where the signal is lost — so `tools/probe_route_rewrite.py`
reads the handoff itself. It hooks `route_send`, `route_score`, `route_ctx` and the write module during one
forward pass over the 88 training transitions, recomputes the GRU's gate fields from the module's own weights
(and proves the reconstruction against the GRU's own output before trusting any derived number), and reports
three quantities per round. `fed` is whatever the write rule actually reads beyond the state: the raw context
for the GRU, `tanh(context)` for the bounded rule defined below.

| round | incoming RMS | state RMS | fed RMS | fed/state | update gates outside (0.02, 0.98) | candidates inside (0.98, 1) | carrier RMS | delivered RMS | **delivery** | cos(Δh, Δh_no-traffic) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 10.69 | 0.712 | 30.73 | 43.2 | 0.515 | 0.421 | 30.74 | 0.3775 | **0.012** | 0.879 |
| 1 | 14.24 | 0.758 | 40.82 | 53.9 | 0.504 | 0.435 | 40.83 | 0.4949 | **0.012** | 0.745 |
| 2 | 12.77 | 0.783 | 35.86 | 45.8 | 0.433 | 0.409 | 35.87 | 0.4427 | **0.012** | 0.648 |

* **delivery** = `RMS(Δstate − Δstate_no-traffic) / RMS(fed − fed_no-traffic)`: how much of the difference the
  traffic makes reaches the state. It is **0.012 in every round** — the rewrite moves the state by ~1% of what
  the selected edges would have moved it.
* **fed/state ≈ 43–54** is why. `incoming` is a sum over up to `symbols` gated sends with no renormalisation, so
  the context arrives two orders of magnitude larger than the state it is concatenated with; half the update
  gates and 41–44% of the candidates sit at their bounds, where a GRUCell is a lookup table rather than a gate.

**Scale is not the whole explanation.** Amplifying `route_ctx`'s output by 5×, 20× and 100× on *untrained*
weights of the same configuration leaves the arm responsive: deleting every edge still moves the answer logits
by 0.41–0.70 relative RMS (`outputs/scan-write-transmission-20261213.py`, six arms × four scales). So the
insensitivity of §7.7 is not forced by the magnitude at initialisation — training walks the block into the
saturated corner, presumably because a per-slot rewrite that ignores its traffic is the cheaper way to fit 88
pairs. That distinction matters for what to fix: a smaller context alone might not be enough, which is why
both switches below are tested rather than assumed.

Two config switches implement §7.4(v), both defaulting to the published path so released checkpoints keep
loading key-for-key:

* **`route_incoming_norm ∈ {none, mean, rms}`** — the aggregate handed to `route_ctx`. `mean` divides each
  destination's sum by its gate mass, `rms` rescales it to unit RMS per slot; `none` is the published
  unnormalised sum. A scale knob only: the tests assert the executed edge set is bit-identical across the three.
* **`route_rewrite ∈ {gru, bounded}`** — how the context writes back. `gru` is the released GRUCell. `bounded`
  writes

  ```
  hidden = hidden + sigmoid(route_accept(hidden)) * tanh(routed)
  ```

  which carries the two properties the GRU path lacks: the injected term is bounded by 1 per channel at any
  context magnitude (tested at 1, 30 and 10⁴), and a zero context is an *exact* no-op — so deleting every edge
  removes the rewrite instead of leaving an equally saturated one behind. The arms use disjoint weights: the
  bounded rule drops `route_update` rather than carrying it dead, so it is 46,922 parameters against the
  published 65,594 and the dense 40,617 — +6,305 (+15.5%) over dense instead of +24,977 (+61.5%).

**What this does not yet claim.** By construction, a bounded arm makes `none` cost the whole block, so passing
§7.7(iv)'s acceptance test that way would be circular. The non-circular requirement is the harder half:
`shuffle` and `pinned` — same number of edges, wrong destinations — must also move predictions. That, plus
whether the fix costs accuracy at the matched recipe, has to be measured on weights trained with the new rule,
and **this report does not have that measurement.** The four-arm grid (§11) was stopped partway: three arms
reached a completed seed-0 cell at 6000 steps, which are saved under `outputs/arms-write-20261213/`
(`normmean-writebounded`, `normmean-writegru`, `normrms-writegru`), but none was probed or ablated, so §7.8
establishes the diagnosis and the two switches, not a validated repair. What is claimed is only what was
actually measured: the released rewrite delivers 1.2% of its selected traffic, `bounded` bounds the per-channel
move and is an exact no-op without traffic at any context scale (§10), and the defaults reproduce the released
checkpoint bit-for-bit. What remains open is whether either switch, once trained, makes the edge set matter —
and a single seed would not settle that even if it were read, because no seed spread exists to compare against.



---

## 8. Limitations

**8.1 Scale.** One task family (exponent laws, 26 symbols, 88 training pairs, ~40–66k parameters). No language modelling, no planner-scale search, no comparison against a tuned non-routing baseline at matched parameters (the +24,977 parameters are *not* compensated by widening `message`/`context` in the reference arm; an equal-parameter control would be the natural next experiment, and the routing arm might lose it).

**8.2 Statistical strength.** Three seeds, 20 chain trials, 34 held-out pairs, 6 unseen-operator pairs (so `op_acc` has a resolution of 1/6). The headline chain8 effect is about three trials wide. We report per-seed values everywhere for exactly this reason.

**8.3 "Generalisation" is not symbolic reasoning.** The held-out fold asks about exponents never used as *operands* whose answer slots were supervised; a continuous 6-wide band reaches ≈0.93 under sufficient training, which excludes neighbour interpolation but does not exclude learning a family of \(e \mapsto e + a\) maps over the coded range. Training on operands 0..11 and querying never-seen larger operands 12..23 gives **0.000** with errors systematically biased downward (−1 to −13): the model collapses toward the trained ceiling. That experiment mixes "unseen operand" with "untrained answer slots"; a follow-up bridge test with answer supervision at 12..15 gives 0.893/0.929 at 6000 steps. Neither result supports unbounded rule induction, and nothing in this report should be read as claiming GLN discovered arithmetic.

**8.4 Legality is external.** Whether a step overflows the domain is decided in Python. The applicability head predicts it perfectly (legality 1.000, or 0.971 on one seed), but the bounds table is not part of the network.

**8.5 Routing is validated at kernel level.** Both released checkpoints were evaluated by calling the kernel directly (`model.gln`). The text-facing entry point (`tools/infer_mixed_logic.py`) and the single-letter clause language do not yet pass through `route_rounds`, so no end-to-end proof-search benefit has been demonstrated. Relatedly, `commit_predicted=True` interacts with `verify_certificate`, which recomputes proofs using the *rule's* consequent; under a committed prediction those two notions of "what was derived" are not yet reconciled and are listed as open in the accompanying report.

**8.6 The main benchmarks have not been re-run with routing.** The repository's deep-chain results (48/128/256 hops) and its 1,136-parameter floor were all trained with `route_rounds = 0`. The safe statement is: **with routing off by default the old path is bit-identical** (18,828-parameter legacy weights still load and reproduce a 24-hop chain, `proved / verified True / reads 51`); the unsafe statement — "routing does not hurt the main line" — has not been measured.

**8.7 What the controls do and do not settle.** The hub of §7.1 is present at initialisation and persists
through training in the released arm. The frozen-topology, random-subset and destination-cap arms (§7.6)
are trained three seeds each, and the inference-time deletion arms (§7.7) run on the released weights.
Together they settle one thing and leave the bigger thing open: the *selection* as trained contributes
nothing detectable to the held-out answers, so nothing in this report justifies the routing claim on
accuracy evidence — and equally, no arm in §7.6 could have detected a dynamism benefit, because the term it
would have to influence is inert. The capped arm adds a caveat rather than a reversal: capping costs 0.294
held-out on one seed and nothing on the other two, which shows the *downstream* computation can depend on
the destination set when training is forced to build around a different one, while §7.7 shows the released
weights do not use the set they built. What remains unmeasured is whether a router whose traffic *does*
reach the head would benefit from being input-dependent; that needs the interventions of §7.4 (leaky mask,
sharpening, `route_recv` de-bias) re-run against §7.7's acceptance test, each with its own grid. They also
say nothing about whether routing helps at matched parameters (8.1).

**8.8 `R` has no theory.** We expose communication depth as a hyperparameter and price it empirically. We offer no expressivity result bounding what a \(K\)-premise chain requires in \(R\) versus \(W\) versus \(S\).

**8.9 Environment-specific engineering facts reported in passing.** Two findings were needed to make the checkpoints trustworthy and are Windows/NTFS specific: (i) a value table stored as a plain attribute silently vanished from `save_pretrained`, so a reloaded model scored against an all-zero table and still reported plausible accuracy — fixed by registering it as a buffer and raising on a missing table; (ii) on this machine, in-process `os.unlink` of a freshly created file can return success while the file persists, so "we deleted the stale weight file" cannot be a safety property — the loader now prefers the newer of `model.safetensors` / `pytorch_model.bin` by mtime and deletion is best-effort. Both are recorded because silent degradation, not crashes, is the failure mode of research code.

**8.10 Published cells are harness-relative.** §6.1a found that ten of §6.1's eighteen re-measured figures
(held-out, chain8, `op_acc`) do not reproduce when
the same recipe is re-run through its own driver under the current code, and the two harnesses disagree by a
chain trial on a cell that both should compute identically. With \(n = 34\) held-out pairs and \(n = 20\)
trials, the resolution of these metrics is 0.029 and 0.050, so any reported difference below about 0.10 is at
the level of the noise this section is about. Two consequences are adopted here: no directional claim in this
report rests on a gap smaller than the seed range, and every number quoted in the README and in
`checkpoints/README.md` now carries the §6.1a values rather than §6.1's. Thread count has been ruled out as the
cause (§6.1a), but a pinned-thread-count, fixed-version re-measurement protocol is still the right engineering
step, and the reproduction section says how to run it.

**8.11 One checkpoint, one seed for the ablation.** §7.7's deletion arms are measured on the released
routing checkpoint, which is seed 0 of §6.1. The control grid shows the accuracy conclusion is not
seed-specific (frozen ties learned at all three seeds), but the zero-sensitivity result itself has not yet
been replicated on the seed 1/2 routing weights or on the capped arm. Both are one command away now that
the tool exists, and the claim should be read as provisional until they are.

---

## 9. Artifacts

| Artifact | Path | Verified content |
|---|---|---|
| Mechanism | `geolognet/mixed_logic.py` | `MixedGLNKernel.forward` routing block; guards in `MixedLogicConfig.__post_init__` |
| Dense reference weights | `checkpoints/algebra-gln-dense/` | 40,617 params; held 0.824, chain8 0.600 |
| Routing weights | `checkpoints/algebra-gln-neuron-routing/` | 65,594 params; held 0.912, chain8 0.800 |
| Release manifest | `docs/measurements/algebra-release-checkpoints-20261213.json` | recipe, environment, per-arm config, deltas |
| Paired grid | `docs/measurements/algebra-routing-compare6k-20261213.json` | 6 cells + summary, three seeds |
| §6.1 re-measurement | `docs/measurements/algebra-routing-recheck-20261213.json` | §6.1a: published vs re-measured per cell, `reproduction` (8 of 18 figures match), `thread_control` (8 threads = 1 thread), `grid_agreement` (driver = grid at all three routing cells) |
| Unconverged grid | `docs/measurements/algebra-routing-compare-20261213.json` | 1500/3500-step cells (see §6.2) |
| Topology probe | `tools/probe_route_topology.py` | hooks `route_score`, then calls `MixedGLNKernel.selection()`; per-round shape, dynamism and perturbation statistics, plus `--slot-split` |
| Addressing split | `docs/measurements/route-slot-split-20261213.json` | §7.7 lead-in: 0 of 34 held-out answers routed into, per-round receiver counts, and the released perturbation |
| Topology, released | `docs/measurements/route-topology-released-20261213.json` | §7.1 rows 1–3, plus the magnitude-erased perturbation |
| Topology, untrained on task inputs | `docs/measurements/route-topology-untrained-20261213.json` | §7.1 rows 4–6, where destination Jaccard is exactly 1.000 |
| Topology, untrained on random inputs | `docs/measurements/route-topology-untrained-random-20261213.json` | §7.1 rows 7–9, the control that moved the cause from mechanism to input geometry |
| Control-arm grid | `docs/measurements/algebra-route-controls-20261213.json` | §7.6: learned / frozen / random / cap-2 × three seeds × 6000 steps, accuracy and per-round topology (trained, same-seed untrained, magnitude-erased) for all 12 cells |
| Selection ablation | `tools/ablate_route_selection.py` | replaces the executed edge set at inference — `none` / `dense` / `pinned` / `shuffle` / `random` / round-count — without touching weights |
| Selection ablation, released | `docs/measurements/route-selection-ablation-20261213.json` | §7.7 table: per-arm accuracy, topology and the count of held-out predictions that moved |
| Rewrite probe | `tools/probe_route_rewrite.py` | §7.8: hooks the routing round and recomputes the write's gate fields — fed/state ratio, saturation, and **delivery** of the traffic into the state; works on both write rules |
| Rewrite, released | `docs/measurements/route-rewrite-released-20261213.json` | §7.8 table: per-round incoming/state/fed RMS, gate and candidate saturation, delivery 0.012, 0 of 88 answers moved by deleting every edge |
| Write-rule scan | `outputs/scan-write-transmission-20261213.py` | §7.8 control: untrained weights with `route_ctx` amplified 1–100× stay responsive, so the collapse is learned rather than forced by scale |
| Control-arm cells | `outputs/route-controls-20261213/` | per-cell JSON and stdout from the same runs, reproducible with §11 |
| Invariant tests | `tests/test_neuron_routing.py` | routing and control-arm invariants (§10) |
| Experiment report | `docs/algebra-gln-numeric-20261213.md` | the full narrative, including the retractions |

Released geometry, read back from the checkpoints rather than from the training command: `symbols=26, gln_width=48, value_channels=24, message_rounds=3, route_rounds=0|3, route_fanout=4, route_width=8, symbol_identity=0, consequent_input=False, commit_predicted=True`. The kernel exposes only `applicable_logits` and `consequent_logits` (`MixedKernelOutput`); selected edges are not returned, which is why §7 requires the hook-based probe.

---

## 10. Validation beyond accuracy

Accuracy is necessary but not sufficient for a routing claim: an implementation can be silent about self-loops, about a degenerate all-to-one destination, or about a parameter that never reached the checkpoint. The invariant suite encodes the mechanism's contract as tests:

| Assertion | Failure it catches |
|---|---|
| `route_rounds = 0` instantiates no routing submodule and keeps `coordinate_width == 4` | old checkpoints silently acquiring new parameters / behaviour drift |
| each source selects exactly `fanout` distinct destinations | degenerate duplicates, k > S |
| self-loop share does not exceed half of selected edges | routing that forwards to itself and does nothing |
| gradients reach `route_score` and `route_send` | top-\(k\) mask starving the selector |
| route 0 and route 3 outputs differ after weight alignment | a no-op "improvement" |
| `route_fanout > symbols` and negative `route_rounds` raise | unvalidated config reaching training |
| `symbol_values` is in `state_dict`; reload reproduces tensors elementwise | the §8.9(i) silent-drop bug |
| missing value table raises instead of returning zeros | scoring against an empty feature block |
| released checkpoint: self-loop share < 0.5 and ≥2 distinct targets per round | routing that collapsed onto itself while still reporting good accuracy (§7.1a) |
| released checkpoint: trained logit dispersion > 5× untrained, larger boundary margin | the §7.1(b) content-dependence claim, and any silent loss of it |
| committed topology JSON equals a fresh probe, on the shape and the dynamism columns | a published table drifting away from the weights that ship — this is what flagged the §7.2 measurement bug |
| `learned` arm gains no `state_dict` keys | a new default silently breaking released checkpoints |
| `route_incoming_norm`/`route_rewrite` default to `none`/`gru`, allocate no extra weights, and the bounded arm allocates no GRUCell | a published checkpoint failing to load, or dead weights inflating an arm's parameter count |
| `route_incoming_norm ∈ {mean, rms}` leaves the executed edge set bit-identical and bounds an overloaded context | a "scale" knob that quietly changed which destinations the router picks |
| bounded write: injected term ≤ 1 per channel at context scale 1 / 30 / 10⁴, and a zero context reproduces the state exactly | a rewrite that no edge-deletion ablation can detect (§7.7(iv)) |
| invalid `route_incoming_norm`/`route_rewrite`, and either set with `route_rounds = 0`, raise | an inert or misspelled switch reaching training |
| bounded arm round-trips through `save_pretrained`/`from_pretrained` with identical logits | a new submodule dropped on save |
| `route_topology='random'` reaches all `symbols` receivers and gives score-independent sets | a "fixed subset" control that quietly kept learning its destinations |
| `route_topology='frozen'` pins the batch-mean top-\(k\) of the untrained pass and never re-selects | a frozen arm that re-freezes, i.e. an untested mechanism |
| probe Jaccard is exactly 1.0 for both fixed-set arms | a dynamism metric that fails to see a fixed graph |
| fixed-set arms still pass gradient to `route_score` / `route_send` | a control arm that cannot train its gates and so "loses" for the wrong reason |
| `route_inbound_cap=1/2` bounds each destination's in-degree and only prunes offered edges | a capacity term that invents edges, or that never binds and is reported as a result |
| `route_inbound_cap = symbols` reproduces the uncapped output bit-for-bit | an off-state that is not actually off |
| a frozen checkpoint round-trips with its pinned mask | topology living only in memory, so a reloaded model routes differently |

The three `ReleasedTopologyClaims` assertions run against the shipped weights, so §7 is re-verified on every CI
run rather than at the time of writing. Full suite: **448 tests, 0 failures, 0 errors** (1 skip with the optional weight format installed, 3 without it; 47 of them
in `tests/test_neuron_routing.py`, of which 5 are `SelectionAblationArmTests` — see the correction under §7.7,
which the arm bug made necessary — and 9 are `CheckpointOverrideTests`, which fix what a checkpoint load may
change: §3.2's "communication depth is its own knob" is now executable, since a `learned` kernel walked from 3
to 6 rounds reuses all 66,301 parameters unchanged), plus `tools/check_static` → clean on the
changed files and `tools/check_library_contract` → consistent. The contract checker *executes* the code
snippets in the README and loads the released checkpoints, which is what caught a documentation error in
this project's own figures (a probe configuration of 30/25 written where the released model is 26/24).


---

## 11. Reproduction

```bash
git clone https://github.com/kevion2026/GeoLogNet.git && cd GeoLogNet/dist-geolognet
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
pip install -e .

# 1. Rebuild both released checkpoints and re-evaluate them (CPU, minutes)
PYTHONPATH=. python tools/train_algebra_release.py

# 2. Re-run the three-seed paired grid of §6.1. Do this before quoting §6.1: as of 2026-12-13 six of its
#    eighteen figures do not reproduce under the committed code (§6.1a), and the published seed-1 row is one
#    of them. This command's `learned/cap0` cells equal the original driver's own cells at all three seeds,
#    so either tool can be used; thread count makes no difference (1 vs 8 threads, §6.1a).
PYTHONPATH=. python tools/compare_algebra_routing.py --exponents 16 --steps 6000 --seeds 0,1,2 \
    --json docs/measurements/algebra-routing-compare6k-20261213.json

# 3. Re-run the §6.2 negative result (deliberately unconverged budget)
PYTHONPATH=. python tools/compare_algebra_routing.py --exponents 20 --steps 1500,3500 --seeds 0,1,2 \
    --json docs/measurements/algebra-routing-compare-20261213.json

# 3b. Re-run the §7.6 control arms: does the destination *set* matter, and does a cap disperse it
PYTHONPATH=. python tools/compare_algebra_routing.py --exponents 16 --steps 6000 --seeds 0,1,2 \
    --route-rounds 3 --variants learned,frozen,random \
    --json docs/measurements/algebra-route-controls-fixed-20261213.json
PYTHONPATH=. python tools/compare_algebra_routing.py --exponents 16 --steps 6000 --seeds 0,1,2 \
    --route-rounds 3 --variants learned --inbound-caps 2 \
    --json docs/measurements/algebra-route-controls-cap2-20261213.json
# (the two files' cells are concatenated into algebra-route-controls-20261213.json, the artifact §7.6
#  and §9 cite; they are separate commands only so the twelve trains can run in parallel)

# 4. Mechanism invariants and the whole suite
PYTHONPATH=. python -m unittest tests.test_neuron_routing
PYTHONPATH=. python -m unittest discover -s tests -t .

# 5. Load a released checkpoint and ask for a conclusion (no training)
PYTHONPATH=. python - <<'PY'
from geolognet.mixed_logic import MixedProofReasoner
m = MixedProofReasoner.from_pretrained('checkpoints/algebra-gln-neuron-routing')
print(m.config.route_rounds, m.config.symbols, m.config.value_channels,
      bool(m.symbol_values.abs().sum()))          # 3 26 24 True
PY
```

The §7 topology table is one command per arm, no training involved:

```bash
# trained (released) weights, on the transitions it was trained on, with the value-blanking test
PYTHONPATH=. python tools/probe_route_topology.py --perturb \
    --json docs/measurements/route-topology-released-20261213.json

# control 1: same configuration, freshly initialised weights, same inputs
PYTHONPATH=. python tools/probe_route_topology.py --untrained --perturb \
    --json docs/measurements/route-topology-untrained-20261213.json

# control 2: same configuration, freshly initialised weights, uncorrelated random states
PYTHONPATH=. python tools/probe_route_topology.py --untrained --random-inputs \
    --json docs/measurements/route-topology-untrained-random-20261213.json

# control 3: a fixed destination set — no separate checkpoint is released for the arms; each grid cell
# stores its own trained graph, its same-seed untrained graph and its perturbation read under
# `topology` / `topology_untrained` / `perturbation`, which is what §7.6's tables are built from

# §7.7: does the executed edge set carry the answer? One forward pass per arm, weights untouched
PYTHONPATH=. python tools/ablate_route_selection.py \
    --json docs/measurements/route-selection-ablation-20261213.json

# §7.8: where is the traffic lost? Reads fed/state, gate saturation and delivery, one pass per round.
# Point --checkpoint at any routing arm, including the bounded ones saved by --save-arms below.
PYTHONPATH=. python tools/probe_route_rewrite.py \
    --json docs/measurements/route-rewrite-released-20261213.json

# §7.8's control: the same three quantities on untrained weights with route_ctx amplified 1-100x
PYTHONPATH=. python outputs/scan-write-transmission-20261213.py

# The trained-arm check §7.8 leaves open: four write-rule arms, three seeds each. Stopped after the seed-0
# cells of three arms, so `--save-arms` holds checkpoints but no arm has been probed or ablated (§7.8, last
# paragraph). Checkpoints save per cell, so a re-run can fill only the missing seeds.
for spec in none:bounded mean:bounded mean:gru rms:gru; do set -- ${spec//:/ }
PYTHONPATH=. OMP_NUM_THREADS=1 python tools/compare_algebra_routing.py --exponents 16 --steps 6000 \
    --seeds 0,1,2 --route-rounds 3 --incoming-norms "$1" --rewrites "$2" \
    --save-arms outputs/arms-write-20261213 --json "outputs/write-$1-$2-20261213.json"
done
# then, on any saved arm: same ablation as §7.7, and the delivery read of §7.8
PYTHONPATH=. python tools/ablate_route_selection.py --checkpoint \
    outputs/arms-write-20261213/route3-learned-cap0-normmean-writebounded-seed0-steps6000 \
    --json outputs/ablation-write-bounded-seed0-20261213.json

# §7.1's addressing diagnostic, reported alongside: split the held-out fold by whether the answer slot
# is one the router sends into, per round, and whether it is in the arm's graph at all
PYTHONPATH=. python tools/probe_route_topology.py --slot-split
```

`tools/probe_route_topology.py` attaches one forward hook to `route_score` (called once per round, in
order), then obtains the edge sets by calling `MixedGLNKernel.selection()` on the captured logits — the
same function `forward` uses, so the reported graph is the executed graph rather than a re-derivation
that can drift from it. Per round it reports targets per sample, batch receivers, top-\(q\) incoming
share, self-loop share, per-sample destination-set Jaccard, effective receiver count
(exp.\(H\) over the batch in-degree distribution), score dispersion and the selection-boundary margin.
`--perturb` zeroes the magnitude block of every row, re-routes, and differences the destination sets.

Historical note on this tool, because it is the reason the dynamism columns exist: the first version
paired captures by call index assuming `route_score` fired first in each round, and read the routing
matrix out of the `route_send` tensor instead. Every receiver figure in §7.1 was therefore a channel
count (see the retraction in §7.2). The regression assertion that compares the committed JSON against a
fresh probe is what exposed it; the tool now shares `selection()` with the kernel so that class of
error cannot recur silently.

---

## 12. Related work, positioned rather than surveyed

**Attention and its sparsification.** Self-attention computes dense normalised pairwise mixtures [11]; sparse and block variants reduce the number of pairs while keeping the query–key-plus-softmax form [12, 13]. Our mechanism keeps the pair count quadratic in training and changes the *form*: no bilinear score, no normalisation, hard per-source selection (§4 P1–P3). Multi-head latent attention compresses the key/value volume [14]; we compress in a different direction — the payload per edge is 8 of 48 dimensions, and the compression is applied to the message, not to the index.

**Sparse and conditional computation.** Sparsely-gated MoE [3] and Switch-style top-1 routing [4] route tokens to expert modules, with load-balancing auxiliary losses, capacity factors and explicit token dropping as first-class machinery. GShard [5] and DeepSeek-MoE [6] scale that recipe. Our setting inverts the economics: the compute per unit is identical for all slots, so there is no cost saving to protect and no balancing loss needed for throughput; the constraint we hit is *representation* (untrained destinations, §7.2) rather than load skew. Hard top-\(k\) without a relaxation is the family of techniques explored by the Gumbel and straight-through literature [7, 8, 9]; we deliberately take the naive branch and measure its consequence.

**Memory-augmented and program-structured networks.** NTM read/write heads over an external memory [1], end-to-end memory networks with supervised supporting-memory labels [2] and M-Net's visual scratchpad [15] all move information between a recurrent controller and addressable storage. The distinguishing feature of ours is that the "memory" is the knowledge set itself, one recurrent slot per item, and the addressing decision is made *by the items*.

**Neuro-symbolic execution.** The deeper lineage of neural networks performing bounded symbolic or arithmetic operations, and the "Chain-of-Thought is theoretically optimal" line of analysis [17], motivate treating the number of sequential communication steps as a first-class resource; §3.2 instantiates that for a slot-level message path rather than for token-level decoding.

**Learning to reason over premises.** Earlier work in this repository established the fixed-pooling kernel and the address-selection retrieval policy; the present mechanism is an addition to the former and orthogonal to the latter.

---

## References

1. Graves, A., Wayne, G., Reynolds, M., et al. *Hybrid computing using a neural network with dynamic external memory.* Nature 538, 471–476 (2016).
2. Sukhbaatar, S., Szlam, A., Weston, J., Fergus, R. *End-To-End Memory Networks.* NeurIPS (2015).
3. Shazeer, N., Mirhoseini, A., Maziarz, K., et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.* ICLR (2017). arXiv:1701.06538.
4. Fedus, W., Zoph, B., Shazeer, N. *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.* JMLR (2022). arXiv:2101.03961.
5. Lepikhin, D., Lee, H., Xu, Y., et al. *GShard.* ICLR (2021). arXiv:2006.16668.
6. Dai, D., Deng, C., Zhao, C., et al. *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models.* ACL (2024). arXiv:2401.06066.
7. Jang, E., Gu, S., Poole, B. *Categorical Reparameterization with Gumbel-Softmax.* ICLR (2017). arXiv:1611.07525.
8. Maddison, C. J., Mnih, A., Teh, Y. W. *The Concrete Distribution.* ICLR (2017). arXiv:1611.00712.
9. Bengio, Y., Léo, J. N., Alain, G. *Estimating or Propagating Gradients Through Stochastic Neurons.* arXiv:1308.3432 (2013).
10. Cho, K., van Merriënboer, B., Gulcehre, C., et al. *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP (2014). arXiv:1406.1078.
11. Vaswani, A., Shazeer, N., Parmar, N., et al. *Attention Is All You Need.* NeurIPS (2017). arXiv:1706.03762.
12. Child, R., Gray, S., Radford, A., Sutskever, I. *Generative Modeling with Sparse Transformers.* arXiv:1904.10509 (2019).
13. Beltagy, I., Peters, M. E., Cohan, A. *Longformer.* arXiv:2004.05150 (2020).
14. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* arXiv:2405.04435 (2024).
15. Santoro, A., rapaport, D. (D.), Kossen, J., et al. *M-Net: A Visual Memory for Complex Reasoning.* NeurIPS (2019). arXiv:1907.03998.
16. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. *Graph Attention Networks.* ICLR (2018). arXiv:1710.10903.
17. Li, Z., Liu, H., Zhang, Q., et al. *Chain of Thought Empowers Transformers to Solve Inherently Serial Problems.* ICLR (2024). arXiv:2402.12875.

Reference hygiene note: [16] is cited as the closest formal relative — a learned, non-normalised score over pairs — and the contrast we draw is granularity (nodes deciding their own neighbourhoods) plus the absence of any softmax over destinations. [1] and [2] are cited for addressable-memory lineage, not for equivalence.

---

## Appendix A — Hyperparameters

| Field | Released value | Meaning |
|---|---|---|
| `symbols` | 26 | slots: 16 exponents + 9 operators + 1 discard |
| `gln_width` | 48 | per-slot hidden width \(W\) |
| `message_rounds` | 3 | \(R_m\), refreshes against the global summary |
| `route_rounds` | 0 / 3 | \(R\), communication depth |
| `route_width` | 8 | \(d\), payload per edge |
| `route_fanout` | 4 | \(k\), outgoing edges per source per round |
| `value_channels` | 24 | 16 state thermometer + 5 magnitude + 3 kind bits |
| `symbol_identity` | 0 | no free learned identity (the lookup-table trap) |
| `consequent_input` | False | answer absent from input |
| `commit_predicted` | True | executor commits the network's own symbol |
| `router_width` / `heads` / `layers` | 8 / 2 / 1 | retrieval-side Transformer, not this path |
| `max_reads` / `max_rounds` / `max_stack` | 64 / 128 / 32 | executor budgets |
| optimizer | Adam, lr \(3\cdot10^{-3}\), clip 1.0 | trained on `model.gln` only |
| loss | \(0.5\,\text{BCE}_{\text{applicable}} + \text{CE}_{\text{consequent}}\) | CE over legal pairs |
| steps | 6000 | chosen so every arm has `train_acc = 1.000` |
| trials / chain length | 20 / 8 | self-composed, no teacher forcing |

## Appendix B — The routing block, verbatim from the implementation

```python
# MixedGLNKernel.forward — the only place the router touches the state
if self.route_score is not None:
    slots = self.config.symbols
    freezing = (self.route_mask is not None
                and int(self.route_mask_ready.item()) == 0)
    for step in range(self.config.route_rounds):
        send = self.route_send(hidden)          # what each neuron offers
        recv = self.route_recv(hidden)          # what each neuron accepts
        pair = torch.cat((send[:, :, None, :].expand(-1, -1, slots, -1),
                         recv[:, None, :, :].expand(-1, slots, -1, -1)), -1)
        logits = self.route_score(pair).squeeze(-1)      # [batch, source, destination]
        keep = self.selection(logits, step)              # hard set, never renormalised
        gates = torch.sigmoid(logits) * keep
        incoming = (gates.unsqueeze(-1) * send[:, :, None, :]).sum(1)   # per destination
        routed = self.route_ctx(torch.cat((incoming, metadata[:, None]
            .expand(-1, slots, -1)), -1))
        hidden = self.route_update(torch.cat((hidden, routed), -1).flatten(0, 1),
            hidden.flatten(0, 1)).reshape_as(hidden)
    if freezing:
        self.route_mask_ready.fill_(1)          # topology captured, now held constant
```

```python
# MixedGLNKernel.selection — the single source of truth for the edge set, called by forward and by
# tools/probe_route_topology.py alike. The fixed-set arms are elided to the published `learned` branch.
def selection(self, logits, step=0):
    fanout = min(self.config.route_fanout, logits.shape[-1])
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep.scatter_(-1, logits.topk(fanout, -1).indices, True)      # hard top-k per source
    cap = self.config.route_inbound_cap
    if cap:                                                        # destination-side limit (§7.4i)
        ranked = logits.masked_fill(~keep, float('-inf'))
        chosen = torch.zeros_like(keep)
        chosen.scatter_(-1, ranked.transpose(-1, -2).topk(min(cap, keep.shape[-2]), -1).indices,
                        True)
        keep = keep & chosen.transpose(-1, -2)                     # may prune, never invent
    return keep
```

Reading notes for §3 and §7.2: `sum(1)` is over the **source** axis, so `incoming[b, j]` aggregates everything that chose destination \(j\) — the target axis is the remaining one. `pair` is ordered, which is why the score is a directed edge rather than a similarity. `gates = sigmoid(logits) * keep` is where the destination-side gradient starvation of §7.2 originates: an edge excluded from `keep` contributes an exact zero, so nothing about that input can reopen it. The `frozen` and `random` arms change only how `keep` is produced — gate, payload and update path untouched — which is why they control the destination *set* rather than the mechanism, and why a match with the learned arm is a statement about routing being a backbone rather than a policy.


---

## Appendix C — Reporting standard applied to this document

The repository's contributing guide states six rules; the relevant ones for a paper are these, and this document is written to satisfy them:

1. Multiple seeds or the number is labelled single-seed (§6.1 vs §6.3).
2. Arms must be paired: same seed, same steps, one config field differing (§5.4).
3. Both arms must be converged before an architecture comparison is made (§6.2a).
4. A change smaller than the seed range is reported as a tie, not as a win (§6.1).
5. Cost is reported alongside accuracy (§6.5, §3.4).
6. A withdrawn conclusion stays in the record, marked withdrawn, rather than being deleted (§6.2b).
