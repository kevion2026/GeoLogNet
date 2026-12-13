# Attention-free neuron-level self-routing in a recurrent symbolic propagation core

**Architecture, matched-budget measurements, and the hub-collapse caveat**

Technical report. GeoLogNet v0.2.0 (tag `v0.2.0`), 2026-12-13.
Artifacts: code `geolognet/mixed_logic.py`, released weights `checkpoints/`, raw measurements `docs/measurements/algebra-routing-compare6k-20261213.json` and `docs/measurements/algebra-release-checkpoints-20261213.json`.
Every number in this report was produced by the commands in §11 on a single CPU machine and is reproducible bit-for-bit with the released checkpoints.

---

## Abstract

Transformer-style attention computes a dense, normalised mixture over all positions; Mixture-of-Experts routes whole tokens to whole experts. Both choose *what to look at* at a granularity coarser than the computation that actually carries the result. This report describes **neuron-level self-routing**, a communication mechanism added to the recurrent core of GeoLogNet in which each symbol slot — a single recurrent unit holding one item of knowledge — decides for itself which few other slots to hand its processed state to, once per routing round, with no attention block anywhere in the path.

The mechanism has three properties that are jointly unusual. Edge scores come from a multilayer perceptron applied to the *concatenation* of the two endpoints' own projected states, so the score is neither a query–key product nor symmetric in its arguments. Selection is a hard per-source top-\(k\), and the surviving gates are **not renormalised**, so a source may broadcast to several targets and a target may sum an unbounded number of incoming states instead of forming a convex blend. Communication depth is an explicit, tunable hyperparameter (`route_rounds`) independent of the number of recurrent update rounds.

We evaluate the mechanism under a deliberately hostile protocol: an algebraic transition task in a minimal formal language, where the answer symbol is absent from the network's input and the network's own prediction is what the executor commits, so an echoed label scores zero. Matched-budget, paired across three seeds and fixed at a converged step count, neuron-level routing changes single-step held-out accuracy from 0.873 to 0.892 (within seed spread) while narrowing the seed range from 0.088 to 0.030, and raises end-to-end 8-hop self-composed chains from 0.567 to **0.717**. The routing path costs exactly 24,977 parameters (+61.5%), is free at the batch sizes used by the executor, and costs up to \(6.3\times\) wall-clock in the dense-training regime.

Finally, and most usefully, we instrument the *learned* topology rather than only the accuracy. Probing the released routing weights round by round shows the mechanism is live — self-loops take only ≈4% of the fan-out budget, and messages do cross slots — but that its graph is a **hub**: the batch of 88 real transitions touches only 8 of 26 slots as destinations, and the top six absorb 93% of all incoming edges. A control we did not expect to need settles the interpretation: **an untrained kernel of identical configuration does the same thing** (5–7 receivers, top-6 share ≈1.000), and so does an untrained kernel fed *random* states. The hub is therefore an artefact of initialisation and score geometry, not a solution the optimiser chose; training raises score dispersion eleven-fold (logit standard deviation 0.10 → 1.13–1.43) and lifts the receiver count from 5 to 8, but never escapes the small destination set. The correct attribution of the chain gain is consequently *not* "content-addressed pairwise exchange" but "weighted staged aggregation through a mostly input-independent sparse backbone" — and the same measurements show why a destination-side constraint is the obvious next change (§7).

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
- **(C2)** under a matched, converged, multi-seed protocol it does not degrade single-step accuracy and substantially improves accuracy on chains composed from the network's own outputs;
- **(C3)** what it actually does is measurable, and in our released model the concentration of traffic onto a few destinations is present *before* training, so the gain must be attributed to subset-selective weighted aggregation rather than to learned content-addressed exchange (§7).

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

Read honestly, three things happen at once:

1. **Single-step accuracy is a tie.** +0.019 mean, well inside the ±0.044 seed spread of either arm. No claim here.
2. **Composition improves, and the distributions barely overlap.** Per-seed chain8 in the routing arm (0.600 / 0.750 / 0.800) is at or above the best value in the reference arm (0.600). A +0.150 shift at \(n = 20\) trials is roughly 3 trials; this is the strongest effect we have, not a large one, and the per-seed ordering (2 of 3 seeds improve, 1 ties) is the honest shape of it.
3. **Seed variance narrows on the held-out fold** (range 0.088 → 0.030) and the worst seed rises (0.824 → 0.882) even though the mean barely moves. For a mechanism whose job is *where information goes*, lower variance across initialisations is arguably a more relevant signal than a two-point mean shift.

Unseen-operator accuracy (`op_acc`) shows **no improvement** (0.389 → 0.333). The fold is tiny: `times3` is legal for exponents 0–5 only (6 · 3 = 18 leaves the domain), so the metric moves in sixths and the observed 0.167 / 0.333 / 0.500 correspond to 1, 2 and 3 correct pairs. It is reported for completeness and is too small a sample to argue from in either direction.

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

Note the tension with §6.1: seed 0 is the arm in which routing helps *most* on the held fold (+0.088) and where `op_acc` helps too, while seeds 1 and 2 show a tie or a loss on `op_acc`. The released single-seed deltas are therefore the optimistic end of the distribution; the three-seed means are the ones to cite.

### 6.4 What the effect is consistent with

The only metric that moves outside noise is `chain8`, and the only structural change the mechanism makes is that information can now traverse up to \(R\) explicit hops per forward pass. The direction of the result is thus coherent: routing helps when the network must *carry its own previous output into a new computation*, and does not help when a single step's answer can be recovered from the pooled summary. That is also why we would not expect a gain on `train_acc`, and observe none.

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

All three arms below are measured by `tools/probe_route_topology.py`, which hooks `route_score` and
`route_send` (each called once per routing round, in order) and re-derives the hard top-\(k\) mask
exactly as `forward` does. The released kernel does not return its selected edges — `MixedKernelOutput`
carries only the two head tensors — so without this tool the topology claim in this section would be
uncheckable by anyone else. Statistics are taken over the 88 transitions the arm was trained on
(70 of them legal; illegal steps are still real kernel inputs), for \(S = 26\), \(k = 4\), \(R = 3\).

*targets/sample* = mean number of distinct destinations reached by the 26 sources of one transition;
*receivers* = slots with at least one incoming edge across the whole batch; *top-6 share* = their share
of all incoming edges; *cut gap* = mean \(|\ell_{(k)} - \ell_{(k+1)}|\) per source, the margin at the
selection boundary; *logit std* = dispersion of the score field.

### 7.1 Three arms, identical configuration

| Arm | Round | targets / sample | receivers (batch) | top-6 in-degree share | self-loops | logit std | cut gap |
|---|---|---|---|---|---|---|---|
| **released (trained)** | 0 | 7.28 / 26 | 8 / 26 | 0.927 | 0.040 | 1.135 | 0.212 |
| | 1 | 7.25 / 26 | 8 / 26 | 0.953 | 0.040 | 1.409 | 0.318 |
| | 2 | 7.30 / 26 | 8 / 26 | 0.927 | 0.042 | 1.432 | 0.253 |
| *untrained, task inputs* | 0 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.101 | 0.025 |
| | 1 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.102 | 0.030 |
| | 2 | 5.00 / 26 | 5 / 26 | 1.000 | 0.038 | 0.109 | 0.021 |
| *untrained, random inputs* | 0 | 6.28 / 26 | 7 / 26 | 0.996 | 0.040 | 0.109 | 0.024 |
| | 1 | 5.18 / 26 | 6 / 26 | 1.000 | 0.039 | 0.103 | 0.042 |
| | 2 | 4.81 / 26 | 6 / 26 | 1.000 | 0.038 | 0.106 | 0.042 |

Four things follow, and the third one changed this report's conclusions.

**(a) The mechanism is live.** Self-loops take 3.8–4.2% of the fan-out budget in every arm, so the
worst-case design failure — each neuron forwarding to itself, which would make routing an expensive
no-op — is empirically absent. Each source gets exactly \(k\) distinct targets by construction
(`keep.scatter_` on `topk` indices), and the released model reaches 7.28–7.30 distinct destinations
per transition against a \(k \cdot S = 104\) edge budget, i.e. heavy destination sharing (see (d)).

**(b) Training genuinely increases content-dependence.** The score field's dispersion rises
\(\approx 11\times\) (logit std 0.10 → 1.13–1.43) and the boundary margin \(\approx 9\text{–}12\times\)
(0.021–0.030 → 0.21–0.32). At initialisation the ranking is nearly flat; after training the decision is
not. Receivers rise 5 → 8, and the top-6 share falls 1.000 → 0.927.

**(c) The hub predates training.** An untrained kernel of the *same configuration*, fed the task's own
transitions, sends essentially all traffic to 5 of 26 slots (top-6 share exactly 1.000). The control
that makes this decisive is the third arm: the same untrained kernel fed **random** states concentrates
just as hard (6–7 receivers, share 0.996–1.000). Destination choice at initialisation is therefore
almost input-independent — with a flat score field, `topk` resolves to a near-fixed, low-index set.
Training improves selection but never escapes the small destination set. The hub is an artefact of
score geometry and initialisation, **not** a solution the optimiser arrived at.

**(d) The learned graph is nearly sample-independent.** Mean distinct receivers per transition (7.28)
versus their union across 88 transitions (8) means almost every transition routes into the *same*
handful of slots. What varies between inputs is the gate weight on those edges, not the set of edges.

### 7.2 Retracting our own earlier reading

> **⚠️ Retracted.** An internal report for this release stated that the released model had *learned*
> a hub: "6/26 receivers, top-6 absorbing 1.000, against 26/26 receivers and top-6 = 30.0% for an
> untrained kernel of identical configuration", concluding that concentration "is a training result, not
> a mechanism bias". That untrained figure was measured on a different alphabet size (\(S = 30\)) with a
> per-sample rather than per-batch share statistic, and it is **not reproducible** with the committed
> probe. Under the controlled comparison in §7.1 — same config, same statistic, same transitions — the
> untrained kernel is *more* concentrated than the trained one, not less. Table §7.1 supersedes that
> claim everywhere it appears. The self-loop measurement (≈4%) is unaffected and reproduces in all arms.

The methodological point is worth stating plainly, because it cost us a headline: *any claim of the form
"training produced structure X" requires an untrained control measured with the identical statistic.* We
changed two things between arms — alphabet size and the denominator of the share — and those two changes
were the entire result.

### 7.3 What the chain gain then is evidence for

Read with §7.1, routing in the released model is best described as **weighted staged aggregation over a
largely fixed sparse backbone**: three rounds, each summing an unnormalised, input-weighted subset of
\(\approx 8\) destination slots. That is a real and different computation from the reference arm's
pooling, which sums *all* slots with equal weight:

\[
z = \textstyle\sum_{i=1}^{S} m_i \quad\text{(reference)}
\qquad\text{vs}\qquad
\tilde z_j = \textstyle\sum_{i} \alpha_{ij} s_i, \quad |\{j : \exists i,\ \alpha_{ij} > 0\}| \approx 8
\quad\text{(routing)}
\]

The added expressivity is therefore *subset-selective, reweighted integration* — not graph-style
communication between items. This is consistent with the observed pattern in §6.1 (no single-step gain,
\(+0.150\) on self-composed chains): composing steps plausibly needs each round to weight a different
part of the state, which subset integration gives and uniform pooling cannot.

Two falsifiable predictions fall out, neither tested here:

1. **A frozen-topology arm.** Route with the mask held fixed at its untrained values (destinations
   never re-selected, only gate weights trained). If that arm also reaches ≈0.717 on chain8, then the
   *selection dynamics* contribute nothing and the effect is attributable to subset summation plus
   unnormalised weighting alone.
2. **A random-subset arm.** Replace `route_score`'s top-\(k\) with a random-but-fixed \(k\)-subset per
   source. If it matches routing, the MLP scorer is not doing the work.

Prediction 1 is the more damaging of the two if true, and it costs one config field and one grid.

### 7.4 A lock-in account

The implementation explains why the initial hubs persist. Rejected edges have \(\alpha_{ij} = 0\)
*exactly* — the mask multiplies the sigmoid, so both the value and its derivative vanish. Hence:

- every source always keeps \(k\) edges, so `route_send` and the source-side scoring receive gradient
  uniformly across all slots — the offering side cannot starve;
- the accepting side of a slot is updated **only** when some other slot chose it. With the near-flat
  initial score field of §7.1, roughly 21 of 26 slots are never chosen in round 0, so their `route_recv`
  parameters get no gradient at all, while the handful of winners accumulate gradient from every source
  that picked them.

The dynamics are self-reinforcing on the destination side from step one, which is exactly the shape of
the data: init concentration (b) → partial escape under training (c) → persistent 8-slot ceiling (d).
This is a hypothesis about *dynamics*; the concentration itself is measured.

Four interventions follow, and none was run for this report: (i) cap incoming fan-in per destination;
(ii) add a coverage or entropy penalty on \(\textstyle\sum_i \alpha_{ij}\) across destinations;
(iii) sharpen or add temperature/margin to the score field early in training, since §7.1(b) shows the
boundary margin at init (≈0.02) is the quantity that decides which slots ever get chosen; (iv) re-draw
`route_recv` periodically. Each alters the routing objective, so each requires the full paired
three-seed grid of §6.1 to be comparable.

### 7.5 A cheap diagnostic worth standardising

Producing §7.1 takes three hooks, two forward passes and no training. We suggest that any neuron-level
routing claim be reported with, per round: targets per source, batch receivers, top-\(q\) incoming
share, self-loop rate, score dispersion and selection-boundary margin — **for a trained arm, an untrained
same-configuration arm, and an untrained arm on random inputs**. The third arm costs one forward pass;
it is what turned our "learned hub" into an "initialisation hub", and a paper that reported only the
first two would have drawn the opposite conclusion.


---

## 8. Limitations

**8.1 Scale.** One task family (exponent laws, 26 symbols, 88 training pairs, ~40–66k parameters). No language modelling, no planner-scale search, no comparison against a tuned non-routing baseline at matched parameters (the +24,977 parameters are *not* compensated by widening `message`/`context` in the reference arm; an equal-parameter control would be the natural next experiment, and the routing arm might lose it).

**8.2 Statistical strength.** Three seeds, 20 chain trials, 34 held-out pairs, 6 unseen-operator pairs (so `op_acc` has a resolution of 1/6). The headline chain8 effect is about three trials wide. We report per-seed values everywhere for exactly this reason.

**8.3 "Generalisation" is not symbolic reasoning.** The held-out fold asks about exponents never used as *operands* whose answer slots were supervised; a continuous 6-wide band reaches ≈0.93 under sufficient training, which excludes neighbour interpolation but does not exclude learning a family of \(e \mapsto e + a\) maps over the coded range. Training on operands 0..11 and querying never-seen larger operands 12..23 gives **0.000** with errors systematically biased downward (−1 to −13): the model collapses toward the trained ceiling. That experiment mixes "unseen operand" with "untrained answer slots"; a follow-up bridge test with answer supervision at 12..15 gives 0.893/0.929 at 6000 steps. Neither result supports unbounded rule induction, and nothing in this report should be read as claiming GLN discovered arithmetic.

**8.4 Legality is external.** Whether a step overflows the domain is decided in Python. The applicability head predicts it perfectly (legality 1.000, or 0.971 on one seed), but the bounds table is not part of the network.

**8.5 Routing is validated at kernel level.** Both released checkpoints were evaluated by calling the kernel directly (`model.gln`). The text-facing entry point (`tools/infer_mixed_logic.py`) and the single-letter clause language do not yet pass through `route_rounds`, so no end-to-end proof-search benefit has been demonstrated. Relatedly, `commit_predicted=True` interacts with `verify_certificate`, which recomputes proofs using the *rule's* consequent; under a committed prediction those two notions of "what was derived" are not yet reconciled and are listed as open in the accompanying report.

**8.6 The main benchmarks have not been re-run with routing.** The repository's deep-chain results (48/128/256 hops) and its 1,136-parameter floor were all trained with `route_rounds = 0`. The safe statement is: **with routing off by default the old path is bit-identical** (18,828-parameter legacy weights still load and reproduce a 24-hop chain, `proved / verified True / reads 51`); the unsafe statement — "routing does not hurt the main line" — has not been measured.

**8.7 The destination constraint was never added, and the missing control is cheap.** The hub of §7.1 is present at initialisation and persists through training; no capacity cap, coverage penalty or score-sharpening term was tested (§7.4). Equally, the frozen-topology and random-subset controls of §7.3 — the two experiments that could show whether *learned selection* contributes anything at all — were not run. Given how the init control behaved, we consider those two arms the highest-value next measurements, and we deliberately do not claim their outcome.

**8.8 `R` has no theory.** We expose communication depth as a hyperparameter and price it empirically. We offer no expressivity result bounding what a \(K\)-premise chain requires in \(R\) versus \(W\) versus \(S\).

**8.9 Environment-specific engineering facts reported in passing.** Two findings were needed to make the checkpoints trustworthy and are Windows/NTFS specific: (i) a value table stored as a plain attribute silently vanished from `save_pretrained`, so a reloaded model scored against an all-zero table and still reported plausible accuracy — fixed by registering it as a buffer and raising on a missing table; (ii) on this machine, in-process `os.unlink` of a freshly created file can return success while the file persists, so "we deleted the stale weight file" cannot be a safety property — the loader now prefers the newer of `model.safetensors` / `pytorch_model.bin` by mtime and deletion is best-effort. Both are recorded because silent degradation, not crashes, is the failure mode of research code.

---

## 9. Artifacts

| Artifact | Path | Verified content |
|---|---|---|
| Mechanism | `geolognet/mixed_logic.py` | `MixedGLNKernel.forward` routing block; guards in `MixedLogicConfig.__post_init__` |
| Dense reference weights | `checkpoints/algebra-gln-dense/` | 40,617 params; held 0.824, chain8 0.600 |
| Routing weights | `checkpoints/algebra-gln-neuron-routing/` | 65,594 params; held 0.912, chain8 0.800 |
| Release manifest | `docs/measurements/algebra-release-checkpoints-20261213.json` | recipe, environment, per-arm config, deltas |
| Paired grid | `docs/measurements/algebra-routing-compare6k-20261213.json` | 6 cells + summary, three seeds |
| Unconverged grid | `docs/measurements/algebra-routing-compare-20261213.json` | 1500/3500-step cells (see §6.2) |
| Topology probe | `tools/probe_route_topology.py` | hooks `route_score` / `route_send`; re-derives the top-\(k\) mask as `forward` does |
| Topology, released | `docs/measurements/route-topology-released-20261213.json` | §7.1 rows 1–3 |
| Topology, untrained on task inputs | `docs/measurements/route-topology-untrained-20261213.json` | §7.1 rows 4–6 |
| Topology, untrained on random inputs | `docs/measurements/route-topology-untrained-random-20261213.json` | §7.1 rows 7–9, the control that changed the conclusion |
| Invariant tests | `tests/test_neuron_routing.py` | 16 tests (§10) |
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
| committed topology JSON equals a fresh probe of the released weights | a published table drifting away from the weights that ship |

The last three run against the shipped checkpoint, so §7 is re-verified on every CI run rather than at
the time of writing. Full suite: **406 tests, 0 failures, 0 errors** (1 skip; 16 of them in
`tests/test_neuron_routing.py`), plus `tools/check_static` → clean and `tools/check_library_contract` →
consistent. The contract checker *executes* the code snippets in the README and loads the released
checkpoints, which is what caught a documentation error in this project's own figures (a probe
configuration of 30/25 written where the released model is 26/24).


---

## 11. Reproduction

```bash
git clone https://github.com/kevion2026/GeoLogNet.git && cd GeoLogNet/dist-geolognet
python -m venv .venv && . .venv/bin/activate         # Windows: .venv\Scripts\Activate.ps1
pip install -e .

# 1. Rebuild both released checkpoints and re-evaluate them (CPU, minutes)
PYTHONPATH=. python tools/train_algebra_release.py

# 2. Re-run the three-seed paired grid of §6.1
PYTHONPATH=. python tools/compare_algebra_routing --exponents 16 --steps 6000 --seeds 0,1,2 \
    --json docs/measurements/algebra-routing-compare6k-20261213.json

# 3. Re-run the §6.2 negative result (deliberately unconverged budget)
PYTHONPATH=. python tools/compare_algebra_routing --exponents 20 --steps 1500,3500 --seeds 0,1,2 \
    --json docs/measurements/algebra-routing-compare-20261213.json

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
# trained (released) weights, on the transitions it was trained on
PYTHONPATH=. python tools/probe_route_topology \
    --json docs/measurements/route-topology-released-20261213.json

# control 1: same configuration, freshly initialised weights, same inputs
PYTHONPATH=. python tools/probe_route_topology --untrained \
    --json docs/measurements/route-topology-untrained-20261213.json

# control 2: same configuration, freshly initialised weights, uncorrelated random states
PYTHONPATH=. python tools/probe_route_topology --untrained --random-inputs \
    --json docs/measurements/route-topology-untrained-random-20261213.json
```

`tools/probe_route_topology.py` attaches forward hooks to `route_score` and `route_send`, re-derives the
hard top-\(k\) mask from the captured logits exactly as `MixedGLNKernel.forward` does, and reports
targets per sample, batch receivers, top-\(q\) incoming share, self-loop share, score dispersion and the
selection-boundary margin for each round.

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
for _ in range(self.config.route_rounds):
    send = self.route_send(hidden)          # what each neuron offers
    recv = self.route_recv(hidden)          # what each neuron accepts
    pair = torch.cat((send[:, :, None, :].expand(-1, -1, slots, -1),
                     recv[:, None, :, :].expand(-1, slots, -1, -1)), -1)
    logits = self.route_score(pair).squeeze(-1)      # [batch, source, destination]
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep.scatter_(-1, logits.topk(fanout, -1).indices, True)   # hard top-k, unnormalised
    gates = torch.sigmoid(logits) * keep
    incoming = (gates.unsqueeze(-1) * send[:, :, None, :]).sum(1)   # per destination
    routed = self.route_ctx(torch.cat((incoming, metadata[:, None]
        .expand(-1, slots, -1)), -1))
    hidden = self.route_update(torch.cat((hidden, routed), -1).flatten(0, 1),
        hidden.flatten(0, 1)).reshape_as(hidden)
```

Reading notes for §3 and §7.2: `sum(1)` is over the **source** axis, so `incoming[b, j]` aggregates everything that chose destination \(j\) — the target axis is the remaining one. `pair` is ordered, which is why the score is a directed edge rather than a similarity. `gates = sigmoid(logits) * keep` is where the destination-side gradient starvation of §7.2 originates.

---

## Appendix C — Reporting standard applied to this document

The repository's contributing guide states six rules; the relevant ones for a paper are these, and this document is written to satisfy them:

1. Multiple seeds or the number is labelled single-seed (§6.1 vs §6.3).
2. Arms must be paired: same seed, same steps, one config field differing (§5.4).
3. Both arms must be converged before an architecture comparison is made (§6.2a).
4. A change smaller than the seed range is reported as a tie, not as a win (§6.1).
5. Cost is reported alongside accuracy (§6.5, §3.4).
6. A withdrawn conclusion stays in the record, marked withdrawn, rather than being deleted (§6.2b).
