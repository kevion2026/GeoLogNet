"""Check structural invariants that a passing test suite does not cover.

The unit tests exercise chosen cases. This script sweeps configurations and code paths
looking for the classes of defect that stay silent: a tensor that becomes NaN only at a
particular geometry, a parameter that only receives gradient in one layout, a cache path
that disagrees with the full forward at some length, a budget that is ignored, or a public
entry point that raises on legitimate input.

Every check asserts something falsifiable and prints the measured value, so a reader can
tell what was actually verified rather than trusting a tick mark.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import torch

from geolognet import (GenerationConfig, GeoLogNetForCausalLM, HierarchicalMemory,
                       SparseGraphConfig, generate)


def report(name, ok, detail=""):
    return {"check": name, "ok": bool(ok), "detail": detail}


def config_sweep():
    """Every geometry combination must build and produce finite output."""
    problems = []
    geometries = [
        dict(cluster_count=0),                       # no experts at all
        dict(cluster_count=1, cluster_active=1),
        dict(cluster_active=2),                      # default two active
        dict(cluster_count=4, cluster_active=4),     # all active
        dict(pool_size=2),                           # smallest legal pool
        dict(pool_size=8, local_window=1),
        dict(local_window=16, stride_positions=1),
        dict(plan_slots=1),
        dict(plan_slots=12),
        dict(idea_codes=1),
        dict(idea_codes=32, idea_rank=2),
        dict(leaf_tokens=1, leaf_fanout=2),
        dict(leaf_tokens=64, leaf_fanout=8),
        dict(retrieval_max_spans=1, retrieval_read_spans=1),
        dict(retrieval_max_spans=32, retrieval_read_spans=32),
        dict(two_hop=False),
        dict(two_stage=False),                       # no reasoner
        dict(long_memory=False),                     # no running memory
        dict(cluster_relay=False),
        dict(expert_layout="shared"),
        dict(expert_layout="lowrank", expert_rank=1),
        dict(expert_layout="lowrank", expert_rank=64),
        dict(propagation_chunk=1),
        dict(propagation_chunk=7),
        dict(output_layers=2),
        dict(dropout=0.1),
        dict(stop_head=True),
    ]
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=64, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    for changes in geometries:
        values = dict(base)
        values.update(changes)
        label = ",".join(f"{k}={v}" for k, v in changes.items())
        try:
            torch.manual_seed(0)
            model = GeoLogNetForCausalLM(SparseGraphConfig(**values)).eval()
            ids = torch.randint(2, 63, (1, 12))
            with torch.inference_mode():
                out = model(ids, labels=ids)
            finite = bool(torch.isfinite(out.logits).all())
            stop_ok = (out.stop_probability is None
                       or bool(((out.stop_probability >= 0) & (out.stop_probability <= 1)).all()))
            if not (finite and stop_ok):
                problems.append(f"{label}: finite={finite} stop_in_range={stop_ok}")
        except Exception as error:                    # noqa: BLE001 - report, do not raise
            problems.append(f"{label}: {type(error).__name__}: {error}")
    return report("config sweep builds finite output", not problems,
                  "; ".join(problems[:6]) if problems else f"{len(geometries)} geometries")


def gradient_sweep():
    """Every parameter must receive gradient under every layout."""
    problems = []
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=64, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    for layout in ("independent", "shared", "lowrank"):
        for length in (8, 12, 40):                   # shorter and longer than a leaf block
            torch.manual_seed(0)
            model = GeoLogNetForCausalLM(SparseGraphConfig(**dict(base, expert_layout=layout)))
            ids = torch.randint(2, 63, (1, length))
            model(ids, labels=ids).loss.backward()
            dead = [name for name, p in model.named_parameters() if p.grad is None]
            if dead:
                problems.append(f"{layout}/L={length}: {dead[:4]}")
    return report("all parameters receive gradient", not problems,
                  "; ".join(problems[:4]) if problems else "9 layout/length combinations")


def causality_sweep():
    """A future token must never change an earlier prediction."""
    problems = []
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=128, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    variants = [dict(), dict(two_stage=False), dict(propagation_chunk=3),
                dict(expert_layout="lowrank"), dict(two_hop=False)]
    for changes in variants:
        torch.manual_seed(0)
        model = GeoLogNetForCausalLM(SparseGraphConfig(**dict(base, **changes))).eval()
        generator = torch.Generator().manual_seed(3)
        tokens = torch.randint(2, 63, (1, 16), generator=generator)
        with torch.inference_mode():
            reference = model(tokens).logits[0]
        for edited in (5, 11, 15):
            altered = tokens.clone()
            altered[0, edited] = int(torch.randint(2, 63, (1,), generator=generator))
            if int(altered[0, edited]) == int(tokens[0, edited]):
                continue
            with torch.inference_mode():
                changed = model(altered).logits[0]
            leak = float((changed[:edited] - reference[:edited]).abs().max())
            if leak > 1e-5:
                problems.append(f"{changes or 'default'} pos {edited}: {leak:.2e}")
    return report("causality holds", not problems,
                  "; ".join(problems[:4]) if problems else "5 variants x 3 edits")


def incremental_sweep():
    """The cached path must match the full forward across lengths and chunk sizes."""
    problems = []
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=256, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    for length, chunk in itertools.product((7, 8, 9, 16, 17), (0, 4, 5)):
        torch.manual_seed(0)
        model = GeoLogNetForCausalLM(SparseGraphConfig(
            **dict(base, propagation_chunk=chunk))).eval()
        prompt = torch.randint(2, 63, (1, length))
        code = torch.tensor([1])
        with torch.inference_mode():
            full = model(prompt, idea_index=code, prompt_length=length)
            cached = model.prefill(prompt, idea_index=code, prompt_length=length)
            gap = float((full.logits - cached.logits).abs().max())
            if gap > 1e-5:
                problems.append(f"prefill L={length} chunk={chunk}: {gap:.2e}")
            sequence = prompt[0].tolist()
            for _ in range(3):
                # Compare *before* consuming the logits: ``cached.logits`` predicts the
                # token at the current end of ``sequence``, so appending first and then
                # comparing would be an off-by-one in the probe and would look like a
                # library defect (measured 8.3e-03 before this was corrected).
                step_full = model(torch.tensor([sequence]), idea_index=code,
                                  prompt_length=length)
                gap = float((step_full.logits[0, -1] - cached.logits[0, -1]).abs().max())
                if gap > 1e-5:
                    problems.append(f"decode L={length} chunk={chunk}: {gap:.2e}")
                    break
                token = int(cached.logits[0, -1].argmax())
                sequence.append(token)
                cached = model.decode_step(torch.tensor([[token]]), cached.cache)
    return report("incremental matches full forward", not problems,
                  "; ".join(problems[:4]) if problems else "15 length/chunk combinations")


def read_budget_sweep():
    """The readout must never pool more spans than the configured budget."""
    problems = []
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=128, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    for budget in (1, 2, 4, 8):
        torch.manual_seed(0)
        model = GeoLogNetForCausalLM(SparseGraphConfig(
            **dict(base, retrieval_max_spans=8, retrieval_read_spans=budget))).eval()
        with torch.inference_mode():
            result = model(torch.randint(2, 63, (1, 32)))
        if result.memory_read is not None:
            read = result.memory_read
            if int(read.visited.max()) > model.config.retrieval_max_spans:
                problems.append(f"budget {budget}: node scoring cap exceeded")
            if int(read.read_nodes.max()) > budget:
                problems.append(f"budget {budget}: node read cap exceeded")
            if int((read.copy_weights > 0).sum(-1).max()) > model.config.exact_read_tokens:
                problems.append(f"budget {budget}: exact token read cap exceeded")
            continue
        observed = []
        original = model._masked_softmax
        original_read = model._read_candidates

        def read(query, candidates, allowed, model=model, original=original,
                 original_read=original_read, observed=observed):
            def recorder(scores, mask):
                weights = original(scores, mask)
                observed.append(int((weights > 0).sum(-1).max()))
                return weights
            model._masked_softmax = recorder
            try:
                return original_read(query, candidates, allowed)
            finally:
                model._masked_softmax = original

        model._read_candidates = read
        with torch.inference_mode():
            model(torch.randint(2, 63, (1, 16)))
        if not observed:
            problems.append(f"budget {budget}: no readout was observed")
        elif max(observed) > budget:
            problems.append(f"budget {budget}: pooled {max(observed)}")
    return report("readout honours its budget", not problems,
                  "; ".join(problems) if problems else "budgets 1,2,4,8")


def generation_sweep():
    """Public generation entry points must behave on edge-case inputs."""
    problems = []
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=32, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    torch.manual_seed(0)
    model = GeoLogNetForCausalLM(SparseGraphConfig(**base)).eval()

    zero = generate(model, torch.randint(2, 63, (1, 5)),
                    GenerationConfig(max_new_tokens=0))
    if zero.new_tokens != 0:
        problems.append(f"zero budget produced {zero.new_tokens} tokens")

    try:
        generate(model, torch.randint(2, 63, (1, 33)), GenerationConfig(max_new_tokens=2))
        problems.append("over-long prompt was accepted")
    except ValueError:
        pass

    clipped = generate(model, torch.randint(2, 63, (1, 20)),
                       GenerationConfig(max_new_tokens=99, temperature=0.0, seed=1,
                                        stop_threshold=2.0))
    if clipped.sequences.shape[1] > 32:
        problems.append(f"output {clipped.sequences.shape[1]} exceeded the context 32")
    if clipped.finished not in {"eos", "budget"}:
        problems.append(f"unexpected finish {clipped.finished!r}")

    tiny = generate(model, torch.randint(2, 63, (1, 1)),
                    GenerationConfig(max_new_tokens=4, temperature=0.0, seed=1))
    if tiny.new_tokens < 0:
        problems.append("single-token prompt produced negative tokens")

    memory = HierarchicalMemory(model.config)
    prompt = torch.randint(2, 63, (1, 4))
    first = generate(model, prompt, GenerationConfig(max_new_tokens=3, seed=1, idea_seed=2),
                     session=memory)
    if memory.next_position != prompt.shape[1] + first.new_tokens:
        problems.append(f"session recorded {memory.next_position} positions, expected "
                        f"{prompt.shape[1] + first.new_tokens}")
    isolated_a = generate(model, prompt, GenerationConfig(max_new_tokens=3, seed=5,
                                                          idea_seed=6))
    isolated_b = generate(model, prompt, GenerationConfig(max_new_tokens=3, seed=5,
                                                          idea_seed=6))
    if not torch.equal(isolated_a.sequences, isolated_b.sequences):
        problems.append("two sessionless calls with equal seeds diverged")
    return report("generation edge cases behave", not problems,
                  "; ".join(problems) if problems else "5 edge cases")


def retrieval_sweep():
    """The standalone retriever must stay inside its bounds and respect causality."""
    from geolognet import TwoHopRetriever
    problems = []
    config = SparseGraphConfig(vocab_size=64, hidden_size=16, pool_size=8, cluster_count=0,
                              max_position_embeddings=512, idea_codes=2, idea_rank=4,
                              key_width=4, leaf_tokens=2, recent_tokens=8,
                              retrieval_max_spans=4, retrieval_read_spans=2,
                              leaf_fanout=2, retrieval_branch=2)
    retriever = TwoHopRetriever(config)
    for blocks in (1, 2, 10, 40):
        memory = HierarchicalMemory(config, capacity=64)
        for position in range(blocks * config.leaf_tokens):
            memory.add(position % 7, position)
        keys = torch.randn(max(1, len(memory.leaves)), 16)
        query = torch.randn(1, 16)
        result = retriever.retrieve(memory, query, keys, position=memory.next_position)
        if len(result.candidate_ids) > config.retrieval_max_spans:
            problems.append(f"{blocks} blocks: {len(result.candidate_ids)} candidates")
        if len(result.span_ids) > config.retrieval_read_spans:
            problems.append(f"{blocks} blocks: {len(result.span_ids)} spans")
        for span in result.span_ids:
            if span >= len(memory.leaves) or memory.leaves[span].end > memory.next_position:
                problems.append(f"{blocks} blocks: span {span} not visible")
                break
    empty = retriever.retrieve(HierarchicalMemory(config), torch.randn(1, 16),
                              torch.randn(0, 16), position=0)
    if empty.span_ids:
        problems.append("empty memory produced spans")
    return report("retrieval stays bounded and causal", not problems,
                  "; ".join(problems[:4]) if problems else "4 memory sizes + empty")


def memory_sweep():
    """Eviction must keep every reported position addressable."""
    problems = []
    config = SparseGraphConfig(vocab_size=64, hidden_size=16, pool_size=8, cluster_count=0,
                              max_position_embeddings=256, idea_codes=2, idea_rank=4,
                              key_width=4, leaf_tokens=2, recent_tokens=8)
    for capacity in (1, 2, 5):
        memory = HierarchicalMemory(config, capacity=capacity)
        memory.set_decoder(lambda token: "一二三四五六七"[token % 7])
        for position in range(40):
            memory.add(position % 7, position)
        for hit in memory.find("一二"):
            if not any(leaf.start <= hit < leaf.end for leaf in memory.leaves):
                problems.append(f"capacity {capacity}: position {hit} outside every leaf")
                break
        if len(memory.tokens) != len(memory.positions):
            problems.append(f"capacity {capacity}: token/position length mismatch")
        if memory.leaves and memory.tokens and memory.leaves[0].start != memory.positions[0]:
            problems.append(f"capacity {capacity}: first leaf start != first position")
    return report("memory eviction stays consistent", not problems,
                  "; ".join(problems[:4]) if problems else "capacities 1,2,5")


def persistence_sweep():
    """Save/load must reproduce logits for every layout."""
    problems = []
    import tempfile
    base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                cluster_width=64, max_position_embeddings=64, idea_codes=4,
                idea_rank=4, leaf_tokens=4, key_width=4)
    for layout in ("independent", "shared", "lowrank"):
        torch.manual_seed(0)
        model = GeoLogNetForCausalLM(SparseGraphConfig(**dict(base, expert_layout=layout))).eval()
        ids = torch.randint(2, 63, (1, 12))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            reloaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
        with torch.inference_mode():
            before = model(ids).logits
            after = reloaded(ids).logits
        if not torch.allclose(before, after, atol=1e-6):
            problems.append(f"{layout}: max diff {float((before-after).abs().max()):.2e}")
        if reloaded.lm_head.weight is not reloaded.embedding.weight:
            problems.append(f"{layout}: output head not re-tied")
    return report("save/load round-trips", not problems,
                  "; ".join(problems) if problems else "3 layouts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)

    checks = [config_sweep(), gradient_sweep(), causality_sweep(), incremental_sweep(),
              read_budget_sweep(), generation_sweep(), retrieval_sweep(), memory_sweep(),
              persistence_sweep()]
    failed = [check for check in checks if not check["ok"]]
    for check in checks:
        mark = "ok  " if check["ok"] else "FAIL"
        print(f"{mark} {check['check']:38s} {check['detail']}")
    report_payload = {"checks": checks, "failed": len(failed), "total": len(checks)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(f"\n{len(checks) - len(failed)}/{len(checks)} invariant groups hold")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
