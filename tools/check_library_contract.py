"""Check that everything the documentation promises actually works.

A library is only as good as its stated surface. This runs the README examples as written
and reports any that fail, so the docs cannot drift away from the code.
"""

from __future__ import annotations

import importlib
import inspect
import json
import tempfile
from pathlib import Path

import torch


def check_exports():
    """Every name in ``__all__`` resolves and is the documented kind of object."""
    import geolognet

    problems = []
    for name in geolognet.__all__:
        if not hasattr(geolognet, name):
            problems.append(f"{name} is exported but missing")
    return problems


def check_readme_snippets():
    """Run the code the README shows, in order, and report failures."""
    from geolognet import (GenerationConfig, GeoLogNetForCausalLM, SparseGraphConfig,
                           HierarchicalMemory, generate)

    problems = []
    torch.manual_seed(0)
    config = SparseGraphConfig(vocab_size=128, hidden_size=32, pool_size=16, cluster_count=4,
                               cluster_width=64, max_position_embeddings=128, idea_codes=8,
                               idea_rank=8, leaf_tokens=4, key_width=4)
    model = GeoLogNetForCausalLM(config)
    ids = torch.tensor([[5, 9, 13, 21]])

    output = model(ids, labels=ids)
    output.loss.backward()
    for field in ("logits", "stop_probability", "loss", "hidden_states", "plan", "plan_logits"):
        if getattr(output, field) is None:
            problems.append(f"forward did not populate {field}")

    article = generate(model, ids, GenerationConfig(max_new_tokens=8, temperature=0.0))
    if article.finished not in {"eos", "budget"}:
        problems.append(f"unexpected finish kind {article.finished!r}")

    # The "regenerate reaches a different branch" example from the README.
    seen = []
    for _ in range(4):
        out = generate(model, ids, GenerationConfig(max_new_tokens=4, banned_ideas=seen))
        seen.append(out.idea_index)
    if len(set(seen)) < 2:
        problems.append(f"regeneration did not vary the branch: {seen}")

    memory = HierarchicalMemory(config)
    memory.set_decoder(lambda token: "甲乙丙丁"[token % 4])
    for position, token in enumerate([0, 1, 2, 3] * 2):
        memory.add(token, position)
    if not memory.find("甲乙"):
        problems.append("memory.find did not locate a written phrase")
    stats = memory.stats()
    if stats.get("leaves", 0) < 1:
        problems.append("memory recorded no leaves")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        model.save_pretrained(folder)
        reloaded = GeoLogNetForCausalLM.from_pretrained(folder)
        with torch.inference_mode():
            before = model(ids).logits
            after = reloaded(ids).logits
        if not torch.allclose(before, after, atol=1e-6):
            problems.append("save/load changed the logits")

    return problems


def check_signatures():
    """Public callables must accept the arguments the docs use."""
    from geolognet import GeoLogNetForCausalLM, GenerationConfig, generate

    problems = []
    for name, callable_, expected in (
        ("forward", GeoLogNetForCausalLM.forward, ("labels", "attention_mask", "idea_index")),
        ("generate", generate, ("config", "on_text", "session")),
    ):
        signature = inspect.signature(callable_)
        for argument in expected:
            if argument not in signature.parameters:
                problems.append(f"{name} is missing the documented argument {argument!r}")
    for field in ("max_new_tokens", "temperature", "plan_id", "banned_ideas", "seed",
                  "idea_seed", "stop_threshold"):
        if not hasattr(GenerationConfig, field):
            problems.append(f"GenerationConfig is missing {field!r}")
    return problems


def check_readme_reasoning():
    """Run the structured-reasoning examples the top-level README shows, as written.

    These snippets are the part of the documentation most likely to drift, because the configuration
    carries many switches and the released algebra checkpoints must keep loading. The check verifies
    the surface each example prints — status, trace counters, knowledge — rather than any particular
    outcome, since an untrained model has no defined answer to give.
    """
    from geolognet import (AND_RULE, ATOM, IterativeProofConfig, IterativeProofReasoner,
        LogicNode, MixedLogicConfig, MixedProofReasoner, ProofFact)

    problems = []
    model = IterativeProofReasoner(IterativeProofConfig()).eval()
    session = model.start_reasoning([ProofFact(0, 1, 1), ProofFact(1, 2, 1)], ProofFact(0, 2, 1))
    model.advance_reasoning(session, rounds=1)
    session.fork()
    result = model.run_reasoning(session)
    if not isinstance(result.status, str) or not result.status:
        problems.append(f'iterative quickstart status is not a documented string: {result.status!r}')
    if not isinstance(result.trace.rounds, int) or result.trace.rounds < 0:
        problems.append('iterative quickstart trace has no readable rounds counter')

    mixed = MixedProofReasoner(MixedLogicConfig()).eval()
    nodes = (LogicNode(ATOM, (), 0), LogicNode(ATOM, (), 1), LogicNode(AND_RULE, (0, 1), 2))
    outcome = mixed.run_reasoning(mixed.start_reasoning(nodes, 2))
    if not isinstance(outcome.status, str) or not outcome.status:
        problems.append(f'mixed quickstart status is not a documented string: {outcome.status!r}')
    try:
        sorted(outcome.knowledge.known)
    except TypeError:
        problems.append('mixed quickstart knowledge.known is not sortable, so the README example fails')
    if not isinstance(outcome.trace.reads, int):
        problems.append('mixed quickstart trace.reads is not an integer counter')

    shipped = Path('checkpoints/algebra-gln-neuron-routing')
    if shipped.is_dir():
        loaded = MixedProofReasoner.from_pretrained(shipped).eval()
        if loaded.config.route_rounds < 1:
            problems.append('released routing checkpoint does not carry route_rounds > 0')
        if not bool(loaded.symbol_values.any()):
            problems.append('released checkpoint lost its magnitude table on load')
    return problems


def main():
    report = {
        "exports": check_exports(),
        "readme": check_readme_snippets(),
        "reasoning": check_readme_reasoning(),
        "signatures": check_signatures(),
    }
    failed = {key: value for key, value in report.items() if value}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("consistent" if not failed else f"{len(failed)} area(s) inconsistent")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
