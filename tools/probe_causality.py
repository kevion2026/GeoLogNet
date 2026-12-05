"""Causality probe: does changing a later token change an earlier prediction?

A causal language model must satisfy one invariant: the logits at position ``i`` cannot
depend on any token at position ``> i``. It is easy to break silently — a pooled summary
computed over the whole sequence leaks the future into every position, and training still
converges, so the defect only shows up as an inflated score on a language-modelling
benchmark.

This probe perturbs one position at a time and reports the largest change at positions
strictly before it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig


def probe(model: GeoLogNetForCausalLM, length: int = 24, changes: int = 6, seed: int = 0):
    """Check every target 1..L-1, using a genuinely different token each time.

    This is a sampled substitution test, not a proof over all possible inputs.
    Coverage is measured from completed comparisons so a future early exit cannot
    silently turn an incomplete run into a passing result.
    """
    if type(length) is not int or length < 2:
        raise ValueError("length must be an integer of at least 2")
    if type(changes) is not int or changes < 1:
        raise ValueError("changes must be a positive integer")
    if length > model.config.max_position_embeddings:
        raise ValueError("length exceeds the model's max_position_embeddings")
    excluded = {getattr(model.config, name, None)
                for name in ("pad_token_id", "bos_token_id", "eos_token_id")}
    candidates = [token for token in range(model.config.vocab_size) if token not in excluded]
    if len(candidates) < 2:
        candidates = [token for token in range(model.config.vocab_size)
                      if token != getattr(model.config, "pad_token_id", None)]
    if len(candidates) < 2:
        raise ValueError("probe needs at least two non-padding token ids")
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(len(candidates), (1, length), generator=generator)
    device = next(model.parameters(), torch.empty(0)).device
    vocabulary = torch.tensor(candidates, device=device)
    tokens = vocabulary[indices.to(device)]
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            return _compare(model, tokens, indices, vocabulary, changes, generator)
    finally:
        model.train(was_training)


def _compare(model, tokens, indices, vocabulary, changes, generator):
    """Perform and record every prefix comparison; never infer coverage from intent."""
    length = tokens.shape[1]
    with torch.inference_mode():
        reference = model(tokens).logits[0]
    if (reference.dim() != 2 or reference.shape[0] != length or reference.shape[1] == 0
            or not bool(torch.isfinite(reference).all())):
        raise ValueError("invalid reference logits; causality cannot be assessed")
    worst = {"position": -1, "leak": 0.0, "changes": [],
             "scope": "sampled_token_substitutions", "length": length,
             "repeats": changes, "expected_comparisons": changes * (length - 1)}
    counts = {target: 0 for target in range(1, length)}
    for repeat in range(changes):
        for target in range(1, length):
            altered = tokens.clone()
            # A nonzero modular offset guarantees a real edit even with only two
            # eligible ids; drawing the original id and continuing loses coverage.
            offset = int(torch.randint(1, vocabulary.numel(), (1,), generator=generator))
            replacement = (int(indices[0, target]) + offset) % vocabulary.numel()
            altered[0, target] = vocabulary[replacement]
            with torch.inference_mode():
                changed = model(altered).logits[0]
            if changed.shape != reference.shape or not bool(torch.isfinite(changed).all()):
                raise ValueError(f"invalid logits after editing position {target}")
            # Only positions strictly before the edit must be unaffected.
            leak = float((changed[:target].float() - reference[:target].float()).abs().max())
            worst["changes"].append({"repeat": repeat, "edited": target,
                "original_token": int(tokens[0, target]),
                "replacement_token": int(altered[0, target]), "leak": leak})
            counts[target] += 1
            if worst["position"] < 0 or leak > worst["leak"]:
                worst["position"], worst["leak"] = target, leak
    worst["completed_comparisons"] = len(worst["changes"])
    worst["checked_prefix_positions"] = sum(row["edited"] for row in worst["changes"])
    worst["position_counts"] = counts
    worst["coverage_complete"] = (len(worst["changes"]) == worst["expected_comparisons"]
                                  and all(count == changes for count in counts.values()))
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--changes", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    if args.length < 2 or args.changes < 1:
        parser.error("--length must be at least 2 and --changes must be positive")
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("--tolerance must be finite and nonnegative")

    torch.manual_seed(0)
    config = SparseGraphConfig(vocab_size=256, hidden_size=64, pool_size=32, cluster_count=8,
                               cluster_width=128, max_position_embeddings=max(256, args.length), idea_codes=8,
                               idea_rank=8, leaf_tokens=4, leaf_fanout=4, key_width=8)
    model = GeoLogNetForCausalLM(config).eval()
    report = probe(model, args.length, args.changes)
    report["tolerance"] = args.tolerance
    report["causal"] = report["coverage_complete"] and report["leak"] <= args.tolerance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}, indent=2))
    print("PASS: sampled perturbations within tolerance" if report["causal"] else
          "FAIL: future leak or incomplete coverage")
    return 0 if report["causal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
