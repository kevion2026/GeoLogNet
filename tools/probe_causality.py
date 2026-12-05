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
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig


def probe(model: GeoLogNetForCausalLM, length: int = 24, changes: int = 6, seed: int = 0):
    """Return the worst causality violation found, in absolute logit units."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randint(2, model.config.vocab_size - 1, (1, length), generator=generator)
    with torch.inference_mode():
        reference = model(tokens).logits[0]
    worst = {"position": -1, "leak": 0.0, "changes": []}
    for _ in range(changes):
        for target in range(1, length):
            altered = tokens.clone()
            # Replace a later position with a token it does not already hold, so the
            # perturbation is real.
            substitute = int(torch.randint(2, model.config.vocab_size - 1, (1,), generator=generator))
            if substitute == int(altered[0, target]):
                continue
            altered[0, target] = substitute
            with torch.inference_mode():
                changed = model(altered).logits[0]
            # Only positions strictly before the edit must be unaffected.
            leak = float((changed[:target] - reference[:target]).abs().max())
            worst["changes"].append({"edited": target, "leak": round(leak, 8)})
            if leak > worst["leak"]:
                worst = {"position": target, "leak": leak, "changes": worst["changes"]}
            break
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--changes", type=int, default=6)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(0)
    config = SparseGraphConfig(vocab_size=256, hidden_size=64, pool_size=32, cluster_count=8,
                               cluster_width=128, max_position_embeddings=256, idea_codes=8,
                               idea_rank=8, leaf_tokens=4, leaf_fanout=4, key_width=8)
    model = GeoLogNetForCausalLM(config).eval()
    report = probe(model, args.length, args.changes)
    report["tolerance"] = args.tolerance
    report["causal"] = report["leak"] <= args.tolerance
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "changes"}, indent=2))
    print("causal" if report["causal"] else "FUTURE LEAK")


if __name__ == "__main__":
    main()
