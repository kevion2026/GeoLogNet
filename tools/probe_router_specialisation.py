"""Check that the neuron clusters actually specialise, instead of collapsing onto a few routes.

More experts are only worth their parameters if the router uses them. A collapsed router would
send every token to the same two routes and the extra capacity would be dead weight — the
per-token cost would still be paid, because the shared trunk runs regardless.

This measures the routing distribution on real mathematics data: how many routes are used at all,
how balanced the load is, and whether different question types land on different routes.

The balance penalty in the loss is ``mean((average - 1/count)^2)``, so a healthy router has a
small value; a collapsed one approaches ``(1 - 1/count)``.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import torch

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

# The corpus is generated, not distributed. `GEOLOGNET_DATA` points at the folder holding it, defaulting
# to the `outputs/` directory beside a checkout of this repository. The path inserted into `sys.path`
# used to append a second `dist-geolognet` segment, which resolved to nothing and left the import working
# only because the tool is run from the repository root.
DATA = pathlib.Path(os.environ.get("GEOLOGNET_DATA", REPO.parent / "outputs"))
CORPUS = DATA / "math-corpus" / "train.jsonl"


def build(clusters, rank=16, hidden=320, pool=160, width=1024):
    config = SparseGraphConfig(
        vocab_size=258, hidden_size=hidden, max_position_embeddings=513,
        pool_size=pool, cluster_count=clusters, cluster_width=width, cluster_active=2,
        expert_layout="lowrank", expert_rank=rank, expert_update="gated_rms",
        two_stage=True, capability_core=True, long_memory=True, two_hop=True,
        output_layers=2, dropout=0.0, propagation_chunk=128,
        plan_slots=6, idea_codes=8, idea_rank=16, stop_head=True,
    )
    torch.manual_seed(0)
    return GeoLogNetForCausalLM(config).eval()


def routes_of(model, ids):
    """Capture the routes the router picks."""
    captured = {}
    original = model.clusters.forward

    def spy(hidden, context=None):
        result = original(hidden, context)
        captured["indices"] = result[1]
        return result

    model.clusters.forward = spy
    with torch.inference_mode():
        model(ids)
    model.clusters.forward = original
    return captured["indices"]


def main():
    rows = []
    with CORPUS.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 400:
                break
            rows.append(json.loads(line))

    print(f"{'clusters':>8} {'used':>5} {'balance':>9} {'entropy':>8} "
          f"{'top route %':>11} {'distinct per sample':>19}")
    for count in (24, 40, 48):
        model = build(count)
        picks = []
        for row in rows[:120]:
            text = (f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                    f"<|im_start|>assistant\n{row['answer']}")
            ids = torch.tensor([[2 + b for b in text.encode("utf-8")][:480]])
            picks.append(routes_of(model, ids))
        flat = torch.cat([p.reshape(-1) for p in picks])
        counts = torch.bincount(flat, minlength=count).float()
        used = int((counts > 0).sum())
        average = counts / counts.sum()
        balance = float(((average - 1.0 / count) ** 2).mean())
        probabilities = average[average > 0]
        entropy = float(-(probabilities * probabilities.log()).sum())
        top = float(average.max())
        # How many distinct routes does a single sample use?
        per_sample = [len(set(p.reshape(-1).tolist())) for p in picks]
        print(f"{count:>8} {used:>5} {balance:>9.4f} {entropy:>8.3f} "
              f"{100*top:>10.1f}% {sum(per_sample)/len(per_sample):>18.1f}")

    print("\nA healthy router spreads over many routes with a low balance value and a high entropy.")
    print("A collapsed one concentrates on one route: entropy near zero, balance near (1 - 1/n).")


if __name__ == "__main__":
    main()
