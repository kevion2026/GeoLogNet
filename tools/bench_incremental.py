"""Measure the CPU cost of the incremental path against re-encoding the prefix.

The library claims that generation no longer re-encodes what it has already produced.
That claim is only worth anything if it is measured, so this benchmark runs both paths
under the same configuration and reports per-token cost and the scaling curve.

Two numbers are reported separately on purpose:

``model``
    prefill plus the decode steps. This is what the cache is responsible for.
``text``
    the extra cost of decoding each token to text for the streaming callback. That work
    is real but belongs to the caller's tokenizer, not to the model, so it must not be
    folded into the model figure.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, GenerationConfig, SparseGraphConfig, generate


def reference_generate(model, prompt, budget):
    """The old behaviour: re-encode the entire prefix for every token."""
    sequence = prompt[0].tolist()
    device = prompt.device
    with torch.inference_mode():
        for _ in range(budget):
            out = model(torch.as_tensor([sequence], device=device))
            token = int(out.logits[0, -1].argmax())
            sequence.append(token)
    return len(sequence) - prompt.shape[1]


def time_it(callable_, repeats=3):
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        callable_()
        best = min(best, time.perf_counter() - started)
    return best


def measure(config, prompt_tokens, budget):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    model = GeoLogNetForCausalLM(config).eval()
    prompt = torch.randint(2, config.vocab_size - 1, (1, prompt_tokens))
    settings = GenerationConfig(max_new_tokens=budget, temperature=0.0, seed=1,
                                stop_threshold=2.0)

    incremental = time_it(lambda: generate(model, prompt, settings))
    baseline = time_it(lambda: reference_generate(model, prompt, budget))

    # Text decoding cost, measured separately from the model work.
    class Counter:
        def __init__(self):
            self.chunks = 0

        def __call__(self, _text):
            self.chunks += 1

    streamed = Counter()
    with_text = time_it(lambda: generate(model, prompt, settings, on_text=streamed))

    return {
        "prompt_tokens": prompt_tokens,
        "budget": budget,
        "incremental_s": round(incremental, 4),
        "reencode_s": round(baseline, 4),
        "incremental_ms_per_token": round(incremental / budget * 1000, 2),
        "reencode_ms_per_token": round(baseline / budget * 1000, 2),
        "speedup": round(baseline / incremental, 3) if incremental else None,
        "streaming_s": round(with_text, 4),
        "streaming_overhead_ms_per_token": round((with_text - incremental) / budget * 1000, 2),
        "stream_chunks": streamed.chunks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", default="16,32,64,128")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    config = SparseGraphConfig(vocab_size=1024, hidden_size=128, pool_size=128,
                               cluster_count=16, cluster_width=512,
                               max_position_embeddings=1024, idea_codes=8,
                               idea_rank=8, leaf_tokens=16, key_width=16,
                               retrieval_max_spans=16, retrieval_read_spans=4)
    budgets = [int(piece) for piece in args.budgets.split(",")]
    rows = [measure(config, 8, budget) for budget in budgets]
    report = {"config": {"hidden_size": config.hidden_size, "pool_size": config.pool_size,
                         "cluster_count": config.cluster_count,
                         "cluster_width": config.cluster_width},
              "threads": args.threads, "rows": rows,
              "note": "reference_generate re-encodes the full prefix each step; "
                      "generate uses prefill + decode_step"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'budget':>7} {'incr ms/tok':>12} {'reenc ms/tok':>13} {'speedup':>8} {'text ms/tok':>12}")
    for row in rows:
        print(f"{row['budget']:>7} {row['incremental_ms_per_token']:>12.2f} "
              f"{row['reencode_ms_per_token']:>13.2f} {row['speedup']:>8.2f} "
              f"{row['streaming_overhead_ms_per_token']:>12.2f}")


if __name__ == "__main__":
    main()
