"""Measure CPU decode latency and prefilling cost for each architecture arm.

Reports P50/P95 per-token latency, first-token latency and peak memory, because the
delivery target is stated in those terms: prefill peak memory down 30% and CPU per-token
P95 down 20% against the current library.

Every arm is measured through the same entry points (``prefill`` then ``decode_step``)
with the same thread count and the same generated length, so the comparison is against
identical work rather than against a different code path.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from tools.measure_peak import peak_working_set


def percentiles(values, points=(50, 95)):
    ordered = sorted(values)
    out = {}
    for point in points:
        index = min(len(ordered) - 1, max(0, int(round(point / 100 * len(ordered))) - 1))
        out[f"p{point}"] = round(ordered[index] * 1000, 2)
    return out


def measure(config, prompt_tokens, decode_tokens, threads):
    """Prefill once, then time every decode step."""
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    model = GeoLogNetForCausalLM(config).eval()
    ids = torch.randint(2, config.vocab_size - 1, (1, prompt_tokens))

    started = time.perf_counter()
    with torch.inference_mode():
        out = model.prefill(ids)
    prefill_seconds = time.perf_counter() - started
    first_token = prefill_seconds

    steps, token = [], int(out.logits[0, -1].argmax())
    with torch.inference_mode():
        for _ in range(decode_tokens):
            began = time.perf_counter()
            out = model.decode_step(torch.tensor([[token]]), out.cache)
            steps.append(time.perf_counter() - began)
            token = int(out.logits[0, -1].argmax())

    total = sum(p.numel() for p in model.parameters())
    return {
        "layout": config.expert_layout,
        "prompt_tokens": prompt_tokens,
        "decode_tokens": decode_tokens,
        "params": total,
        "model_mib": round(total * 4 / 1024 ** 2, 1),
        "prefill_s": round(prefill_seconds, 4),
        "first_token_ms": round(first_token * 1000, 2),
        "decode_ms": percentiles(steps),
        "peak_gib": round(peak_working_set() / 1024 ** 3, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", default="independent,shared,lowrank")
    parser.add_argument("--prompt", type=int, default=256)
    parser.add_argument("--decode", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--inner", type=int, default=2816)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    rows = []
    for layout in args.layouts.split(","):
        config = SparseGraphConfig(vocab_size=1024, hidden_size=args.hidden,
                                   pool_size=256, cluster_count=args.experts,
                                   cluster_width=args.inner, cluster_active=2,
                                   max_position_embeddings=max(512, args.prompt + args.decode + 8),
                                   expert_layout=layout, expert_rank=args.rank,
                                   propagation_chunk=args.chunk, leaf_tokens=32,
                                   key_width=32, two_hop=False)
        row = measure(config, args.prompt, args.decode, args.threads)
        rows.append(row)
        print(f"{layout:12s} params {row['params']:>11,}  {row['model_mib']:6.1f} MiB  "
              f"prefill {row['prefill_s']:.3f}s  "
              f"decode p50 {row['decode_ms']['p50']:.2f}ms p95 {row['decode_ms']['p95']:.2f}ms  "
              f"peak {row['peak_gib']:.3f} GiB")

    report = {"setup": {"prompt": args.prompt, "decode": args.decode, "hidden": args.hidden,
                        "inner": args.inner, "experts": args.experts, "rank": args.rank,
                        "chunk": args.chunk, "threads": args.threads},
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
