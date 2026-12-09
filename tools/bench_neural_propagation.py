"""Profile neural-memory ablations without claiming trained language quality.

Runs identical fixed token batches, forward/backward, and fixed-prompt cached
decoding. Reports measured costs and consistency; no optimizer or checkpoint
changes. Run actual equal-time corpus training separately for quality claims.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--length', type=int, default=64)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.length < 8 or args.repeats < 1 or args.threads < 1:
        parser.error('length >= 8, repeats >= 1 and threads >= 1 are required')
    torch.set_num_threads(args.threads)
    generator = torch.Generator().manual_seed(731)
    ids = torch.randint(3, 255, (2, args.length), generator=generator)
    boundary = args.length // 2
    labels = ids.clone()
    labels[:, :boundary] = -100
    arms = {
        'mean_memory': dict(structured_memory=False),
        'neural_memory': {},
        'one_hop': dict(two_hop=False),
        'no_workspace': dict(capability_core=False),
        'no_output_gru': dict(output_recurrence=False),
        'local_edges': dict(readout_mode='local'),
    }
    results = []
    for name, changes in arms.items():
        torch.manual_seed(19)
        config = SparseGraphConfig(vocab_size=256, hidden_size=64, pool_size=32,
            cluster_count=8, cluster_width=128, leaf_tokens=4, leaf_fanout=2,
            key_width=8, idea_rank=8, max_position_embeddings=args.length + 16,
            propagation_chunk=16, **changes)
        model = GeoLogNetForCausalLM(config)
        timings = []
        for repeat in range(args.repeats + 1):
            model.train()
            model.zero_grad(set_to_none=True)
            start = time.perf_counter()
            output = model(ids, labels=labels, prompt_length=boundary, idea_index=2)
            output.loss.backward()
            elapsed = time.perf_counter() - start
            if repeat:
                timings.append(elapsed * 1000)
        gradients_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all())
                               for p in model.parameters())
        model.eval()
        gaps, decode_ms = [], []
        with torch.inference_mode():
            cached = model.prefill(ids[:1, :boundary], prompt_length=boundary, idea_index=2)
            for position in range(boundary, min(args.length, boundary + 8)):
                start = time.perf_counter()
                cached = model.decode_step(ids[:1, position:position + 1], cached.cache)
                decode_ms.append((time.perf_counter() - start) * 1000)
                full = model(ids[:1, :position + 1], prompt_length=boundary, idea_index=2)
                gaps.append(float((cached.logits[:, -1] - full.logits[:, -1]).abs().max()))
        results.append(dict(name=name, parameters=model.num_parameters(),
            train_step_ms_median=statistics.median(timings),
            decode_ms_median=statistics.median(decode_ms), cached_max_error=max(gaps),
            finite_gradients=gradients_finite, untrained_loss=float(output.loss.detach()),
            config=config.to_dict()))
        print(f'{name}: step={statistics.median(timings):.2f}ms '
              f'decode={statistics.median(decode_ms):.2f}ms gap={max(gaps):.2e}')
    payload = dict(scope='CPU structural/cost probe; no optimizer updates; not a quality benchmark',
                   torch_version=torch.__version__, threads=args.threads,
                   length=args.length, repeats=args.repeats, arms=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return int(any(not arm['finite_gradients'] or arm['cached_max_error'] > 1e-5
                   for arm in results))


if __name__ == '__main__':
    raise SystemExit(main())
