"""Small CPU mechanism/cost check; not a capability or convergence benchmark."""
import argparse
import json
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig


@torch.no_grad()
def benchmark(router, length):
    torch.manual_seed(2026)
    config = SparseGraphConfig(propagation_architecture='discrete', discrete_router=router,
        vocab_size=64, hidden_size=32, max_position_embeddings=128, cluster_count=4,
        expert_rank=8, discrete_channels=2, discrete_blocks=3, discrete_edge_budget=6,
        discrete_route_budget=32, summary_slots=2, router_width=16,
        router_history=4, router_descriptor_tokens=6, stop_head=False)
    model = GeoLogNetForCausalLM(config).eval()
    ids = torch.randint(2, 64, (1, length))
    model(ids[:, :2])
    started = time.perf_counter()
    full = model(ids, use_cache=True)
    forward_ms = (time.perf_counter()-started)*1000
    first = model.prefill(ids[:, :2])
    outputs = [first.logits]
    started = time.perf_counter()
    for t in range(2, length):
        first = model.decode_step(ids[:, t:t+1], first.cache)
        outputs.append(first.logits)
    decode_ms = (time.perf_counter()-started)*1000/max(1, length-2)
    difference = float((full.logits-torch.cat(outputs, 1)).abs().max())
    steps = full.discrete_trace.steps[0]
    return dict(router=router, parameters=model.num_parameters(),
        router_parameters=sum(p.numel() for p in model.discrete.router.parameters())
                          if model.discrete.router is not None else None,
        tokens=length, forward_ms=forward_ms, decode_ms_per_token=decode_ms,
        max_cache_logits_difference=difference,
        route_steps=sum(s.route_steps for s in steps), edges=sum(s.edges_executed for s in steps),
        descriptors_read=sum(s.descriptors_read for s in steps),
        router_calls=sum(s.router_calls for s in steps), router_tokens=sum(s.router_tokens for s in steps),
        router_max_context=max(s.router_max_context for s in steps),
        router_attention_pairs=sum(s.router_attention_pairs for s in steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--length', type=int, default=16)
    args = parser.parse_args()
    if not 3 <= args.length <= 128:
        parser.error('length must be in [3,128]')
    torch.set_num_threads(1)
    report = dict(device='cpu', threads=1, note='untrained reference implementation; one timing run, different policies/parameters',
                  results=[benchmark(router, args.length) for router in ('linear', 'transformer')])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
