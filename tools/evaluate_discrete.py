"""Measure hard-route mechanism tasks, interventions and total forward work.

Untrained runs are plumbing/cost measurements, never evidence of language ability.
Use separate invocations/checkpoints for >=3 training seeds and held-out difficulty.
"""
import argparse
import contextlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.discrete_propagation import HardController
from geolognet.discrete_tasks import constructed_task


@torch.inference_mode()
def evaluate(model, *, examples=8, seed=10000, distance=16, chain_length=2, depth=2):
    model.eval()
    cfg = model.config
    device = next(model.parameters()).device
    results = []
    original = HardController.choose

    def random_choice(controller, name, logits, valid=None):
        was_training = controller.training
        controller.training = True
        try:
            return original(controller, name, torch.zeros_like(logits), valid)
        finally:
            controller.training = was_training

    for mode in ['policy', 'random_actions', 'no_history_reads', 'scan']:
        for kind in ['lookup', 'successor', 'pointer', 'assignment', 'scope', 'sum', 'negative']:
            losses, correct, recalls, latency = [], [], [], []
            routes, descriptors, edges, commits, writes, repeats = [], [], [], [], [], []
            for example in range(examples):
                tokens, labels, _, sources = constructed_task(cfg, kind, seed+example,
                    distance=distance, chain_length=chain_length, depth=depth)
                ids = torch.tensor([tokens], device=device)
                torch.manual_seed(seed+example)
                if mode == 'random_actions':
                    intervention = patch.object(HardController, 'choose', random_choice)
                elif mode == 'no_history_reads':
                    intervention = patch.object(model.discrete, '_route', return_value=None)
                else:
                    intervention = contextlib.nullcontext()
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                with intervention:
                    out = model(ids, scan_mode=mode == 'scan', use_cache=True)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                latency.append(time.perf_counter()-start)
                logits = out.logits[0, -2].float()
                losses.append(float(F.cross_entropy(logits[None], ids[:, -1])))
                correct.append(int(int(logits.argmax()) == tokens[-1]))
                trace = out.discrete_trace.steps[0]
                reads = [a for _, _, a in trace[-2].addresses]
                recalls.append(len(set(reads) & set(sources))/max(1, len(set(sources))))
                repeats.append(len(reads)-len(set(reads)))
                for t, step in enumerate(trace):
                    if not (step.route_steps <= cfg.discrete_route_budget and
                            step.edges_executed <= cfg.discrete_edge_budget and
                            step.descriptors_read <= step.route_steps and
                            all(a < t for _, _, a in step.addresses)):
                        raise AssertionError('causality/budget invariant failed')
                routes.append(sum(s.route_steps for s in trace))
                descriptors.append(sum(s.descriptors_read for s in trace))
                edges.append(sum(s.edges_executed for s in trace))
                commits.append(sum(s.commits for s in trace))
                writes.append(sum(s.index_writes for s in trace))
            results.append(dict(mode=mode, task=kind, examples=examples,
                answer_nll=statistics.mean(losses), accuracy=statistics.mean(correct),
                evidence_recall=statistics.mean(recalls) if sources else None,
                repeated_query_reads=statistics.mean(repeats),
                forward_ms=1000*statistics.mean(latency),
                # Includes all tokens, not just the answer's successful route.
                route_steps=statistics.mean(routes), descriptors_read=statistics.mean(descriptors),
                edges_executed=statistics.mean(edges), tree_nodes_written=statistics.mean(commits),
                index_writes=statistics.mean(writes)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--examples', type=int, default=8)
    parser.add_argument('--seed', type=int, default=10000)
    parser.add_argument('--distance', type=int, default=16)
    parser.add_argument('--chain-length', type=int, default=2)
    parser.add_argument('--depth', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.examples < 1:
        parser.error('examples must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = (GeoLogNetForCausalLM.from_pretrained(args.checkpoint, strict=True) if args.checkpoint else
             GeoLogNetForCausalLM(SparseGraphConfig(propagation_architecture='discrete',
                vocab_size=64, hidden_size=32, max_position_embeddings=256,
                cluster_count=4, expert_rank=16, stop_head=False)))
    if model.config.propagation_architecture != 'discrete':
        parser.error('checkpoint must use discrete architecture')
    model.to(args.device)
    report = dict(checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  untrained=args.checkpoint is None, parameters=model.num_parameters(),
                  config=model.config.to_dict(), seed=args.seed, distance=args.distance,
                  chain_length=args.chain_length, depth=args.depth,
                  results=evaluate(model, examples=args.examples, seed=args.seed,
                    distance=args.distance, chain_length=args.chain_length, depth=args.depth))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(f'Wrote {len(report["results"])} task/intervention measurements to {args.output}')


if __name__ == '__main__':
    main()
