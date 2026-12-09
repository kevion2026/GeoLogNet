"""Hard-path warmup and actual-LM policy training. No STE or soft-history fallback.

python -m tools.train_discrete --steps 100 --warmup-steps 50 --output outputs/discrete
JSONL rows: {"input_ids": [...], "labels": [...], "actions": {"12": {"b0.c0.entry": 4}}}
Actions are optional explicit provenance labels, not guessed from language targets.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.discrete_tasks import constructed_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--warmup-steps', type=int, default=50)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--router', choices=['linear', 'transformer'], default='transformer')
    parser.add_argument('--task', choices=['mixed', 'lookup', 'successor', 'pointer',
                                          'assignment', 'scope', 'sum', 'negative'], default='mixed')
    args = parser.parse_args()
    if args.steps < 1 or args.warmup_steps < 0:
        parser.error('steps must be positive and warmup-steps nonnegative')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if args.resume:
        model = GeoLogNetForCausalLM.from_pretrained(args.resume, strict=True, eval=False)
    else:
        model = GeoLogNetForCausalLM(SparseGraphConfig(
            propagation_architecture='discrete', discrete_router=args.router, vocab_size=64, hidden_size=32,
            max_position_embeddings=256, cluster_count=4, expert_rank=16,
            discrete_channels=2, discrete_blocks=3, discrete_edge_budget=8,
            discrete_route_budget=64, stop_head=False))
    if model.config.propagation_architecture != 'discrete':
        parser.error('resume checkpoint must use discrete architecture')
    model.to(args.device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rows = [json.loads(line) for line in args.data.read_text(encoding='utf-8').splitlines()
            if line.strip()] if args.data else None
    if rows == []:
        parser.error('data file is empty')
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    tasks = ['lookup', 'successor', 'pointer', 'assignment', 'scope', 'sum', 'negative']
    for step in range(args.steps):
        started = time.perf_counter()
        warmup = step < args.warmup_steps
        if rows:
            row = rng.choice(rows)
            ids, labels = row['input_ids'], row.get('labels', row['input_ids'])
            actions = {(0, int(t)): labels_ for t, labels_ in row.get('actions', {}).items()}
            kind = 'jsonl'
        else:
            kind = rng.choice(tasks) if args.task == 'mixed' else args.task
            ids, labels, actions, _ = constructed_task(model.config, kind, args.seed+step,
                                                       distance=rng.randrange(2, 12))
        ids = torch.tensor([ids], device=args.device)
        labels = torch.tensor([labels], device=args.device)
        optimizer.zero_grad(set_to_none=True)
        # Warmup samples unlabeled actions but optimises content and explicit event
        # supervision. No imaginary gradient is passed through forced indices.
        output = model(ids, labels=labels, action_labels=actions if warmup else None,
                       teacher_force_actions=warmup)
        if not torch.isfinite(output.loss):
            raise RuntimeError(f'nonfinite objective at step {step}')
        trace = output.discrete_trace
        objective = (trace.task_loss + trace.action_loss + model.config.discrete_value_weight*trace.value_loss
                     if warmup else output.loss)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        record = dict(step=step, phase='warmup' if warmup else 'on_policy', task=kind,
                      task_loss=float(trace.task_loss.detach()), policy_loss=float(trace.policy_loss.detach()),
                      value_loss=float(trace.value_loss.detach()), action_loss=float(trace.action_loss.detach()),
                      grad_norm=float(norm), token_reads=sum(s.token_nodes_read for s in trace.steps[0] if s),
                      route_steps=sum(s.route_steps for s in trace.steps[0] if s),
                      descriptors_read=sum(s.descriptors_read for s in trace.steps[0] if s),
                      tree_nodes_written=sum(s.commits for s in trace.steps[0] if s),
                      index_writes=sum(s.index_writes for s in trace.steps[0] if s),
                      router_calls=sum(s.router_calls for s in trace.steps[0] if s),
                      router_tokens=sum(s.router_tokens for s in trace.steps[0] if s),
                      router_max_context=max((s.router_max_context for s in trace.steps[0] if s), default=0),
                      router_attention_pairs=sum(s.router_attention_pairs for s in trace.steps[0] if s),
                      wall_seconds=time.perf_counter()-started)
        records.append(record)
        if step % 10 == 0 or step+1 == args.steps:
            print(json.dumps(record), flush=True)
    model.save_pretrained(args.output)
    (args.output/'training.json').write_text(json.dumps(records, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
