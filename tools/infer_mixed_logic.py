"""Run formalised AND/OR problems through trained mixed-logic checkpoints.

The parser only builds ``LogicNode`` values; entailment is never looked up, and no read order or
hint is passed to the model. ``budget_exhausted`` and ``not_proved`` are reported as they are.
Every rule takes exactly two antecedents, so `C>D` is not expressible yet and `A&B>C` is.

python -m tools.infer_mixed_logic outputs/mixed-logic-20261212/seed-0 --problem 'A;B;A&B>C;C&D>E;?E:'
python -m tools.infer_mixed_logic outputs/mixed-logic-20261212/seed-0 --problem 'A;A&B>C;?C:' --problem 'A;A|B>C;?C:'
python -m tools.infer_mixed_logic outputs/mixed-logic-20261212/seed-0 outputs/mixed-logic-roles-ablation-20261212/seed-0 \
    --problem 'A;B;A&B>C;?C:' --output docs/measurements/mixed-logic-probes-20261212.json
"""
import argparse
import json
import re
from pathlib import Path

import torch

from geolognet import AND_RULE, ATOM, LogicNode, MixedProofReasoner, OR_RULE
from geolognet.mixed_logic import ROUTE_INCOMING_NORMS

KIND_NAMES = {ATOM: 'atom', AND_RULE: 'and', OR_RULE: 'or'}


def symbol(text):
    if len(text) != 1 or not 'A' <= text <= 'Z':
        raise ValueError(f'expected an A-Z symbol, got {text!r}')
    return ord(text)-65


def parse(text):
    """`A;B;A&B>C;C&D>E;?E:` -> (nodes, goal). `A|B>C` is the disjunction form."""
    parts = [part for part in ''.join(text.split()).rstrip(':').split(';') if part]
    if len(parts) < 2 or not parts[-1].startswith('?'):
        raise ValueError('expected premises then ?goal, e.g. A;B;A&B>C;?C:')
    nodes = []
    for premise in parts[:-1]:
        match = re.fullmatch(r'([A-Z])', premise)
        if match:
            nodes.append(LogicNode(ATOM, (), symbol(match.group(1))))
            continue
        match = re.fullmatch(r'([A-Z])([&|])([A-Z])>([A-Z])', premise)
        if not match:
            raise ValueError(f'invalid premise: {premise!r}')
        left, operator, right, consequent = match.groups()
        nodes.append(LogicNode(AND_RULE if operator == '&' else OR_RULE,
            (symbol(left), symbol(right)), symbol(consequent)))
    return nodes, symbol(parts[-1][1:])


def run_one(model, text):
    nodes, goal = parse(text)
    result = model.reason(nodes, goal)
    trace = result.trace
    return dict(problem=text, goal=chr(65+goal), status=result.status,
        goal_in_known=goal in result.knowledge.known,
        known=''.join(chr(65+value) for value in sorted(result.knowledge.known)),
        node_count=len(nodes), reads=trace.reads, route_actions=trace.route_actions,
        descriptor_reads=trace.descriptor_reads, rounds=trace.rounds,
        backtracks=trace.backtracks,
        rejections=sum(1 for attempt in trace.attempts if not attempt['applicable']),
        derived=[dict(kind=KIND_NAMES[row['kind']], added=[chr(65+value) for value in row['added']],
            sources=row['sources'], step=row['created_step']) for row in trace.derived])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('checkpoints', type=Path, nargs='+')
    parser.add_argument('--problem', action='append', required=True)
    parser.add_argument('--output', type=Path)
    # Depth and out-degree of the forwarding kernel are free on a `learned` checkpoint: every round
    # reuses the same five modules, so these only change how far the stored weights are walked.
    parser.add_argument('--route-rounds', type=int, default=None,
        help='override the checkpoint round count (learned kernels only; no new parameters)')
    parser.add_argument('--route-fanout', type=int, default=None,
        help='override how many destinations each neuron may forward to (learned kernels only)')
    parser.add_argument('--route-incoming-norm', choices=ROUTE_INCOMING_NORMS, default=None,
        help='override how the incoming aggregate is scaled before the context MLP')
    parser.add_argument('--route-inbound-cap', type=int, default=None,
        help='override how many senders a destination keeps')
    args = parser.parse_args()
    torch.set_num_threads(1)

    overrides = dict(route_rounds=args.route_rounds, route_fanout=args.route_fanout,
        route_incoming_norm=args.route_incoming_norm, route_inbound_cap=args.route_inbound_cap)
    overrides = {name: value for name, value in overrides.items() if value is not None}

    models = {}
    for checkpoint in args.checkpoints:
        model = MixedProofReasoner.from_pretrained(checkpoint, **overrides)
        rows = [run_one(model, text) for text in args.problem]
        # Several checkpoints are usually named seed-0, so the parent directory keeps them apart.
        models[f'{checkpoint.parent.name}/{checkpoint.name}'] = rows if len(args.problem) > 1 else rows[0]
    payload = models if len(args.checkpoints) > 1 else models[next(iter(models))]

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
        print(f'wrote {args.output}')
    else:
        print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    main()
