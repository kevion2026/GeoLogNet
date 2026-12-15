"""Stress the trained mixed-logic models on harder held-out distributions.

Training only ever saw short (3-5 rule) problems over 4-8 premises. This tool loads the saved
checkpoints and re-runs the SAME generated problem sets through every model, so differences come
from the weights rather than the data. Nothing here updates parameters, and the offline labeler
(`chain`) is used only to record what is actually entailed and to assert the generator's intent.

Groups
------
* ``base``       training-difficulty chains, for reference
* ``depth5/7``   derivations longer than any training chain
* ``hops1..8``   one bucket per hop count (``--depths``), so a length curve is visible instead of
  being averaged into a single macro number; the legacy ``depth5``/``depth7`` groups keep their own
  seeds and stay in the report so earlier measurements reproduce
* ``distract4``  short chains padded with premises that can never fire
* ``or_chain`` / ``and_chain``  a single rule kind stretched to five hops
* ``tight_positives`` training-difficulty positives under a ``max_reads`` cap, which shows how
  many reads a proof needs instead of whether a generous budget can grind it out
* ``dead_needed_reads`` positives that consumed a needed rule before it could fire; because a read
  is permanent, this is the mechanism that makes a long chain unprovable, reported per bucket

``--extra NAME=DIR`` scores an older checkpoint on exactly the same generated groups, so an old run
and a new one can be compared without regenerating the problems.

python -m tools.eval_mixed_logic --output docs/measurements/mixed-logic-stress-20261212.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from geolognet import ATOM, LogicNode, MixedProofReasoner
from tools.train_mixed_logic import build_problem, chain, evaluate

REPORT_KEYS = ('n', 'strict_success', 'clean_success', 'positive_recall', 'false_proof_rate',
    'proved', 'negative_stops', 'negative_errors', 'budget_exhausted', 'control_errors',
    'refused_backtracks', 'reads',
    'route_actions', 'descriptor_reads', 'rounds', 'rejections')


def group(seed, count, **kwargs):
    """Balanced problems, each labelled by the least-fixed-point checker before use."""
    rng = random.Random(seed)
    rows = []
    for index in range(count):
        problem = build_problem(random.Random(rng.randrange(2**31)), kwargs.get('family', 'mixed'),
            kwargs['depth'], kwargs.get('distractors', 0), index % 2 == 0)
        if chain(*problem)[3] != (index % 2 == 0):
            raise AssertionError(f'generator disagreed with the offline label in group {seed}')
        rows.append(problem)
    if len({(tuple(nodes), goal) for nodes, goal in rows}) != count:
        raise AssertionError(f'duplicate problems in group {seed}')
    return rows


def goal_cone(nodes, goal):
    """Indices of the rules that can appear in any derivation of ``goal``.

    A superset on purpose: it also names rules that compete for the same conclusion, which is what
    a premature read of one of them costs the run.
    """
    producers, pending, rules = {}, [goal], set()
    for index, node in enumerate(nodes):
        producers.setdefault(node.consequent, []).append(index)
    while pending:
        for index in producers.get(pending.pop(), ()):
            if index in rules or nodes[index].kind == ATOM:
                continue
            rules.add(index)
            pending.extend(nodes[index].antecedents)
    return rules


def dead_needed_rounds(attempts, needed):
    """Rounds at which a rule the goal needs was read while it could not fire.

    Kept separate from ``dead_reads`` so the counting rule can be tested without a trained model.
    """
    return [row['round'] for row in attempts if row['address'] in needed and not row['applicable']]


def dead_reads(model, problems, device):
    """Positive runs that read a needed rule before it could fire, permanently losing it.

    ``RecurrentPropagationFramework.advance`` consumes a premise on every read, rejected ones
    included, so one premature read of a needed rule is enough to make the goal unprovable in that
    run. This counts the mechanism behind the length failures instead of adding another score.
    """
    runs, ruined, dead, first = 0, 0, 0, []
    model.to(device).eval()
    for nodes, goal in problems:
        if not chain(nodes, goal)[3]:
            continue
        hits = dead_needed_rounds(model.reason(nodes, goal).trace.attempts, goal_cone(nodes, goal))
        runs += 1
        dead += len(hits)
        if hits:
            ruined += 1
            first.append(min(hits))
    n = runs or 1
    return dict(runs=runs, runs_with_dead_needed_read=ruined, rate=round(ruined/n, 4),
        dead_reads_per_run=round(dead/n, 3),
        mean_first_round=round(sum(first)/len(first), 2) if first else None)


def run(model, problems, device):
    value = evaluate(model, problems, device)
    return {key: value[key] for key in REPORT_KEYS}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--checkpoints', type=Path, default=Path('outputs/mixed-logic-20261212'))
    parser.add_argument('--ablation', type=Path,
        default=Path('outputs/mixed-logic-roles-ablation-20261212'))
    parser.add_argument('--seeds', type=int, nargs='*', default=(0, 1, 2))
    parser.add_argument('--count', type=int, default=60)
    parser.add_argument('--depths', type=int, nargs='*', default=tuple(range(1, 9)),
        help='per-hop-count groups, so length extrapolation is reported bucket by bucket')
    parser.add_argument('--extra', nargs='*', default=(),
        help='additional checkpoints scored on the same groups, as NAME=DIR')
    parser.add_argument('--tight-reads', type=int, nargs='*', default=(4, 5, 6, 8))
    parser.add_argument('--output', default='')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)

    groups = dict(base=group(11, args.count, depth=3),
        depth5=group(23, args.count, depth=5), depth7=group(37, args.count, depth=7),
        distract4=group(53, args.count, depth=2, distractors=4),
        or_chain=group(67, args.count, depth=5, family='or'),
        and_chain=group(79, args.count, depth=5, family='and'))
    for depth in args.depths:
        # `hops`, not `depth`: the legacy depth5/depth7 groups keep their original seeds so the
        # numbers in docs/mixed-logic-20261212.md still reproduce against them.
        groups[f'hops{depth}'] = group(101+7*depth, args.count, depth=depth)
    report = dict(counts={name: len(rows) for name, rows in groups.items()},
        tight_reads=list(args.tight_reads), depths=list(args.depths), models={})

    entries = [(f'seed-{seed}', args.checkpoints/f'seed-{seed}') for seed in args.seeds]
    entries.append(('ablation-roles-1', args.ablation/'seed-0'))
    for spec in args.extra:
        name, _, path = spec.partition('=')
        entries.append((name, Path(path)))
    for name, path in entries:
        if not (path/'mixed_logic_config.json').is_file():
            print(f'{name}: no checkpoint at {path}, skipped', flush=True)
            continue
        model = MixedProofReasoner.from_pretrained(path)
        roles = model.config.router_roles
        max_reads = model.config.max_reads
        values = {group_name: run(model, rows, device) for group_name, rows in groups.items()}
        positives = [problem for problem in groups['base'] if chain(*problem)[3]]
        tight = {}
        for cap in args.tight_reads:
            model.config.max_reads = cap
            tight[str(cap)] = run(model, positives, device)
        model.config.max_reads = max_reads
        values['tight_positives'] = tight
        values['dead_needed_reads'] = {name: dead_reads(model, groups[name], device)
            for name in ('depth5', 'depth7', 'hops8') if name in groups}
        report['models'][name] = dict(router_roles=roles, results=values)
        print(f'{name} (router_roles={roles}): ' + ' '.join(
            f'{key} {value["strict_success"]:.3f}/{value["clean_success"]:.3f}'
            for key, value in values.items() if 'strict_success' in value), flush=True)
        print(f'{name} dead-needed-rule reads: ' + ' '.join(
            f'{key} rate {value["rate"]:.3f} first_round {value["mean_first_round"]}'
            for key, value in values['dead_needed_reads'].items()), flush=True)

    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(f'wrote {target}')
    return report


if __name__ == '__main__':
    main()
