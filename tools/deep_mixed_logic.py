"""Drive ``geolognet.mixed_memory`` from the command line: deep chains, per-segment accounting.

Examples
--------
    python -m tools.deep_mixed_logic --hops 8,32,128,256 --json docs\\measurements\\x.json
    python -m tools.deep_mixed_logic --hops 64 --segment 6 --kind or --walk
    python -m tools.deep_mixed_logic --prove problem.json      # {"atoms": [...], "rules": [...], "goal": n}

Every segment is one call into the trained checkpoint, so ``--segment`` trades depth per call against
number of calls: 8 matches the 1-8 hop chain distribution the control head was trained on, and going
below it costs more segments without buying accuracy. ``--break-at`` proves the certificate is real by
deleting one link from the chain: the run must stop and say which premise it could not supply.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from dataclasses import replace
from pathlib import Path

from geolognet.mixed_logic import AND_RULE, OR_RULE, LogicNode, MixedProofReasoner
from geolognet.mixed_memory import (DeepMixedProver, LemmaLedger, MixedMemoryConfig, chain_problem)

KINDS = {'and': AND_RULE, 'or': OR_RULE}


def parse_rules(payload):
    """Accept ``[[kind, left, right, consequent], ...]`` or the ``A;A&B>C;?C:`` text form."""
    if payload and isinstance(payload[0], (list, tuple)):
        return [tuple(int(value) for value in row) for row in payload]
    raise ValueError('rules must be a list of [kind, left, right, consequent] rows')


def problem_from_json(path):
    data = json.loads(io.open(path, encoding='utf-8').read())
    return ([int(v) for v in data['atoms']], parse_rules(data['rules']), int(data['goal']))


def and_tree(depth):
    """Balanced AND tree of the given depth: width grows as 2**depth, so it tests the letter bound."""
    atoms, rules, level, next_symbol = [], [], [], 0
    for _ in range(2 ** depth):
        atoms.append(next_symbol)
        level.append(next_symbol)
        next_symbol += 1
    while len(level) > 1:
        parents = []
        for left, right in zip(level[0::2], level[1::2]):
            rules.append((AND_RULE, left, right, next_symbol))
            parents.append(next_symbol)
            next_symbol += 1
        level = parents
    return atoms, rules, level[0]


def mixed_chain(hops):
    """Alternating AND/OR chain; each OR rule also gets an unused alternative premise."""
    atoms, rules = [0], []
    for step in range(hops):
        kind = AND_RULE if step % 2 == 0 else OR_RULE
        side, conclusion = 2 * step + 2, 2 * step + 3
        atoms.append(side)
        if kind == OR_RULE:
            atoms.append(side + 1000)
        rules.append((kind, conclusion - 2 if step else 0, side, conclusion))
    return atoms, rules, rules[-1][3]


SHAPES = {'chain': lambda n: chain_problem(n, kind=AND_RULE), 'or-chain': lambda n: chain_problem(n,
    kind=OR_RULE), 'tree': and_tree, 'mixed-chain': mixed_chain}


def build_problem(shape, size):
    atoms, rules, goal = SHAPES[shape](size)
    return list(atoms), [tuple(row) for row in rules], goal


def parse_deep_problem(text):
    """``X0&X1>X2; X2|X3>X4; ?X4:`` -> (atoms, rules, goal) over multi-character symbol names.

    ``tools/infer_mixed_logic.py`` reads the same grammar but resolves it to single letters, which caps
    the problem at 26 symbols -- exactly the wall ``mixed_memory`` exists to get around. Here every
    distinct name becomes an arbitrary integer id, so a 40-link chain can be typed out and handed to
    the deep prover.
    """
    tokens, ids = text.replace(';', ' ').replace(':', ' ').split(), {}

    def symbol(name):
        if name not in ids:
            ids[name] = len(ids)
        return ids[name]

    atoms, rules, goal = [], [], None
    for token in tokens:
        if token.startswith('?'):
            goal = symbol(token[1:])
            continue
        if '>' in token:
            left, consequent = token.split('>', 1)
            operator = '&' if '&' in left else ('|' if '|' in left else None)
            if operator is None:
                raise ValueError(f'rule needs two antecedents: {token!r}')
            a, b = left.split(operator, 1)
            if not a or not b or not consequent:
                raise ValueError(f'rule has an empty side: {token!r}')
            rules.append((AND_RULE if operator == '&' else OR_RULE, symbol(a), symbol(b),
                symbol(consequent)))
        elif re.fullmatch(r'[A-Za-z_]\w*', token):
            atoms.append(symbol(token))
        else:
            raise ValueError(f'unrecognised clause: {token!r}')
    if goal is None:
        raise ValueError('the problem needs a goal written as ?SYMBOL:')
    return atoms, rules, goal


def run_one(prover, ledger, atoms, rules, goal, walk=False):
    start = time.perf_counter()
    proof = prover.prove(atoms, rules, goal, ledger=ledger)
    took = time.perf_counter() - start
    cost = proof.cost
    label = f'{len(rules)} rules'
    print(f'  {label:>9}: {proof.status:<13} verified {str(proof.verified):<5} '
        f'lemmas {proof.certified:>5} segments {len(proof.segments):>4} '
        f'reads {cost["reads"]:>6} rounds {cost["rounds"]:>6} routes {cost["route_actions"]:>7} '
        f'{took:6.2f}s')
    if proof.failures:
        print(f'            failures: {proof.failures[:2]}')
    if walk:
        for row in proof.segments:
            print(f'            seg {row.index:>3}: {row.depth} derivations over {row.nodes} nodes / '
                f'{row.letters} letters -> {row.status}, reads {row.reads}, rounds {row.rounds}, '
                f'routes {row.route_actions}, backtracks {row.backtracks}, '
                f'rejections {row.rejections}, peak stack {row.peak_stack}')
    return dict(problem=label, atoms=len(atoms), rules=len(rules), goal=proof.goal,
        status=proof.status, verified=proof.verified, certified=proof.certified,
        segments=len(proof.segments), cost=cost, seconds=round(took, 3),
        memory=dict(proof.memory_stats), failures=proof.failures,
        segment_targets=[row.target for row in proof.segments],
        segment_nodes=[row.nodes for row in proof.segments])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', default='outputs/mixed-logic-depth-control-20261212/seed-0')
    parser.add_argument('--hops', default='8,32,64,128', help='comma separated chain lengths')
    parser.add_argument('--segment', type=int, default=8, help='derivations per segment')
    parser.add_argument('--segment-sweep', help='comma separated budgets to compare, e.g. 1,2,4,8,12')
    parser.add_argument('--max-depth', type=int, default=0, help='0 leaves depth uncapped')
    parser.add_argument('--capacity', type=int, default=8192, help='lemma slots in memory')
    parser.add_argument('--letters', type=int, default=26, help='symbols one segment may occupy')
    parser.add_argument('--kind', choices=sorted(KINDS), default='and')
    parser.add_argument('--shape', choices=sorted(SHAPES), default='chain',
        help='problem family; --hops means depth for tree, hop count otherwise')
    parser.add_argument('--prove', help='JSON file with atoms/rules/goal instead of a generated chain')
    parser.add_argument('--text', help='typed problem, e.g. "X0;X0&X1>X2;X2&X3>X4;?X4:"')
    parser.add_argument('--break-at', type=int, default=-1,
        help='remove one chain link at this hop to check the certificate is load-bearing')
    parser.add_argument('--reuse-ledger', action='store_true',
        help='carry one ledger across every length, so later runs start from stored lemmas')
    parser.add_argument('--walk', action='store_true', help='print per-segment executor detail')
    parser.add_argument('--json', help='write the run table to this path')
    args = parser.parse_args(argv)

    model = MixedProofReasoner.from_pretrained(args.model)
    base = MixedMemoryConfig(segment_hops=args.segment, max_depth=args.max_depth,
        capacity=args.capacity, segment_letters=args.letters)
    print(f'checkpoint {args.model}: {model.config.symbols} symbols, '
        f'theoretical depth at these budgets {base.theoretical_depth()}')
    budgets = ([args.segment] if not args.segment_sweep
        else [int(v) for v in args.segment_sweep.split(',') if v.strip()])
    problems = (['text'] if args.text else ['custom'] if args.prove
        else [v.strip() for v in args.hops.split(',') if v.strip()])

    rows = []
    for budget in budgets:
        config = replace(base, segment_hops=budget)
        prover = DeepMixedProver(model, config)
        # A shared ledger is the point of the design: later lengths start from stored lemmas instead of
        # re-deriving, so cost per extra 20 hops stays flat.
        shared = LemmaLedger(config) if args.reuse_ledger else None
        print(f'[segment_hops={budget}]')
        for hop_text in problems:
            if args.text:
                atoms, rules, goal = parse_deep_problem(args.text)
            elif args.prove:
                atoms, rules, goal = problem_from_json(args.prove)
            else:
                shape = args.shape
                if shape == 'chain' and args.kind == 'or':
                    shape = 'or-chain'
                atoms, rules, goal = build_problem(shape, int(hop_text))
                if 0 <= args.break_at < len(rules):
                    rules = list(rules)
                    rules[args.break_at] = (rules[args.break_at][0], 10 ** 6 + args.break_at,
                        rules[args.break_at][2], rules[args.break_at][3])
            row = run_one(prover, shared, atoms, rules, goal, walk=args.walk)
            row.update(problem=hop_text, segment_hops=budget)
            rows.append(row)

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(model=args.model, budgets=budgets,
            config=vars(base), rows=rows), indent=2), encoding='utf-8')
        print(f'wrote {path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
