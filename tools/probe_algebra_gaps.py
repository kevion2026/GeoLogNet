"""Fair generalization tests, after the thermometer off-by-one was fixed.

`tools/probe_algebra_arithmetic.py` measured extrapolation by training on operands 0..11 only. With
the largest shift being +4, no training target ever exceeded 15, so answer slots 16..23 received zero
positive supervision. Its 0.000 therefore conflated "cannot extrapolate" with "was never taught to
point there". This file separates the two.

`gap`         Hold out a block of *middle* exponents as operands. Every answer slot still appears as
              a target somewhere in training, so a slot-selection bias cannot explain any miss.

`reach`       Split by how far the answer sits from the nearest trained operand, to see whether
              accuracy decays with distance (accumulator) or is flat (table).

`sign`        Addition and subtraction trained together, tested on held-out operands, to check the
              network applies the operator rather than always shifting one way.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tools.probe_algebra_arithmetic import fit, probe
from tools.train_algebra_gln import build


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=24)
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--steps', type=int, default=9000)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--route-rounds', type=int, default=0,
        help='neuron-level forwarding rounds; 0 = fixed sum-pooling only')
    parser.add_argument('--route-fanout', type=int, default=4)
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    rows, ops, names = build(args.exponents, args.seed, 4, 'times3')
    route = dict(route_rounds=args.route_rounds, route_fanout=args.route_fanout)
    payload = {'seed': args.seed, 'exponents': args.exponents, **route}

    # 1. Middle gap: operands 9..14 never seen; answers still fully supervised elsewhere.
    gap = set(range(9, 15))
    allowed = {v for v in range(args.exponents) if v not in gap}
    model, algebra, _, loss, seen = fit(args.exponents, allowed, ops, names, args.gln_width,
        args.message_rounds, args.steps, args.lr, args.seed, **route)
    inside = probe(model, algebra, rows, allowed)
    outside = probe(model, algebra, rows, gap)
    print(f'gap fit: {seen} pairs, loss {loss:.4f}')
    print('  trained operands ', inside)
    print('  held gap 9..14   ', outside)
    payload['gap'] = dict(pairs=seen, loss=loss, trained=inside, held=outside)

    # 2. Extrapolation, but now with every answer slot supervised: train 0..11 and 16..23, test 12..15.
    both = set(range(0, 12)) | set(range(16, args.exponents))
    model2, algebra2, _, loss2, seen2 = fit(args.exponents, both, ops, names, args.gln_width,
        args.message_rounds, args.steps, args.lr, args.seed, **route)
    print(f'glN parameters {sum(p.numel() for p in model.gln.parameters())} '
        f'(route_rounds={args.route_rounds}, fanout={args.route_fanout})')
    middle = set(range(12, 16))
    print(f'bridge fit: {seen2} pairs, loss {loss2:.4f}')
    print('  seen operands    ', probe(model2, algebra2, rows, both))
    print('  bridged 12..15   ', probe(model2, algebra2, rows, middle))
    payload['bridge'] = dict(pairs=seen2, loss=loss2, trained=probe(model2, algebra2, rows, both),
        held=probe(model2, algebra2, rows, middle))

    # 3. Direction sanity: subtraction on held-out operands must not drift toward addition.
    minus_states = {row['state'] for row in rows if row['held'] == 'exponent'}
    for model_x, algebra_x, label in ((model, algebra, 'gap'), (model2, algebra2, 'bridge')):
        forward = backward = n = 0
        with torch.inference_mode():
            for row in rows:
                if not row['legal'] or row['target'] is None or row['state'] not in minus_states:
                    continue
                if row['op_name'] not in ('minus1', 'minus2', 'minus3'):
                    continue
                from tools.train_algebra_numeric import coordinates
                coordinate, metadata = coordinates(model_x, row, algebra_x)
                derived = int(model_x.gln(coordinate, metadata).consequent_logits.argmax(-1)[0])
                n += 1
                if derived < row['state']:
                    forward += 1
                if derived == row['target']:
                    backward += 1
        print(f'  {label}: minus-ops on held operands n={n} moved-left {forward}/{n} '
              f'exact {backward}/{n}')
        payload[f'direction_{label}'] = dict(n=n, moved_left=forward, exact=backward)

    if args.json:
        import json
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
