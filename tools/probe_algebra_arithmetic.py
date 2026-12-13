"""Is the numeric GLN doing arithmetic, or interpolating a table?

Two discriminating tests, run on one trained checkpoint:

`errors`   Distribution of (predicted - true) on held-out operands. A memorised table has no reason
           to be wrong by exactly one; an accumulator that crosses a thermometer boundary does.

`extrapolate`  Train on the low half of the number line only, then test operands *larger than every
           operand seen*. Interpolation cannot answer those; a learned e -> e+k rule can.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import torch

from geolognet.mixed_logic import MixedLogicConfig, MixedProofReasoner
from tools.train_algebra_gln import build, step
from tools.train_algebra_numeric import NumericAlgebra, coordinates, train


def fit(exponents, allowed, ops, names, width, rounds, steps, lr, seed, report=0,
        route_rounds=0, route_fanout=4):
    """Train on rows whose state is inside `allowed`, return model plus the algebra layout."""
    rows, _, _ = build(exponents, seed, 4, 'times3')
    algebra = NumericAlgebra(exponents, ops, {n: k for n, k, _ in ops}, {n: v for n, _, v in ops})
    config = MixedLogicConfig(symbols=algebra.symbols, gln_width=width,
        message_rounds=rounds, value_channels=algebra.value_channels, symbol_identity=0,
        route_rounds=route_rounds, route_fanout=route_fanout,
        consequent_input=False, commit_predicted=True)
    model = MixedProofReasoner(config).eval()
    model.symbol_values = algebra.values()
    subset = [row for row in rows if row['legal'] and row['target'] is not None
        and row['state'] in allowed and row['op_name'] != 'times3']
    loss = train(model, subset, algebra, steps, lr, next(model.gln.parameters()).device, report)
    return model, algebra, rows, loss, len(subset)


@torch.inference_mode()
def probe(model, algebra, rows, wanted):
    offsets = collections.Counter()
    hit = seen = 0
    for row in rows:
        if not row['legal'] or row['target'] is None or row['state'] not in wanted:
            continue
        if row['op_name'] == 'times3':
            continue
        coordinate, metadata = coordinates(model, row, algebra)
        derived = int(model.gln(coordinate, metadata).consequent_logits.argmax(-1)[0])
        seen += 1
        hit += int(derived == row['target'])
        if derived != row['target']:
            offsets[derived - row['target']] += 1
    return dict(n=seen, acc=round(hit / seen, 3) if seen else 0.0,
        offsets=dict(sorted(offsets.items())),
        worst=dict(sorted(offsets.items(), key=lambda kv: -kv[1])[:3]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=24)
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    rows, ops, names = build(args.exponents, args.seed, 4, 'times3')

    # 1. Interpolation-free held-out operands, same as the training tool but with the error spectrum.
    allowed = {row['state'] for row in rows if row['held'] == 'train'}
    model, algebra, rows, loss, seen = fit(args.exponents, allowed, ops, names, args.gln_width,
        args.message_rounds, args.steps, args.lr, args.seed)
    held = {row['state'] for row in rows if row['held'] == 'exponent'}
    inside = {value for value in range(args.exponents) if value not in held}
    print(f'interpolation fit: {seen} pairs trained, loss {loss:.4f}')
    print('  seen operands  ', probe(model, algebra, rows, inside))
    print('  held operands  ', probe(model, algebra, rows, held))

    # 2. Extrapolation: the network has never been given an operand above the training ceiling.
    ceiling = args.exponents // 2
    low = set(range(ceiling))
    high = set(range(ceiling, args.exponents))
    model2, algebra2, rows2, loss2, seen2 = fit(args.exponents, low, ops, names, args.gln_width,
        args.message_rounds, args.steps, args.lr, args.seed)
    print(f'extrapolation fit: operands 0..{ceiling - 1} only, {seen2} pairs, loss {loss2:.4f}')
    print('  trained range ', probe(model2, algebra2, rows2, low))
    print('  unseen bigger ', probe(model2, algebra2, rows2, high))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
