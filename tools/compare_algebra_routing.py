"""Matched-budget comparison: fixed sum-pooling vs neuron-level forwarding in the GLN core.

The earlier single runs could not tell whether `route_rounds` helps, because held-out accuracy is
non-monotonic in training steps (0.311 at 2000, 0.089 at 5000, 0.933 at 6000 for the same config).
So this driver compares the two arms *pairwise*: same seed, same alphabet, same width, same step
budget, same data split, and the routing switches are the only difference. Every cell is reported
per seed plus a mean/range so the reader can see whether a gap is larger than the seed spread.

Nothing here is attention: the routing arm scores pairs with an MLP over the two endpoint states and
uses the selected edges unnormalised (see `MixedGLNKernel.forward`). Arithmetic legality still comes
from Python on purpose; the question under test is who produces the transformation.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean

import torch

from geolognet.mixed_logic import MixedLogicConfig, MixedProofReasoner
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import NumericAlgebra, chain, score, train


def run_cell(exponents, steps, lr, seed, route_rounds, fanout, width, rounds, held_exponents,
    held_op, chain_length, trials, save_to=None):
    """Train one model and return its held-out numbers. `route_rounds` is the only variable.

    `save_to` writes the trained checkpoint (config + weights) to that folder, which is how the two
    released algebra models are produced with exactly the recipe measured here.
    """
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows, ops, names = build(exponents, seed, held_exponents, held_op)
    algebra = NumericAlgebra(exponents, ops, {n: k for n, k, _ in ops}, {n: v for n, _, v in ops})
    config = MixedLogicConfig(symbols=algebra.symbols, gln_width=width, message_rounds=rounds,
        value_channels=algebra.value_channels, symbol_identity=0, route_rounds=route_rounds,
        route_fanout=fanout, consequent_input=False, commit_predicted=True)
    model = MixedProofReasoner(config).eval()
    model.symbol_values = algebra.values()
    device = next(model.gln.parameters()).device
    subset = [row for row in rows if row['held'] == 'train']
    train(model, subset, algebra, steps, lr, device, 0)
    legal = {fold: [row for row in rows if row['held'] == fold and row['legal']
        and row['target'] is not None] for fold in ('train', 'exponent', 'op')}
    measured = {fold: score(model, rows_fold, algebra) for fold, rows_fold in legal.items()}
    chains = chain(model, algebra, [chain_length], trials, rng, exponents, ops)
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_to)
    return dict(seed=seed, steps=steps, route_rounds=route_rounds,
        params=sum(p.numel() for p in model.gln.parameters()),
        trained_pairs=len(subset),
        **{f'{fold}_acc': measured[fold]['conclusion'] for fold in measured},
        **{f'{fold}_legal': measured[fold]['legality'] for fold in measured},
        held_n=measured['exponent']['pairs'],
        chain=chains[chain_length]['chain'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=20)
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--route-fanout', type=int, default=4)
    parser.add_argument('--steps', default='1500,3500')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--chain-length', type=int, default=8)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    step_grid = [int(v) for v in args.steps.split(',') if v.strip()]
    seed_grid = [int(v) for v in args.seeds.split(',') if v.strip()]
    cells = []
    for steps in step_grid:
        for route_rounds in (0, 3):
            for seed in seed_grid:
                cell = run_cell(args.exponents, steps, args.lr, seed, route_rounds,
                    args.route_fanout, args.gln_width, args.message_rounds, args.held_exponents,
                    args.held_op, args.chain_length, args.trials)
                cells.append(cell)
                print(f'steps={steps:>5} route={route_rounds} seed={seed} '
                    f'params={cell["params"]:>6} held={cell["exponent_acc"]:.3f} '
                    f'(n={cell["held_n"]}) train={cell["train_acc"]:.3f} '
                    f'op={cell["op_acc"]:.3f} chain{args.chain_length}={cell["chain"]:.3f}',
                    flush=True)

    print('\nmean over seeds (held-out exponent accuracy):')
    summary = {}
    for steps in step_grid:
        for route_rounds in (0, 3):
            group = [c for c in cells if c['steps'] == steps and c['route_rounds'] == route_rounds]
            values = [c['exponent_acc'] for c in group]
            chains = [c['chain'] for c in group]
            summary[(steps, route_rounds)] = dict(mean=round(mean(values), 3),
                low=round(min(values), 3), high=round(max(values), 3),
                chain_mean=round(mean(chains), 3), params=group[0]['params'])
            print(f'  steps={steps:>5} route={route_rounds}  held {summary[(steps, route_rounds)]["mean"]:.3f}'
                f'  range [{min(values):.3f}, {max(values):.3f}]  '
                f'chain {mean(chains):.3f}  params {group[0]["params"]}', flush=True)

    for steps in step_grid:
        a = summary[(steps, 0)]['mean']
        b = summary[(steps, 3)]['mean']
        spread = max(summary[(steps, 0)]['high'] - summary[(steps, 0)]['low'],
            summary[(steps, 3)]['high'] - summary[(steps, 3)]['low'])
        print(f'steps={steps}: route3 - route0 = {b - a:+.3f}   (seed spread {spread:.3f})'
            f'{"  -> within noise" if abs(b - a) <= spread else "  -> above noise"}')

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(exponents=args.exponents,
            gln_width=args.gln_width, message_rounds=args.message_rounds,
            route_fanout=args.route_fanout, lr=args.lr, held_exponents=args.held_exponents,
            chain_length=args.chain_length, trials=args.trials, cells=cells,
            summary={f'{k[0]}-{k[1]}': v for k, v in summary.items()}), indent=2,
            ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
