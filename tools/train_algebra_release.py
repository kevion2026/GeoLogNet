"""Train and export the two algebra checkpoints distributed in ``checkpoints/``.

Why this exists as a separate script rather than a flag on the comparison driver: the shipped
weights have to be reproducible from a documented recipe, and the reader needs to know that the
numbers quoted in the README come from exactly these files. The two arms differ in one field.

  * ``algebra-gln-dense`` — ``route_rounds=0``. The GLN core pools its neurons densely, and the only
    place that decides which neuron talks to which is the auxiliary Transformer router outside it.
    This is the previous generation.
  * ``algebra-gln-neuron-routing`` — ``route_rounds=3``. Each neuron itself decides where to forward,
    through a learned pair score and a hard top-``route_fanout`` selection, with no normalisation
    across destinations. Still no attention: the pair is concatenated, never multiplied.

Both arms see the same alphabet, the same 88 training transitions, the same 34 held-out exponent
transitions, the same step budget and the same seed, so any difference in the report below is the
routing mechanism and nothing else.

Usage (from ``dist-geolognet``, with the repository root on PYTHONPATH):

    ../.venv/Scripts/python.exe -m tools.train_algebra_release
    ../.venv/Scripts/python.exe -m tools.train_algebra_release --seed 1 --checkpoints .tmp/scratch
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch

from tools.compare_algebra_routing import run_cell

ARMS = (('algebra-gln-dense', 0), ('algebra-gln-neuron-routing', 3))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, default=Path('checkpoints'),
        help='folder to write the two released models into')
    parser.add_argument('--json', type=Path,
        default=Path('docs/measurements/algebra-release-checkpoints-20261213.json'),
        help='where to record the measured numbers for these exact weights')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--exponents', type=int, default=16)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--route-fanout', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--chain-length', type=int, default=8)
    parser.add_argument('--trials', type=int, default=20)
    args = parser.parse_args(argv)

    recipe = dict(exponents=args.exponents, steps=args.steps, lr=args.lr, seed=args.seed,
        width=args.gln_width, rounds=args.message_rounds, held_exponents=args.held_exponents,
        held_op=args.held_op, chain_length=args.chain_length, trials=args.trials)
    report = dict(recipe=dict(recipe, route_fanout=args.route_fanout),
        environment=dict(python=platform.python_version(), torch=torch.__version__,
            device='cpu', platform=platform.platform()),
        arms=[])

    for name, route_rounds in ARMS:
        folder = args.checkpoints / name
        print(f'training {name} (route_rounds={route_rounds}) seed={args.seed} '
            f'steps={args.steps} ...', flush=True)
        cell = run_cell(save_to=folder, route_rounds=route_rounds, fanout=args.route_fanout,
            **recipe)
        cell['name'] = name
        cell['folder'] = str(folder)
        cell['config'] = json.loads((folder / 'mixed_logic_config.json').read_text(encoding='utf-8'))
        report['arms'].append(cell)
        print(f'  {name}: params={cell["params"]} train={cell["train_acc"]:.3f} '
            f'held={cell["exponent_acc"]:.3f} (n={cell["held_n"]}) '
            f'chain{args.chain_length}={cell["chain"]:.3f} -> {folder}', flush=True)

    dense, routed = report['arms']
    report['delta'] = dict(held=round(routed['exponent_acc'] - dense['exponent_acc'], 3),
        chain=round(routed['chain'] - dense['chain'], 3),
        params=routed['params'] - dense['params'])
    print(f"\ndelta (neuron routing - dense): held {report['delta']['held']:+.3f}  "
        f"chain{args.chain_length} {report['delta']['chain']:+.3f}  "
        f"params +{report['delta']['params']}")

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('wrote', args.json)
    return 0


if __name__ == '__main__':
    sys.exit(main())
