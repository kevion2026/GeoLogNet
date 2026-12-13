"""Train the GLN core to produce algebraic transitions from *magnitude*, not from a name.

Why this file exists
--------------------
`tools/train_algebra_gln.py` gave each symbol a learned identity embedding and the result was a
lookup table: an MLP on the same one-hot encoding scored 1.000 on training pairs and 0.000 on
held-out exponents. A free embedding carries no arithmetic structure, so succeeding on this task
would have proven memorisation, nothing more.

Here the per-symbol identity is a *fixed thermometer* of the symbol's numeric value. Slot e gets
`1` in channels 0..e, so "how big is this symbol" is readable as a count rather than as a name. The
network now has to produce the target magnitude from the operand magnitude and the operator
magnitude, then point at the slot whose thermometer matches it. Held-out exponents are the whole
point: they were never seen as an operand during training.

The conclusion channel stays hidden and predictions stay the network's own, so nothing is echoed.
Arithmetic legality (does e+k overflow the domain) is checked outside the network on purpose -- the
question under test is who performs the transformation, not who owns a bounds table.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from geolognet.mixed_logic import AND_RULE, Knowledge, LogicNode, MixedLogicConfig, \
    MixedProofReasoner
from tools.algebra_transfer import Op
from tools.train_algebra_gln import build, step


def thermometer(value: int, width: int) -> list:
    """Count code with *exactly* `value` ones: bits 0..value-1.

    Using `index <= value` gives v+1 ones, so summing operand counts yields (e+1)+(k+1)=e+k+2 while
    the correct slot carries e+k+1 -- a guaranteed +1 overshoot. The held-out error spectrum showed
    exactly that bias (every miss at +1 or +2, never negative), which is why this is strict.
    """
    return [1.0 if index < value else 0.0 for index in range(width)]


class NumericAlgebra:
    """Symbol layout: states 0..E-1, then one slot per operation, then a discard slot."""

    def __init__(self, exponents: int, ops: list, kinds: dict, magnitudes: dict):
        self.exponents = exponents
        self.ops = ops
        self.kinds = sorted({kind for _, kind, _ in ops})
        self.max_amount = max(abs(amount) for _, _, amount in ops)
        self.magnitude_width = self.max_amount + 1
        self.value_channels = exponents + self.magnitude_width + len(self.kinds)
        self.names = {name: exponents + index for index, (name, _, _) in enumerate(ops)}
        self.symbols = exponents + len(ops) + 1
        self.table = {name: (kind, amount) for name, kind, amount in ops}

    def values(self) -> torch.Tensor:
        """[symbols, value_channels], constant: this is the *meaning* of each symbol."""
        rows = torch.zeros(self.symbols, self.value_channels)
        for state in range(self.exponents):
            rows[state, :self.exponents] = torch.tensor(thermometer(state, self.exponents))
        for name, letter in self.names.items():
            kind, amount = self.table[name]
            offset = self.exponents
            rows[letter, offset:offset + self.magnitude_width] = torch.tensor(
                thermometer(abs(amount), self.magnitude_width))
            rows[letter, offset + self.magnitude_width + self.kinds.index(kind)] = 1.0
        return rows


def coordinates(model: MixedProofReasoner, row: dict, algebra: NumericAlgebra):
    """Real executor tensor, conclusion channel absent, plus the fixed magnitude block."""
    state = Knowledge(frozenset({row['state'], row['op']}), goal=row['state'])
    node = LogicNode(AND_RULE, (row['state'], row['op']), row['state'])
    coords, metadata = model.transition_inputs(state, node)
    return coords, metadata


def tensorise(model, rows, algebra, device):
    coords, metas, targets, legal = [], [], [], []
    for row in rows:
        coordinate, metadata = coordinates(model, row, algebra)
        coords.append(coordinate[0])
        metas.append(metadata[0])
        targets.append(row['target'] if row['legal'] else 0)
        legal.append(float(row['legal']))
    return (torch.stack(coords).to(device), torch.stack(metas).to(device),
            torch.tensor(targets, device=device), torch.tensor(legal, device=device))


@torch.inference_mode()
def score(model, rows, algebra):
    hit = seen = legal_hit = 0
    for row in rows:
        coordinate, metadata = coordinates(model, row, algebra)
        out = model.gln(coordinate, metadata)
        if bool(out.applicable_logits.argmax(-1)[0]) == row['legal']:
            legal_hit += 1
        if not row['legal']:
            continue
        seen += 1
        hit += int(int(out.consequent_logits.argmax(-1)[0]) == row['target'])
    return dict(pairs=seen, conclusion=round(hit / seen, 3) if seen else 0.0,
        legality=round(legal_hit / max(len(rows), 1), 3))


def train(model, rows, algebra, steps, lr, device, report_every=0):
    coords, metas, targets, legal = tensorise(model, rows, algebra, device)
    index = torch.tensor([row['legal'] for row in rows], dtype=torch.bool, device=device)
    optim = torch.optim.Adam(model.gln.parameters(), lr=lr)
    ce = torch.nn.functional.cross_entropy
    loss = torch.tensor(0.0)
    for tick in range(1, steps + 1):
        model.gln.train()
        out = model.gln(coords, metas)
        loss = 0.5 * torch.nn.functional.binary_cross_entropy_with_logits(
            out.applicable_logits[:, 1], legal)
        if index.any():
            loss = loss + ce(out.consequent_logits[index], targets[index])
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.gln.parameters(), 1.0)
        optim.step()
        if report_every and tick % report_every == 0:
            model.gln.eval()
            with torch.inference_mode():
                hit = int((model.gln(coords, metas).consequent_logits.argmax(-1)[index]
                    == targets[index]).sum())
            print(f'  step {tick:>5} loss {float(loss.detach()):.4f} fit {hit}/{int(index.sum())}',
                flush=True)
        model.gln.eval()
    return float(loss.detach())


@torch.inference_mode()
def chain(model, algebra, lengths, trials, rng, exponents, ops):
    """Network-only forward chaining: the next operand is whatever GLN said, not a Python value."""
    names = algebra.names
    results = {}
    for length in lengths:
        whole = 0
        first_mistake = []
        for _ in range(trials):
            value = rng.randrange(exponents)
            clean = True
            for position in range(length):
                # Only ops that are legal at the current value, so a trial really attempts `length`
                # transformations instead of ending early on an out-of-domain move.
                legal_names = [name for name in names
                    if step(value, Op(name, algebra.table[name][0], algebra.table[name][1],
                            family='pow'), exponents) is not None]
                if not legal_names:
                    break
                name = rng.choice(legal_names)
                row = dict(state=value, op=names[name], op_name=name)
                kind, amount = algebra.table[name]
                truth = step(value, Op(name, kind, amount, family='pow'), exponents)
                coordinate, metadata = coordinates(model, row, algebra)
                derived = int(model.gln(coordinate, metadata).consequent_logits.argmax(-1)[0])
                if derived != truth:
                    first_mistake.append(position)
                    clean = False
                    break
                value = truth
            whole += int(clean)
        results[length] = dict(chain=round(whole / trials, 3),
            mean_first_mistake=round(sum(first_mistake) / len(first_mistake), 2)
                if first_mistake else None)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=24)
    parser.add_argument('--held-exponents', type=int, default=4)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--identity', type=int, default=0, help='extra learned embedding, 0 = pure value')
    parser.add_argument('--route-rounds', type=int, default=0,
        help='neuron-level forwarding rounds, attention-free; 0 = fixed sum-pooling only')
    parser.add_argument('--route-fanout', type=int, default=4, help='targets each neuron may forward to')
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--chain-lengths', default='4,8,16')
    parser.add_argument('--trials', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--report-every', type=int, default=500)
    parser.add_argument('--output', default='')
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows, ops, name_map = build(args.exponents, args.seed, args.held_exponents, args.held_op)
    kinds = {name: kind for name, kind, _ in ops}
    magnitudes = {name: amount for name, _, amount in ops}
    algebra = NumericAlgebra(args.exponents, ops, kinds, magnitudes)

    config = MixedLogicConfig(symbols=algebra.symbols, gln_width=args.gln_width,
        message_rounds=args.message_rounds, value_channels=algebra.value_channels,
        symbol_identity=args.identity, route_rounds=args.route_rounds,
        route_fanout=args.route_fanout, consequent_input=False, commit_predicted=True)
    model = MixedProofReasoner(config).eval()
    model.symbol_values = algebra.values()
    device = next(model.gln.parameters()).device

    trained_rows = [row for row in rows if row['held'] == 'train']
    folds = {fold: [row for row in rows if row['held'] == fold]
        for fold in ('train', 'exponent', 'op')}
    legal = {fold: [row for row in subset if row['legal']] for fold, subset in folds.items()}
    print(f'{args.exponents} states, value width {algebra.value_channels}, '
        f'{sum(p.numel() for p in model.gln.parameters())} GLN parameters, '
        f'{len(trained_rows)} pairs trained')

    fresh = MixedProofReasoner(config).eval()
    fresh.symbol_values = algebra.values()
    print('untrained: ' + ' '.join(f'{fold} {score(fresh, subset, algebra)["conclusion"]:.3f}'
        for fold, subset in legal.items()), flush=True)

    final = train(model, trained_rows, algebra, args.steps, args.lr, device, args.report_every)
    print(f'final loss {final:.4f}', flush=True)

    measured = {fold: score(model, subset, algebra) for fold, subset in legal.items()}
    for fold, result in measured.items():
        print(f'  {fold:<9} conclusion {result["conclusion"]:.3f}  legality {result["legality"]:.3f} '
            f'n={result["pairs"]}', flush=True)
    lengths = [int(v) for v in args.chain_lengths.split(',') if v.strip()]
    chains = chain(model, algebra, lengths, args.trials, rng, args.exponents, ops)
    for length, result in chains.items():
        print(f'  chain {length:>3} hops  {result["chain"]:.3f}  '
            f'first mistake at {result["mean_first_mistake"]}', flush=True)

    if args.output:
        Path(args.output).mkdir(parents=True, exist_ok=True)
        torch.save(model.gln.state_dict(), Path(args.output) / 'gln.pt')
    payload = dict(seed=args.seed, config=dict(symbols=algebra.symbols,
        value_channels=algebra.value_channels, gln_width=args.gln_width,
        message_rounds=args.message_rounds, symbol_identity=args.identity,
        consequent_input=False, commit_predicted=True),
        params=sum(p.numel() for p in model.gln.parameters()), steps=args.steps, lr=args.lr,
        final_loss=final, untrained={fold: score(fresh, subset, algebra)
            for fold, subset in legal.items()},
        folds=measured, chains=chains)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
