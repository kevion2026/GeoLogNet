"""Train a GLN core that *produces* algebraic transformations instead of echoing them.

Why this file exists
--------------------
The clause-language transfer experiment (`tools/algebra_transfer.py`) could not attribute algebra to
the network: `transition_inputs` handed the conclusion symbol to the GLN as an input channel, and
`infer` committed the rule's own `node.consequent`, using the model's prediction only as a veto. The
conclusion head was therefore a copier -- and because the core is permutation-equivariant over
symbols (no positional or identity parameter anywhere), it had no way to name a conclusion at all.

What changes here
-----------------
With ``symbol_identity > 0``, ``consequent_input = False`` and ``commit_predicted = True``:

* every symbol slot carries a learned identity vector, so "which letter is this" is an input;
* the conclusion channel is gone, so the correct answer appears nowhere in the network's input;
* the executor commits the symbol the network emits.

Arithmetic legality and the final verdict stay in Python -- the tool is allowed to *check* the
algebra, it is no longer allowed to *supply* it. Training supervises two things on
exponent-law pairs ``x^e --op--> x^e'``: the conclusion head (which letter is ``e'``) and the
applicability head (is this step even legal). Evaluation then asks the only question that matters:
does the network get transitions it was never trained on right, and can it roll a chain forward
using only its own outputs.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch

from geolognet.mixed_logic import AND_RULE, ATOM, LogicNode, Knowledge, MixedLogicConfig, \
    MixedProofReasoner
from tools.algebra_transfer import Op

PLUS = [('plus1', 'plus', 1), ('plus2', 'plus', 2), ('plus3', 'plus', 3), ('plus4', 'plus', 4)]
MINUS = [('minus1', 'minus', 1), ('minus2', 'minus', 2), ('minus3', 'minus', 3)]
TIMES = [('times2', 'times', 2), ('times3', 'times', 3)]


def universe(exponents: int):
    """Letters ``0..exponents-1`` are the states ``x^e``; the rest are the licensed operations."""
    ops = PLUS + MINUS + TIMES
    names = {name: exponents + index for index, (name, _, _) in enumerate(ops)}
    return ops, names, exponents + len(ops) + 1


def step(exponent: int, op: Op, exponents: int):
    """The tool's job: what the arithmetic says, or ``None`` when the step is out of the domain."""
    moved = op.pow_apply(exponent)
    return moved if moved is not None and 0 <= moved < exponents else None


def build(exponents: int, seed: int, held_exponents: int, held_op: str):
    """Every (state, op) pair, labelled legal/illegal, split by generalisation probe."""
    ops, names, _ = universe(exponents)
    rng = random.Random(seed)
    rows = []
    for value in range(exponents):
        for name, kind, amount in ops:
            operation = Op(name, kind, amount, family='pow')
            moved = step(value, operation, exponents)
            rows.append(dict(state=value, op=names[name], op_name=name, kind=kind, amount=amount,
                legal=moved is not None, target=moved,
                held='op' if name == held_op else ('exponent' if value % held_exponents == 1 else 'train')))
    rng.shuffle(rows)
    return rows, ops, names


def coordinates(model, row):
    """Build the exact tensor the executor would feed, with the conclusion channel absent."""
    state = Knowledge(frozenset({row['state'], row['op']}), goal=row['state'])
    node = LogicNode(AND_RULE, (row['state'], row['op']), row['state'])  # consequent is never read
    return model.transition_inputs(state, node)


def dataset(model, rows, device):
    coords, metas, targets, legal = [], [], [], []
    for row in rows:
        coordinate, meta = coordinates(model, row)
        coords.append(coordinate[0])
        metas.append(meta[0])
        targets.append(row['target'] if row['legal'] else 0)
        legal.append(float(row['legal']))
    return (torch.stack(coords), torch.stack(metas), torch.tensor(targets, device=device),
            torch.tensor(legal, device=device))


def train(model, rows, steps: int, lr: float, device, report_every: int = 0):
    coords, metas, targets, legal = dataset(model, rows, device)
    index = torch.tensor([row['legal'] for row in rows], dtype=torch.bool, device=device)
    trainable = [p for p in model.gln.parameters() if p.requires_grad]
    optim = torch.optim.Adam(trainable, lr=lr)
    for tick in range(1, steps + 1):
        model.gln.train()
        out = model.gln(coords, metas)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            out.applicable_logits[:, 1], legal)
        if index.any():
            loss = loss + torch.nn.functional.cross_entropy(out.consequent_logits[index],
                targets[index])
        optim.zero_grad()
        loss.backward()
        optim.step()
        if report_every and tick % report_every == 0:
            print(f'  step {tick:>4} loss {float(loss):.4f}', flush=True)
    model.gln.eval()
    return float(loss.detach())


@torch.inference_mode()
def score(model, rows):
    """Conclusion accuracy on legal pairs, plus legality accuracy on all pairs."""
    hit = seen = legal_hit = 0
    for row in rows:
        coordinate, meta = coordinates(model, row)
        out = model.gln(coordinate, meta)
        legal = bool(out.applicable_logits.argmax(-1)[0])
        legal_hit += int(legal == row['legal'])
        if not row['legal']:
            continue
        seen += 1
        hit += int(int(out.consequent_logits.argmax(-1)[0]) == row['target'])
    return dict(pairs=seen, conclusion=(hit / seen if seen else 0.0),
        legality=legal_hit / max(len(rows), 1))


@torch.inference_mode()
def rollout(model, exponents, names, ops, lengths, trials, rng):
    """Chain forward using *only* the network's own conclusions, checked against Python."""
    slots = {name: letter for name, letter in names.items()}
    table = {name: (kind, amount) for name, kind, amount in ops}
    results = {}
    for length in lengths:
        whole, cells, counts = 0, 0, []
        for _ in range(trials):
            value = rng.randrange(exponents)
            order = [rng.choice(list(slots)) for _ in range(length)]
            clean = True
            for name in order:
                kind, amount = table[name]
                row = dict(state=value, op=slots[name])
                truth = step(value, Op(name, kind, amount, family='pow'), exponents)
                coordinate, meta = coordinates(model, row)
                derived = int(model.gln(coordinate, meta).consequent_logits.argmax(-1)[0])
                cells += 1
                if derived == truth:
                    counts.append(1)
                else:
                    counts.append(0)
                    clean = False
                    break
                value = truth
            whole += int(clean)
        results[length] = dict(chain=round(whole / trials, 3), step=round(
            sum(counts) / max(len(counts), 1), 3))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--exponents', type=int, default=24, help='states x^0 .. x^(n-1)')
    parser.add_argument('--identity', type=int, default=16, help='symbol identity width')
    parser.add_argument('--gln-width', type=int, default=32)
    parser.add_argument('--message-rounds', type=int, default=2)
    parser.add_argument('--held-exponents', type=int, default=4, help='one held fold every k states')
    parser.add_argument('--held-op', default='times3', help='operation withheld entirely')
    parser.add_argument('--steps', type=int, default=900)
    parser.add_argument('--lr', type=float, default=8e-3)
    parser.add_argument('--chain-lengths', default='4,8,16,32')
    parser.add_argument('--trials', type=int, default=40)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default='outputs/algebra-gln')
    parser.add_argument('--json', default='docs/measurements/algebra-gln-train.json')
    parser.add_argument('--report-every', type=int, default=0)
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    config = MixedLogicConfig(symbols=max(26, args.exponents + 12), gln_width=args.gln_width,
        message_rounds=args.message_rounds, symbol_identity=args.identity,
        consequent_input=False, commit_predicted=True)
    model = MixedProofReasoner(config).eval()
    rows, ops, names = build(args.exponents, args.seed, args.held_exponents, args.held_op)
    legal_rows = [row for row in rows if row['legal']]
    folds = {fold: [row for row in rows if row['held'] == fold]
        for fold in ('train', 'exponent', 'op')}
    print(f'{args.exponents} states, {len(ops)} operations, {len(legal_rows)} legal pairs, '
        f'{sum(p.numel() for p in model.gln.parameters())} GLN parameters '
        f'(identity width {args.identity}, conclusion channel hidden)')

    fresh = MixedProofReasoner(config).eval()
    baseline = {fold: score(fresh, fold_rows) for fold, fold_rows in folds.items()}
    print('untrained control: ' + ' '.join(
        f'{fold} {baseline[fold]["conclusion"]:.3f}' for fold in folds), flush=True)

    trained = train(model, folds['train'], args.steps, args.lr,
        next(model.gln.parameters()).device, args.report_every)
    print(f'final loss {trained:.4f}', flush=True)

    measured = {fold: score(model, fold_rows) for fold, fold_rows in folds.items()}
    lengths = [int(v) for v in args.chain_lengths.split(',') if v.strip()]
    chains = rollout(model, args.exponents, names, ops, lengths, args.trials, rng)
    for fold in ('train', 'exponent', 'op'):
        print(f'  held-{fold:<9} pairs {measured[fold]["pairs"]:>4} | conclusion '
            f'{measured[fold]["conclusion"]:.3f} | legality {measured[fold]["legality"]:.3f} '
            f'(untrained {baseline[fold]["conclusion"]:.3f})', flush=True)
    for length in lengths:
        print(f'  chain {length:>2}: all-steps-correct {chains[length]["chain"]:.3f} | per-step '
            f'{chains[length]["step"]:.3f}', flush=True)

    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder / f'seed-{args.seed}')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(config=asdict(config),
            exponents=args.exponents, legal_pairs=len(legal_rows), trained=len(folds['train']),
            steps=args.steps, lr=args.lr, seed=args.seed, params=sum(
                p.numel() for p in model.gln.parameters()), untrained=baseline, held=measured,
            chains=chains), indent=2), encoding='utf-8')
        print(f'wrote {args.json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
