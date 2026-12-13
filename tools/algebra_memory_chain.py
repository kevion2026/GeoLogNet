"""Chain algebraic transitions with the running state held in the lemma ledger, not in a variable.

The numeric result in `docs/algebra-gln-numeric-20261213.md` was produced by a loop that kept the
current exponent in a Python local. That dodges the project's own claim: the memory block is what
makes a long chain possible. Here every derived symbol is certified into a `LemmaLedger`, and the
next operand is *read back out of the ledger* -- the store is the only place the chain state lives.

Both modes run side by side so the cost difference is visible: the ledger path additionally pays for
hierarchy/commit traffic, and eviction is what eventually bounds the chain.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from geolognet.memory import HierarchicalMemory, SparseGraphConfig
from geolognet.mixed_logic import AND_RULE, Knowledge, MixedLogicConfig, MixedProofReasoner
from geolognet.mixed_memory import Lemma, LemmaLedger, MixedMemoryConfig
from tools.algebra_transfer import Op
from tools.probe_algebra_arithmetic import fit
from tools.train_algebra_gln import build, step
from tools.train_algebra_numeric import coordinates


def legal_op(algebra, value, exponents, rng):
    """Pick an operation that is actually applicable at `value`, so hop counts mean what they say."""
    names = [name for name in algebra.names
        if step(value, Op(name, algebra.table[name][0], algebra.table[name][1], family='pow'),
                exponents) is not None]
    return rng.choice(names) if names else None


@torch.inference_mode()
def chain_python(model, algebra, hops, trials, rng, exponents):
    """Reference: state kept in a local variable."""
    whole = 0
    lengths = []
    for _ in range(trials):
        value = rng.randrange(exponents)
        position = 0
        for position in range(hops):
            name = legal_op(algebra, value, exponents, rng)
            if name is None:
                break
            kind, amount = algebra.table[name]
            truth = step(value, Op(name, kind, amount, family='pow'), exponents)
            if truth is None:
                break
            coordinate, metadata = coordinates(model, dict(state=value, op=algebra.names[name]), algebra)
            derived = int(model.gln(coordinate, metadata).consequent_logits.argmax(-1)[0])
            if derived != truth:
                break
            value = derived
        lengths.append(position + 1)
        whole += int(lengths[-1] >= hops)
    return dict(reach=round(whole / trials, 3), mean_hops=round(sum(lengths) / len(lengths), 2))


@torch.inference_mode()
def chain_memory(model, algebra, hops, trials, rng, exponents, memory_config):
    """Experimental: the ledger is the only carrier of chain state."""
    whole = 0
    lengths = []
    stats = []
    for _ in range(trials):
        ledger = LemmaLedger(memory_config, HierarchicalMemory(SparseGraphConfig(),
            capacity=memory_config.capacity))
        start = rng.randrange(exponents)
        ledger.record(Lemma(symbol=start, kind=AND_RULE, premises=(start, start), rule_id=-1,
            segment=0, position=0))
        reached = 0
        for position in range(hops):
            # Read the current operand back out of memory instead of keeping it locally.
            value = list(ledger.lemmas.values())[-1].symbol
            name = legal_op(algebra, value, exponents, rng)
            if name is None:
                break
            kind, amount = algebra.table[name]
            truth = step(value, Op(name, kind, amount, family='pow'), exponents)
            if truth is None:
                break
            coordinate, metadata = coordinates(model, dict(state=value, op=algebra.names[name]), algebra)
            derived = int(model.gln(coordinate, metadata).consequent_logits.argmax(-1)[0])
            if derived != truth:
                break
            ledger.record(Lemma(symbol=derived, kind=AND_RULE, premises=(value, algebra.names[name]),
                rule_id=algebra.names[name], segment=0, position=position + 1))
            reached = position + 1
        lengths.append(reached + 1)
        whole += int(reached + 1 >= hops)
        stats.append(ledger.stats())
    merged = {key: round(sum(item.get(key, 0) for item in stats) / len(stats), 2)
        for key in stats[0]}
    return dict(reach=round(whole / trials, 3),
        mean_hops=round(sum(lengths) / len(lengths), 2), memory=merged)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=24)
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--hops', default='4,8,16,32')
    parser.add_argument('--trials', type=int, default=30)
    parser.add_argument('--capacity', type=int, default=0, help='0 = MixedMemoryConfig default')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows, ops, names = build(args.exponents, args.seed, 4, 'times3')
    allowed = {row['state'] for row in rows if row['held'] == 'train'}
    model, algebra, rows, loss, seen = fit(args.exponents, allowed, ops, names, args.gln_width,
        args.message_rounds, args.steps, args.lr, args.seed)
    print(f'trained on {seen} pairs, loss {loss:.4f}')

    memory_config = MixedMemoryConfig(capacity=args.capacity) if args.capacity else MixedMemoryConfig()
    results = {}
    for hops in [int(v) for v in args.hops.split(',') if v.strip()]:
        plain = chain_python(model, algebra, hops, args.trials, random.Random(args.seed + 1), args.exponents)
        stored = chain_memory(model, algebra, hops, args.trials, random.Random(args.seed + 1),
            args.exponents, memory_config)
        results[hops] = dict(variable=plain, ledger=stored)
        print(f'{hops:>3} hops  variable reach {plain["reach"]:.3f} (mean {plain["mean_hops"]})   '
            f'ledger reach {stored["reach"]:.3f} (mean {stored["mean_hops"]})', flush=True)
        print(f'        ledger stats {stored["memory"]}', flush=True)

    if args.json:
        import json
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(seed=args.seed, steps=args.steps,
            pairs=seen, params=sum(p.numel() for p in model.gln.parameters()),
            capacity=memory_config.capacity, results=results), indent=2, ensure_ascii=False),
            encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
