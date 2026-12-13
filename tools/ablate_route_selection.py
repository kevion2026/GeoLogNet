"""Is the routing *selection* load-bearing? Intervene on the executed edge set, weights untouched.

`probe_route_topology.py --slot-split` shows a held-out transition's answer slot is rarely a
destination. That is correlation. This cuts the path instead and asks what the numbers do, which is
the only version of the question that can falsify a claim about the mechanism:

* `learned`  -- the released behaviour, for reference
* `none`     -- no edges at all: the per-slot GRU rewrite still fires, it just receives no traffic
* `dense`    -- every pair kept, so what leaves is the sparsity rather than the addressing
* `pinned`   -- one input-independent destination set of the same fan-out: the fixed backbone
* `shuffle`  -- each input gets *another* input's learned set: the slots are the trained ones, the
                pairing to the input is broken. This isolates dynamism proper.
* `random`   -- a set nobody trained, same fan-out
* `/r<k>`    -- run only k routing rounds; k=0 removes the whole block, including the rewrite

`held moved` counts the predictions that differ from the `learned` arm, so an arm that scores the same
can still be distinguished from one that answers the same questions. An arm matching `learned` on both
means the part of the mechanism it removes carries nothing -- which is the acceptance test the
dynamism work has to pass: after an intervention, `none` must become worse than `learned`.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from geolognet.mixed_logic import MixedProofReasoner
from tools.probe_route_topology import batch_of, captures, edges, probe
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import NumericAlgebra, chain, coordinates, score

MODES = ('learned', 'none', 'dense', 'pinned', 'shuffle', 'random')


def set_selection(model: MixedProofReasoner, mode: str, reference: list, seed: int,
    learned_sets: list) -> None:
    """Replace the edge set the kernel honours at inference, leaving every weight in place."""
    kernel = model.gln
    fanout = min(kernel.config.route_fanout, kernel.config.symbols)
    if mode == 'learned':
        kernel.selection = type(kernel).selection.__get__(kernel)
        return
    if mode == 'none':
        kernel.selection = lambda logits, step=0: torch.zeros_like(logits, dtype=torch.bool)
        return
    if mode == 'dense':
        kernel.selection = lambda logits, step=0: torch.ones_like(logits, dtype=torch.bool)
        return
    if mode == 'shuffle':
        # Scoring runs one transition at a time, so "another input's set" cannot be a roll over the
        # batch dimension; it has to walk the captured rows in the same order every time. The walk must
        # also never hand a row its *own* set: advancing the counter by `rows` made a full-batch call --
        # `rows == len(sets)`, which is exactly how `probe` is invoked here -- land on a multiple of the
        # reference length and return the identity, so `shuffle`'s topology columns reported the learned
        # arm. The shift is now always in `1..count-1`, so every row is genuinely mispaired.
        #   * order-independent. One arm runs four measurement loops (`predictions`, `score`, `chain`,
        #     `probe`), so one counter shared by them made every published figure depend on how many
        #     passes happened to run first. `reset` puts each loop back to shift 1.
        count = max(field.shape[0] for field in learned_sets) if learned_sets else 0
        if count < 2:
            raise ValueError('the shuffle arm needs at least two captured rows to mispair against')
        state = {'shift': 0}

        def mispaired(logits, step=0, sets=learned_sets, state=state, count=count):
            field = sets[step]
            state['shift'] = state['shift'] % max(field.shape[0] - 1, 1) + 1
            shift = state['shift']
            return torch.stack([field[(row + shift) % field.shape[0]]
                                for row in range(logits.shape[0])]).contiguous()

        mispaired.reset = lambda: state.update(shift=0)
        kernel.selection = mispaired
        return
    if mode in ('pinned', 'random'):
        masks = []
        drawer = torch.Generator().manual_seed(seed)
        for field in reference:
            picks = (field.mean(0) if mode == 'pinned'
                     else torch.rand(field.shape[1:], generator=drawer))
            mask = torch.zeros(field.shape[1:], dtype=torch.bool)
            mask.scatter_(-1, picks.topk(fanout, -1).indices, True)
            masks.append(mask)
        kernel.selection = lambda logits, step=0, masks=masks: \
            masks[step][None].expand(tuple(logits.shape)).contiguous()
        return
    raise ValueError(mode)


@torch.inference_mode()
def predictions(model: MixedProofReasoner, rows: list) -> list:
    """Predicted answer slot per transition, so arms compare row by row rather than only by rate."""
    picks = []
    for row in rows:
        out = model.gln(*coordinates(model, row, None))
        picks.append(int(out.consequent_logits.argmax(-1)[0]))
    return picks


@torch.inference_mode()
def legality(model: MixedProofReasoner, rows: list) -> float:
    """The other head: does the routed traffic decide whether the rule fires at all?"""
    hit = 0
    for row in rows:
        out = model.gln(*coordinates(model, row, None))
        hit += int(bool(out.applicable_logits.argmax(-1)[0]) == row['legal'])
    return round(hit / max(1, len(rows)), 3)


def run(checkpoint: Path, exponents: int, seed: int, held_exponents: int, held_op: str,
    trials: int) -> dict:
    model = MixedProofReasoner.from_pretrained(checkpoint).eval()
    rows, ops, names = build(exponents, seed, held_exponents, held_op)
    algebra = NumericAlgebra(exponents, ops, {n: k for n, k, _ in ops}, {n: v for n, _, v in ops})
    folds = {fold: [row for row in rows if row['held'] == fold and row['legal']
        and row['target'] is not None] for fold in ('train', 'exponent', 'op')}
    published = model.config.route_rounds
    coords, metas = batch_of(model, folds['train'])
    reference = captures(model, coords, metas)
    learned_sets = edges(model, reference)        # taken before any arm patches `selection`
    targets = [int(row['target']) for row in folds['exponent']]
    result = {'checkpoint': str(checkpoint), 'config': dict(route_rounds=published,
        route_fanout=model.config.route_fanout, route_topology=model.config.route_topology,
        route_inbound_cap=model.config.route_inbound_cap, symbols=model.config.symbols),
        'exponents': exponents, 'seed': seed, 'held_n': len(folds['exponent']), 'arms': {}}
    baseline = None
    print(f'{"arm":>12} {"held":>7} {"op":>7} {"train":>7} {"chain8":>7} {"legal":>7} '
          f'{"dest jac":>9} {"eff recv":>9} {"recv":>5} {"moved":>6}')
    for mode in MODES:
        for rounds in ((published, ) if mode != 'learned' else (published, 2, 1, 0)):
            label = mode if rounds == published else f'{mode}/r{rounds}'

            def rewind(model=model):
                """Each measurement loop starts the `shuffle` walk from the same place, so a published
                column never depends on how many loops ran before it."""
                reset = getattr(model.gln.selection, 'reset', None)
                if reset is not None:
                    reset()

            model.gln.config.route_rounds = rounds
            set_selection(model, mode, reference, seed, learned_sets)
            rewind()
            picks = predictions(model, folds['exponent'])
            rewind()
            numbers = {f'{fold}_acc': score(model, fold_rows, algebra)['conclusion']
                for fold, fold_rows in folds.items()}
            rewind()
            numbers['chain8'] = chain(model, algebra, [8], trials, random.Random(seed),
                exponents, ops)[8]['chain']
            rewind()
            numbers['applicable'] = legality(model, folds['exponent'])
            rewind()
            graph = probe(model, coords, metas)[-1] if rounds else None
            for key, field in (('destination_jaccard', 'destination_jaccard'),
                ('effective_receivers', 'effective_receivers'), ('receivers', 'receivers_batch')):
                numbers[key] = None if graph is None else graph[field]
            numbers['answer_accuracy'] = round(sum(int(p == t) for p, t in zip(picks, targets))
                / max(1, len(picks)), 3)
            numbers['moved'] = None if baseline is None else sum(int(a != b)
                for a, b in zip(picks, baseline))
            baseline = baseline or picks
            result['arms'][label] = numbers
            print(f'{label:>12} {numbers["exponent_acc"]:>7.3f} {numbers["op_acc"]:>7.3f} '
                  f'{numbers["train_acc"]:>7.3f} {numbers["chain8"]:>7.3f} '
                  f'{numbers["applicable"]:>7.3f} {_show(numbers["destination_jaccard"], 9, 3)} '
                  f'{_show(numbers["effective_receivers"], 9, 2)} {_show(numbers["receivers"], 5, 0)} '
                  f'{_show(numbers["moved"], 6, 0)}', flush=True)
    model.gln.config.route_rounds = published
    set_selection(model, 'learned', reference, seed, learned_sets)
    return result


def _show(value, width: int, decimals: int) -> str:
    return f'{value:>{width}.{decimals}f}' if value is not None else f'{"-":>{width}}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/algebra-gln-neuron-routing')
    parser.add_argument('--exponents', type=int, default=16)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--trials', type=int, default=24)
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)
    result = run(Path(args.checkpoint), args.exponents, args.seed, args.held_exponents,
        args.held_op, args.trials)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=2, ensure_ascii=False),
            encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
