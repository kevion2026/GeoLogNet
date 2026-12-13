"""Measure what the neuron-level router actually selected, round by round.

The kernel returns only its two heads: the selected edges live inside `MixedGLNKernel.forward`
and are never handed back. That makes the routing topology a claim no one can check, which is not
acceptable for a released model, so this tool attaches a forward hook to `route_score` (called once
per routing round, in order), runs the kernel's own `selection()` on the captured scores, and
reports the shape of the resulting graph.

Shape numbers per round answer four different questions:

* targets per sample    -- how many distinct slots the whole transition's edges land on. Note what this
  is *not*: `topk` returns unique indices, so one source's k edges are distinct destinations by
  construction and say nothing. A value near k while a sample issues symbols x k edges is the collapse.
* receivers (whole batch) -- does every neuron take part, or do some never receive anything?
* top-6 share           -- how concentrated is the incoming traffic?
* self-loop share       -- is the fan-out budget being spent on the sender itself?

The last one is the design failure that would make routing a no-op dressed up as 61.5% more
parameters, and a trained network can reach it without any accuracy loss showing.

Dynamism numbers answer the question the shape numbers cannot: whether the destination *set* depends
on the input at all, which is what routing is supposed to mean.

* destination jaccard   -- mean overlap between two samples' destination sets; 1.0 is a fixed
  backbone rather than a selection, however sharp the score field looks
* receiver entropy / effective receivers -- in-degree spread over ``exp(H)`` slots, so eight hubs and
  twenty near-equal slots stop looking the same once every slot is touched somewhere in the batch
* ``--perturb``         -- erase the magnitude block of every row, re-route, and diff the sets: how
  much of the graph was keyed to the operand values rather than to which slots exist

Any claim that training produced structure needs the untrained arm with the *same* statistic, so
`--untrained` re-probes the released configuration with freshly drawn weights. If concentration or
input-independence appears there too, it is a property of the initialisation and the mechanism; if it
only appears after training, the network chose it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geolognet.mixed_logic import (TRANSITION_CHANNELS, TRANSITION_METADATA,
                                   MixedProofReasoner)
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import coordinates


def batch_of(model: MixedProofReasoner, rows: list) -> tuple:
    """The same tensor the trainer feeds the kernel, stacked once instead of scored one row at a time."""
    coords, metas = [], []
    for row in rows:
        coordinate, metadata = coordinates(model, row, None)
        coords.append(coordinate[0])
        metas.append(metadata[0])
    return torch.stack(coords), torch.stack(metas)


@torch.inference_mode()
def captures(model: MixedProofReasoner, coords: torch.Tensor, metas: torch.Tensor) -> list:
    """Per-round pair scores from a single forward pass, in routing order."""
    kernel = model.gln
    if kernel.route_score is None:
        raise ValueError('this checkpoint was trained with route_rounds=0; nothing to probe')
    found = []

    def score_hook(_module, _inputs, output):
        found.append(output.squeeze(-1).clone())        # [batch, source, destination]

    handle = kernel.route_score.register_forward_hook(score_hook)
    try:
        kernel(coords, metas)
    finally:
        handle.remove()
    if len(found) != model.config.route_rounds:
        raise RuntimeError(f'expected {model.config.route_rounds} captures, got {len(found)}')
    return found


def edges(model: MixedProofReasoner, logits: list) -> list:
    """The edge sets the kernel itself would honour, through the same code path as `forward`."""
    kernel = model.gln
    return [kernel.selection(field, step) for step, field in enumerate(logits)]


def jaccard_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-row Jaccard between two destination sets, each [batch, source, destination]."""
    first, second = a.any(1), b.any(1)
    overlap = (first & second).float().sum(-1)
    union = (first | second).float().sum(-1)
    return overlap / union.clamp(min=1)


def round_metrics(keep: torch.Tensor, logits: torch.Tensor, index: int, slots: int,
    fanout: int) -> dict:
    """One routing round: four shape numbers, three dynamism numbers, two score numbers."""
    pairs = max(int(keep.sum()), 1)                       # an ablated arm can legitimately select nothing
    diagonal = int(keep.diagonal(dim1=-2, dim2=-1).sum())
    incoming = keep.sum(1)                              # per (sample, destination) in-degree
    # Distinct destinations per sample: summing in-degree would just return the fan-out budget.
    touched = incoming > 0                              # [batch, destination]
    counts = touched.float().sum(-1)
    totals = incoming.sum(0)                            # in-degree summed over the batch
    ranked, _ = torch.sort(totals, descending=True)
    head = max(6, slots // 4)
    # Per-sample destination-set overlap across the batch. 1.0 means every input routes to the same
    # slots, i.e. the selection is a fixed sparse backbone no matter what the score field says.
    flat = touched.float()
    hits = flat @ flat.transpose(-1, -2)
    union = counts[:, None] + counts[None, :] - hits
    off = torch.triu(torch.ones_like(union, dtype=torch.bool), diagonal=1) & (union > 0)
    jaccard = float((hits / union.clamp(min=1))[off].mean()) if bool(off.any()) else 1.0
    # Effective receivers: the exponential of the receiver entropy, so a graph that concentrates its
    # in-degree on 8 hubs and one that spreads it over 20 near-equal slots differ even when both
    # leave every slot touched somewhere.
    share = totals.float() / max(pairs, 1)
    entropy = float(-(share[share > 0] * share[share > 0].log()).sum())
    # Near-tied logits would produce concentration without the network expressing a preference:
    # `topk` breaks ties by index, so a flat score field routes everything to the lowest slots.
    ordered = logits.sort(-1, descending=True).values
    return dict(
        round=index,
        pairs=pairs,
        targets_per_sample=round(float(counts.mean()), 2),
        dense_targets=slots,
        receivers_batch=int((totals > 0).sum()),
        batch_indegree=int(pairs),
        top_share=round(float(ranked[:head].sum() / pairs), 3),
        top_n=head,
        self_loop_share=round(diagonal / pairs, 3),
        destination_jaccard=round(jaccard, 3),
        receiver_entropy=round(entropy, 3),
        effective_receivers=round(float(torch.exp(torch.tensor(entropy))), 2),
        logit_std=round(float(logits.std()), 4),
        boundary_gap=round(float((ordered[..., fanout - 1]
            - ordered[..., fanout]).abs().mean()), 5),
    )


@torch.inference_mode()
def probe(model: MixedProofReasoner, coords: torch.Tensor, metas: torch.Tensor) -> list:
    """Capture per-round edge selections from a single forward pass."""
    slots, fanout = model.config.symbols, model.config.route_fanout
    logits = captures(model, coords, metas)
    return [round_metrics(keep, field, index, slots, fanout)
            for index, (field, keep) in enumerate(zip(logits, edges(model, logits)))]


@torch.inference_mode()
def perturbation(model: MixedProofReasoner, coords: torch.Tensor, metas: torch.Tensor) -> list:
    """Route the same transitions with the magnitude block erased, then diff the destination sets.

    A selection that really tracks the input must move when the operand values move, even though the
    set of occupied slots does not. A selection that only echoes the structural channels scores 1.0
    here: that is the hub-collapse failure again, visible in the graph but never in accuracy.
    """
    blank = coords.clone()
    blank[:, :, TRANSITION_CHANNELS:] = 0.
    clean = edges(model, captures(model, coords, metas))
    moved = edges(model, captures(model, blank, metas))
    report = []
    for index, (before, after) in enumerate(zip(clean, moved)):
        values = jaccard_rows(before, after)
        report.append(dict(round=index,
            jaccard=round(float(values.mean()), 3),
            changed_samples=int(((before.any(1) != after.any(1)).any(-1)).sum()),
            samples=int(values.numel())))
    return report


@torch.inference_mode()
def slot_split(model: MixedProofReasoner, trained: list, held: list) -> dict:
    """Ask whether the answer has to be *routed into*, or only read off the state by the head.

    Two splits, because they falsify different things:

    * `union` — is the answer slot reachable anywhere at all in this arm's graph? A pinned topology
      (frozen/random) has a destination set that never grows, so an answer slot outside it cannot be
      written by routing. If accuracy survives there anyway, routing is not carrying the answer.
    * `own` — for the transition in question, does the router actually send into its own answer slot?
      This is the addressing claim: a learned selection should reach the right slot per input, and
      correctness should track that, whereas a fixed backbone reaches the same slots for every input.

    Run on held-out rows: they are the ones a fixed backbone cannot have prepared for.
    """
    coords, metas = batch_of(model, held)
    targets = torch.tensor([int(row['target']) for row in held])
    picked = model.gln(coords, metas).consequent_logits.argmax(-1)
    correct = picked == targets
    rows = torch.arange(len(held))
    # The reference batch widens the union: a slot the arm routes into on *seen* transitions but never
    # on this fold is still inside its graph, which is the question the `union` split asks.
    own_edges = edges(model, captures(model, coords, metas))
    ref_edges = edges(model, captures(model, *batch_of(model, trained)))
    reach = [mine.any(1).any(0) | ref.any(1).any(0) for mine, ref in zip(own_edges, ref_edges)]

    def group(mask: torch.Tensor) -> dict:
        inside, outside = bool(mask.all()), not bool(mask.any())
        return dict(rows=int(mask.sum()), acc=round(float(correct[mask].float().mean()), 3)
            if bool(mask.any()) else None,
            other_rows=int((~mask).sum()),
            other_acc=round(float(correct[~mask].float().mean()), 3) if bool((~mask).any()) else None,
            empty=inside or outside)

    per_round = []
    for index, touched in enumerate(reach):
        in_union = touched[targets]
        routed = own_edges[index][rows, :, targets].any(-1)
        per_round.append(dict(round=index, union=group(in_union), own=group(routed),
            reach_slots=int(touched.sum())))
    anywhere = reach[0].clone()
    for touched in reach[1:]:
        anywhere = anywhere | touched
    overall = group(anywhere[targets])
    return dict(rows=len(held), acc=round(float(correct.float().mean()), 3),
        union=overall, rounds=per_round)



def random_batch(model: MixedProofReasoner, rows: list, seed: int) -> tuple:
    """Uncorrelated inputs, to separate 'the network prefers a few hubs' from 'these inputs are
    near-identical across slots, so the score field is flat and top-k breaks ties by index'."""
    generator = torch.Generator().manual_seed(seed)
    batch, slots = len(rows), model.config.symbols
    width = model.gln.coordinate_width
    coords = torch.randn(batch, slots, width, generator=generator)
    metas = (torch.rand(batch, TRANSITION_METADATA, generator=generator) > 0.5).float()
    return coords, metas


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/algebra-gln-neuron-routing')
    parser.add_argument('--exponents', type=int, default=16)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--untrained', action='store_true',
        help='probe a freshly initialised kernel with the same config instead of the trained one')
    parser.add_argument('--random-inputs', action='store_true',
        help='feed uncorrelated random states instead of task transitions, as a control')
    parser.add_argument('--perturb', action='store_true',
        help='also re-route with the magnitude block erased and report how much of the graph moved')
    parser.add_argument('--slot-split', action='store_true',
        help='split the held-out exponent transitions by whether the answer slot is routed into')
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    folder = Path(args.checkpoint)
    model = MixedProofReasoner.from_pretrained(folder)
    if args.untrained:
        torch.manual_seed(args.seed)
        model = MixedProofReasoner(model.config)
        model.symbol_values = torch.load(folder / 'mixed_logic_model.pt',
                                         map_location='cpu', weights_only=True)['symbol_values']
        model = model.eval()
    model.eval()

    rows, ops, names = build(args.exponents, args.seed, args.held_exponents, args.held_op)
    # Every transition the arm was trained on, legal or not: routing runs on each step the executor
    # takes, and an out-of-domain step is still a real input to the kernel.
    trained = [row for row in rows if row['held'] == 'train']
    legal = sum(bool(row['legal']) for row in trained)
    coords, metas = (random_batch(model, trained, args.seed) if args.random_inputs
                     else batch_of(model, trained))
    rounds = probe(model, coords, metas)

    tag = (' (untrained)' if args.untrained else '') + (' (random inputs)' if args.random_inputs else '')
    if model.config.route_topology != 'learned':
        tag += f" [{model.config.route_topology} topology]"
    cap = model.config.route_inbound_cap
    print(f'{folder.name}{tag}: '
          f'symbols {model.config.symbols}, fanout {model.config.route_fanout}, '
          f'inbound cap {cap if cap else "none"}, '
          f'rounds {model.config.route_rounds}, transitions {len(trained)} ({legal} legal)')
    print(f'{"round":>6} {"targets/sample":>15} {"receivers":>11} {"top-6 in-deg":>14} '
          f'{"self-loop":>10} {"dest jac":>9} {"eff recv":>9} {"logit std":>10} {"cut gap":>9}')
    for item in rounds:
        print(f'{item["round"]:>6} {item["targets_per_sample"]:>10} / {item["dense_targets"]:<4} '
              f'{item["receivers_batch"]:>7} / {item["dense_targets"]:<3} '
              f'{item["top_share"]:>11.3f} ({item["top_n"]}) '
              f'{item["self_loop_share"]:>10.3f} {item["destination_jaccard"]:>9.3f} '
              f'{item["effective_receivers"]:>9.2f} {item["logit_std"]:>10.4f} '
              f'{item["boundary_gap"]:>9.5f}')

    payload = dict(checkpoint=str(folder), untrained=args.untrained,
                   config=dict(symbols=model.config.symbols, route_rounds=model.config.route_rounds,
                               route_fanout=model.config.route_fanout,
                               route_width=model.config.route_width,
                               route_topology=model.config.route_topology,
                               route_topology_seed=model.config.route_topology_seed,
                               route_inbound_cap=model.config.route_inbound_cap,
                               value_channels=model.config.value_channels),
                   transitions=len(trained), legal_transitions=legal, rounds=rounds)
    if args.perturb:
        payload['perturbation'] = perturbation(model, coords, metas)
        first = payload['perturbation'][0]
        print(f'erasing the magnitude block moves the destination set of {first["changed_samples"]} of '
              f'{first["samples"]} transitions in round 0 '
              f'(mean jaccard {first["jaccard"]:.3f})')
    if args.slot_split:
        held = [row for row in rows if row['held'] == 'exponent' and row['legal']
            and row['target'] is not None]
        payload['slot_split'] = slot_split(model, trained, held)
        split = payload['slot_split']

        def pair(group: dict) -> str:
            inside = '   -  ' if group['acc'] is None else f'{group["acc"]:6.3f}'
            outside = '   -  ' if group['other_acc'] is None else f'{group["other_acc"]:6.3f}'
            return (f'{group["rows"]:>4}/{group["rows"] + group["other_rows"]:<4} {inside} '
                    f'{group["other_rows"]:>4}/{group["rows"] + group["other_rows"]:<4} {outside}')

        print(f'held-out exponent transitions: {split["rows"]} legal, accuracy {split["acc"]:.3f}')
        print(f'{"":>7} {"answer slot routed into this round":>38}   {"answer slot anywhere in graph":>37}')
        print(f'{"round":>7} {"n":>5} {"acc":>7} {"n":>5} {"acc":>7}   {"n":>5} {"acc":>7} '
              f'{"n":>5} {"acc":>7} {"slots":>7}')
        for item in split['rounds']:
            print(f'{item["round"]:>7} {pair(item["own"])}   {pair(item["union"])} '
                  f'{item["reach_slots"]:>5} / {model.config.symbols}')
        overall = split['union']
        print(f'{"all":>7} {"":>38}   {pair(overall)}')
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
