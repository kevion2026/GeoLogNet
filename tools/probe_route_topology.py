"""Measure what the neuron-level router actually selected, round by round.

The kernel returns only its two heads: the selected edges live inside `MixedGLNKernel.forward`
and are never handed back. That makes the routing topology a claim no one can check, which is not
acceptable for a released model, so this tool attaches forward hooks to `route_score` and
`route_send` (called once per routing round, in order), re-derives the hard top-k mask exactly as
the forward pass does, and reports the shape of the resulting graph.

Four numbers per round answer four different questions:

* targets per sample    -- does a neuron's fan-out actually land on distinct slots?
* receivers (whole batch) -- does every neuron take part, or do some never receive anything?
* top-6 share           -- how concentrated is the incoming traffic?
* self-loop share       -- is the fan-out budget being spent on the sender itself?

The last one is the design failure that would make routing a no-op dressed up as 61.5% more
parameters, and a trained network can reach it without any accuracy loss showing.

The untrained reference is the same configuration with freshly drawn weights. If concentration
appears there too, it is a property of the initialisation and the mechanism; if it only appears
after training, the network chose it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geolognet.mixed_logic import TRANSITION_METADATA, MixedProofReasoner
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
def probe(model: MixedProofReasoner, coords: torch.Tensor, metas: torch.Tensor) -> list:
    """Capture per-round edge selections from a single forward pass."""
    kernel, fanout, slots = model.gln, model.config.route_fanout, model.config.symbols
    if kernel.route_score is None:
        raise ValueError('this checkpoint was trained with route_rounds=0; nothing to probe')
    captured = []

    def score_hook(_module, _inputs, output):
        captured.append(output.squeeze(-1).clone())        # [batch, source, destination]

    def send_hook(_module, _inputs, output):
        captured.append(output.clone())                    # [batch, source, route_width]

    handles = [kernel.route_score.register_forward_hook(score_hook),
               kernel.route_send.register_forward_hook(send_hook)]
    try:
        kernel(coords, metas)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != 2 * model.config.route_rounds:
        raise RuntimeError(f'expected {2 * model.config.route_rounds} captures, got {len(captured)}')

    rounds = []
    for index in range(model.config.route_rounds):
        logits, send = captured[2 * index], captured[2 * index + 1]
        keep = torch.zeros_like(logits, dtype=torch.bool)
        keep.scatter_(-1, logits.topk(min(fanout, slots), -1).indices, True)   # as in forward()
        pairs = int(keep.sum())
        diagonal = int(keep.diagonal(dim1=-2, dim2=-1).sum())
        incoming = keep.sum(1)                              # per (sample, destination) in-degree
        # Distinct destinations per sample: summing in-degree would just return the fan-out budget.
        distinct = (incoming > 0).sum(-1).float()
        totals = incoming.sum(0)                            # in-degree summed over the batch
        ranked, _ = torch.sort(totals, descending=True)
        head = max(6, slots // 4)
        # Near-tied logits would produce concentration without the network expressing a preference:
        # `topk` breaks ties by index, so a flat score field routes everything to the lowest slots.
        ordered = logits.sort(-1, descending=True).values
        boundary_gap = (ordered[..., fanout - 1] - ordered[..., fanout]).abs().mean()
        rounds.append(dict(
            round=index,
            pairs=pairs,
            targets_per_sample=round(float(distinct.mean()), 2),
            dense_targets=slots,
            receivers_batch=int((totals > 0).sum()),
            batch_indegree=int(pairs),
            top_share=round(float(ranked[:head].sum() / pairs), 3),
            top_n=head,
            self_loop_share=round(diagonal / pairs, 3),
            logit_std=round(float(logits.std()), 4),
            boundary_gap=round(float(boundary_gap), 5),
        ))
    return rounds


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
    print(f'{folder.name}{tag}: '
          f'symbols {model.config.symbols}, fanout {model.config.route_fanout}, '
          f'rounds {model.config.route_rounds}, transitions {len(trained)} ({legal} legal)')
    print(f'{"round":>6} {"targets/sample":>15} {"receivers":>11} {"top-6 in-deg":>14} '
          f'{"self-loop":>10} {"logit std":>10} {"cut gap":>9}')
    for item in rounds:
        print(f'{item["round"]:>6} {item["targets_per_sample"]:>10} / {item["dense_targets"]:<4} '
              f'{item["receivers_batch"]:>7} / {item["dense_targets"]:<3} '
              f'{item["top_share"]:>11.3f} ({item["top_n"]}) '
              f'{item["self_loop_share"]:>10.3f} {item["logit_std"]:>10.4f} '
              f'{item["boundary_gap"]:>9.5f}')

    payload = dict(checkpoint=str(folder), untrained=args.untrained,
                   config=dict(symbols=model.config.symbols, route_rounds=model.config.route_rounds,
                               route_fanout=model.config.route_fanout,
                               route_width=model.config.route_width,
                               value_channels=model.config.value_channels),
                   transitions=len(trained), legal_transitions=legal, rounds=rounds)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
