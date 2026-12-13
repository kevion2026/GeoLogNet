"""Matched-budget comparison: fixed sum-pooling vs neuron-level forwarding in the GLN kernel.

The earlier single runs could not tell whether `route_rounds` helps, because held-out accuracy is
non-monotonic in training steps (0.311 at 2000, 0.089 at 5000, 0.933 at 6000 for the same config).
So this driver compares arms *pairwise*: same seed, same alphabet, same width, same step budget, same
data split, and one routing switch is the only difference. Every cell is reported per seed plus a
mean/range so the reader can see whether a gap is larger than the seed spread.

Three switches are worth comparing, and they answer different questions:

* `--route-rounds 0,3` -- does forwarding over symbol rows help at all;
* `--variants learned,frozen,random` -- does it matter *which* destinations each input picks, or only
  that a row aggregates a gated subset of others? `frozen` pins the set the untrained score field
  chose and keeps the gates trainable; `random` pins a set drawn from a uniform permutation. If either
  matches the learned arm, the routing is a fixed sparse backbone with learned weights, not a policy;
* `--inbound-caps 0,2` -- whether a destination-side limit disperses the hub collapse the topology
  probe measures (§7 of the routing report);
* `--incoming-norms none,mean,rms` and `--rewrites gru,bounded` -- whether the selected traffic reaches
  the state at all. `tools/probe_route_rewrite.py` found the published arm delivering 1.2% of it, which
  is why deleting every edge changes nothing on the released checkpoint. These two switches are the fix,
  and they are judged by `tools/ablate_route_selection.py` on the weights they produce (`--save-arms`),
  not by accuracy: an arm that trains perfectly and still ignores its edge set has not been fixed.

`--save-arms DIR` writes every cell's checkpoint under that folder, so a control arm can be probed and
ablated after the fact instead of only being read out at the end of its own run.

Each cell also carries the routing graph itself -- the same statistics `tools/probe_route_topology.py`
reports, trained and untrained at identical seeds -- because an accuracy table alone cannot tell a
learned selection from a frozen one.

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
from tools.probe_route_topology import batch_of, perturbation, probe
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import NumericAlgebra, chain, score, train


def run_cell(exponents, steps, lr, seed, route_rounds, fanout, width, rounds, held_exponents,
    held_op, chain_length, trials, save_to=None, variant='learned', inbound_cap=0,
    measure_topology=True, incoming_norm='none', rewrite='gru', save_dir=None):
    """Train one model and return its held-out numbers plus, for routing arms, its routing graph.

    `save_to` writes the trained checkpoint (config + weights) to that folder, which is how the two
    released algebra models are produced with exactly the recipe measured here. `save_dir` keeps every
    cell under its own arm name so a control or a fixed arm can be probed and ablated afterwards.
    """
    arm = (f'route{route_rounds}/{variant}/cap{inbound_cap}'
           + ('' if (incoming_norm == 'none' and rewrite == 'gru')
              else f'/norm{incoming_norm}/write{rewrite}'))
    if save_dir:
        save_to = str(Path(save_dir)/f'{arm.replace("/", "-")}-seed{seed}-steps{steps}')
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows, ops, names = build(exponents, seed, held_exponents, held_op)
    algebra = NumericAlgebra(exponents, ops, {n: k for n, k, _ in ops}, {n: v for n, _, v in ops})
    config = MixedLogicConfig(symbols=algebra.symbols, gln_width=width, message_rounds=rounds,
        value_channels=algebra.value_channels, symbol_identity=0, route_rounds=route_rounds,
        route_fanout=fanout, route_topology=variant, route_topology_seed=seed,
        route_inbound_cap=inbound_cap, route_incoming_norm=incoming_norm, route_rewrite=rewrite,
        consequent_input=False, commit_predicted=True)
    model = MixedProofReasoner(config).eval()
    model.symbol_values = algebra.values()
    device = next(model.gln.parameters()).device
    subset = [row for row in rows if row['held'] == 'train']
    # The graph is measured on the transitions the arm actually trains on, before and after the same
    # weights see them: an untrained control at a different seed would measure the initialisation, not
    # the arm.
    control = None
    if route_rounds and measure_topology:
        torch.manual_seed(seed)
        fresh = MixedProofReasoner(config).eval()
        fresh.symbol_values = algebra.values()
        control = probe(fresh, *batch_of(fresh, subset))
    train(model, subset, algebra, steps, lr, device, 0)
    legal = {fold: [row for row in rows if row['held'] == fold and row['legal']
        and row['target'] is not None] for fold in ('train', 'exponent', 'op')}
    measured = {fold: score(model, rows_fold, algebra) for fold, rows_fold in legal.items()}
    chains = chain(model, algebra, [chain_length], trials, rng, exponents, ops)
    if save_to:
        Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_to)
    cell = dict(seed=seed, steps=steps, route_rounds=route_rounds, variant=variant,
        inbound_cap=inbound_cap, incoming_norm=incoming_norm, rewrite=rewrite, arm=arm,
        params=sum(p.numel() for p in model.gln.parameters()),
        trained_pairs=len(subset),
        **{f'{fold}_acc': measured[fold]['conclusion'] for fold in measured},
        **{f'{fold}_legal': measured[fold]['legality'] for fold in measured},
        held_n=measured['exponent']['pairs'],
        chain=chains[chain_length]['chain'])
    if route_rounds and measure_topology:
        coords, metas = batch_of(model, subset)
        cell['topology'] = probe(model, coords, metas)
        cell['topology_untrained'] = control
        cell['perturbation'] = perturbation(model, coords, metas)
    return cell


def summarise(cells, steps):
    """Per-arm means over seeds, with the seed range kept visible next to every mean."""
    summary = {}
    for arm in sorted({cell['arm'] for cell in cells}):
        group = [cell for cell in cells if cell['arm'] == arm and cell['steps'] == steps]
        if not group:
            continue
        held = [cell['exponent_acc'] for cell in group]
        chains = [cell['chain'] for cell in group]
        fitted = [cell['train_acc'] for cell in group]
        summary[arm] = dict(params=group[0]['params'], seeds=len(group), train_mean=round(mean(fitted), 3),
            mean=round(mean(held), 3), low=round(min(held), 3), high=round(max(held), 3),
            chain_mean=round(mean(chains), 3), chain_low=round(min(chains), 3),
            chain_high=round(max(chains), 3),
            spread=round(max(max(held) - min(held), max(chains) - min(chains)), 3))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exponents', type=int, default=20)
    parser.add_argument('--gln-width', type=int, default=48)
    parser.add_argument('--message-rounds', type=int, default=3)
    parser.add_argument('--route-fanout', type=int, default=4)
    parser.add_argument('--route-rounds', default='0,3', help='forwarding rounds to compare')
    parser.add_argument('--variants', default='learned',
        help='destination-set policies for the routing arm: learned, frozen, random')
    parser.add_argument('--inbound-caps', default='0',
        help='destination-side in-degree limits for the routing arm; 0 = uncapped')
    parser.add_argument('--incoming-norms', default='none',
        help='how the destination aggregate is scaled before the context MLP: none, mean, rms')
    parser.add_argument('--rewrites', default='gru',
        help="how the context writes back into a slot: gru (published) or bounded")
    parser.add_argument('--save-arms', default='',
        help='write every cell checkpoint into this folder, named after its arm')
    parser.add_argument('--steps', default='1500,3500')
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--chain-length', type=int, default=8)
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--no-topology', action='store_true',
        help='skip the per-round routing graph (one forward pass per arm, trained and untrained)')
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)

    step_grid = [int(v) for v in args.steps.split(',') if v.strip()]
    seed_grid = [int(v) for v in args.seeds.split(',') if v.strip()]
    round_grid = [int(v) for v in args.route_rounds.split(',') if v.strip()]
    variants = [v for v in args.variants.split(',') if v.strip()]
    caps = [int(v) for v in args.inbound_caps.split(',') if v.strip()]
    norms = [v for v in args.incoming_norms.split(',') if v.strip()]
    writes = [v for v in args.rewrites.split(',') if v.strip()]
    cells = []
    for steps in step_grid:
        for route_rounds in round_grid:
            for variant in (variants if route_rounds else ['learned']):
                for cap in (caps if route_rounds else [0]):
                    for norm in (norms if route_rounds else ['none']):
                        for write in (writes if route_rounds else ['gru']):
                            for seed in seed_grid:
                                cell = run_cell(args.exponents, steps, args.lr, seed, route_rounds,
                                    args.route_fanout, args.gln_width, args.message_rounds,
                                    args.held_exponents, args.held_op, args.chain_length,
                                    args.trials, variant=variant, inbound_cap=cap,
                                    incoming_norm=norm, rewrite=write, save_dir=args.save_arms,
                                    measure_topology=not args.no_topology)
                                cells.append(cell)
                                graph = (f' receivers {cell["topology"][0]["receivers_batch"]}/'
                                         f'{cell["topology"][0]["dense_targets"]} '
                                         f'jac {cell["topology"][0]["destination_jaccard"]:.3f}'
                                         if cell.get('topology') else '')
                                print(f'steps={steps:>5} {cell["arm"]:<34} seed={seed} '
                                    f'params={cell["params"]:>6} held={cell["exponent_acc"]:.3f} '
                                    f'(n={cell["held_n"]}) train={cell["train_acc"]:.3f} '
                                    f'op={cell["op_acc"]:.3f} chain{args.chain_length}='
                                    f'{cell["chain"]:.3f}{graph}', flush=True)

    print('\nmean over seeds (held-out exponent accuracy / chain):')
    all_summary = {}
    for steps in step_grid:
        summary = summarise(cells, steps)
        all_summary[str(steps)] = summary
        for arm, value in summary.items():
            print(f'  steps={steps:>5} {arm:<34} held {value["mean"]:.3f} '
                f'range [{value["low"]:.3f}, {value["high"]:.3f}]  '
                f'chain {value["chain_mean"]:.3f} range [{value["chain_low"]:.3f}, '
                f'{value["chain_high"]:.3f}]  train {value["train_mean"]:.3f}  '
                f'params {value["params"]}', flush=True)

    for steps in step_grid:
        summary = all_summary[str(steps)]
        arms = sorted(summary)
        if len(arms) < 2:
            continue
        base = 'route3/learned/cap0' if 'route3/learned/cap0' in summary else arms[0]
        for arm in arms:
            if arm == base:
                continue
            for key, label in (('mean', 'held'), ('chain_mean', 'chain')):
                gap = summary[arm][key] - summary[base][key]
                spread = max(summary[arm]['spread'], summary[base]['spread'])
                # A single seed has no spread by construction, so "above noise" would be vacuous.
                verdict = ('  -> not decidable from one seed'
                    if min(summary[arm]['seeds'], summary[base]['seeds']) < 2 else
                    ('  -> within noise' if abs(gap) <= spread else '  -> above noise'))
                print(f'steps={steps}: {label} {arm} - {base} = {gap:+.3f}   '
                    f'(seed spread {spread:.3f}, {summary[arm]["seeds"]} seeds){verdict}')

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(dict(exponents=args.exponents,
            gln_width=args.gln_width, message_rounds=args.message_rounds,
            route_fanout=args.route_fanout, lr=args.lr, held_exponents=args.held_exponents,
            chain_length=args.chain_length, trials=args.trials, route_rounds=round_grid,
            variants=variants, inbound_caps=caps, incoming_norms=norms, rewrites=writes,
            save_arms=args.save_arms or None, cells=cells, summary=all_summary), indent=2,
            ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
