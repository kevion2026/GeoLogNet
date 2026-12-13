"""Does the traffic the router selects actually *reach the state*?

`ablate_route_selection.py` answers this end-to-end: delete every edge and the released routing
checkpoint keeps all 34 held-out answers. That says the selection carries nothing, but not *where*
it is lost, and the fix depends on the answer. The suspect is the handoff into the rewrite:

    gates = sigmoid(logits) * keep                  # unnormalised, one gate per kept edge
    incoming = (gates * send).sum(1)                # up to `symbols` terms, so scale grows with in-degree
    incoming = normalise(incoming)                  # route_incoming_norm: none | mean | rms (mixed_logic)
    routed = route_ctx(incoming || metadata)        # [B,S,w]
    hidden = route_update(cat(hidden, routed), hidden)   # a GRUCell

`incoming` sums over every source, so with 26 slots its magnitude is an order of magnitude above the
`hidden` it is concatenated with. A GRUCell reads `sigmoid` of that product for its reset/update gates
and `tanh` for the candidate: once the pre-activations are large, `z -> {0,1}` and `n -> {+1,-1}`, so
the new state is a *sign pattern* that the traffic's magnitude cannot move. That is the degenerate
case this probe measures rather than assumes.

Three numbers per routing round. `fed` is whatever the write rule actually reads beyond the state: the
raw context for the GRU, `tanh(context)` for the bounded rule.

* **gate saturation** -- fraction of update-gate activations outside (0.02, 0.98) and of candidate
  activations inside (0.98, 1). Near-total saturation means the rewrite has become a lookup table.
* **transmission** -- RMS of the fed signal's *traffic-dependent* part, the difference between routing
  normally and routing with every edge deleted, i.e. `RMS(fed - fed_no_traffic)`.
* **delivery** -- the same difference measured *after* the write, `RMS(delta_h - delta_h_no_traffic)`,
  divided by transmission. Delivery near 0 means the block updates each slot from itself and the
  selected traffic dies at the gate; delivery near 1 means it survives into the state.

On the released checkpoint (`docs/measurements/route-rewrite-released-20261213.json`): fed/hidden
43.2-53.9, update gates 43-52% extreme, candidates 41-44% saturated, **delivery 0.012** in all three
rounds, and 0 of 88 training answers move when every edge is deleted. Scale alone is not the whole
story: amplifying `route_ctx` 100x on *untrained* weights leaves the logits responsive to the edge set
(`outputs/scan-write-transmission-20261213.py`), so the insensitivity is something training does, not
something the magnitude forces at initialisation.

Accuracy is never the point of this tool: an arm can train perfectly and still route nothing into the
state, which is exactly what the released checkpoint does.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from geolognet.mixed_logic import MixedGLNKernel, MixedProofReasoner
from tools.probe_route_topology import batch_of
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import coordinates

EPS = 1e-6


def gru_gates(cell: torch.nn.GRUCell, x: torch.Tensor, h: torch.Tensor):
    """The three gate fields of one GRUCell step, recomputed from the module's own weights.

    PyTorch orders the rows of `weight_ih`/`weight_hh` as (reset, input/update, new/candidate) and
    updates as ``h' = (1 - z) * n + z * h``, with the candidate reading the reset gate as
    ``n = tanh(W_in x + b_in + r * (W_hn h + b_hn))``. The two halves are kept apart here because
    that one term is the only place ``r`` appears: summing them first would double-count it.
    """
    w = cell.hidden_size
    xpart = x @ cell.weight_ih.T + cell.bias_ih
    hpart = h @ cell.weight_hh.T + cell.bias_hh
    r = torch.sigmoid(xpart[:, :w] + hpart[:, :w])
    z = torch.sigmoid(xpart[:, w:2 * w] + hpart[:, w:2 * w])
    n = torch.tanh(xpart[:, 2 * w:] + r * hpart[:, 2 * w:])
    return r, z, n


class Trace:
    """One forward pass, captured round by round through hooks on the routing submodules.

    Works on both write rules. `gru` hands [state || context] to a GRUCell and its output is the new
    state; `bounded` reads the state through `route_accept` and adds a gated, `tanh`-bounded term, so
    the module hook gives the gate rather than the state and the write is reconstructed from it. Either
    way `fed` is what the rule actually reads beyond the state: the raw context for the GRU, the
    bounded context for the gated rule.
    """

    def __init__(self, kernel: MixedGLNKernel):
        self.kernel, self.rounds = kernel, []
        self.gru = kernel.route_update is not None

    def __enter__(self):
        self.handles = [
            self.kernel.route_send.register_forward_hook(
                lambda _m, inputs, _o: self.rounds.append({'hidden': inputs[0].clone()})),
            self.kernel.route_score.register_forward_hook(self._score),
            self.kernel.route_ctx.register_forward_hook(
                lambda _m, inputs, out: self._mid(inputs[0], out)),
            (self.kernel.route_update if self.gru else self.kernel.route_accept)
            .register_forward_hook(self._close),
        ]
        return self

    def __exit__(self, *_exc):
        for handle in self.handles:
            handle.remove()

    def _score(self, _module, _inputs, logits):
        field = logits.squeeze(-1)
        self.rounds[-1]['logits'] = field.clone()
        # Hooks fire in call order, so route_send opened this round and route_score closes the
        # selection: reading both from the same pass is the thing the earlier probe got wrong.
        self.rounds[-1]['keep'] = self.kernel.selection(field, len(self.rounds) - 1)

    def _mid(self, ctx_in, routed):
        record = self.rounds[-1]
        record['routed'] = routed.clone()
        record['aggregate'] = ctx_in.clone()      # what `route_ctx` read, metadata columns included
        record['fed'] = routed.clone() if self.gru else torch.tanh(routed)

    def _close(self, _module, inputs, output):
        record = self.rounds[-1]
        if self.gru:
            record['new'] = output.reshape(record['routed'].shape).clone()
        else:
            gate = torch.sigmoid(output)
            record['accept'] = gate
            record['new'] = inputs[0] + gate * record['fed']


@torch.inference_mode()
def collect(model: MixedProofReasoner, coords, metas, delete: bool) -> list:
    """Run the kernel once, optionally with the executed edge set replaced by nothing."""
    kernel = model.gln
    original = kernel.selection
    if delete:
        kernel.selection = lambda logits, step=0: torch.zeros_like(logits, dtype=torch.bool)
    try:
        with Trace(kernel) as trace:
            kernel(coords, metas)
    finally:
        kernel.selection = original
    return trace.rounds


def rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt())


@torch.no_grad()
def summarise(kernel: MixedGLNKernel, with_traffic: list, without: list) -> list:
    out = []
    for index, (round_, quiet) in enumerate(zip(with_traffic, without)):
        keep, logits = round_['keep'], round_['logits']
        gates = torch.sigmoid(logits) * keep
        send = kernel.route_send(round_['hidden'])       # [batch, slots, route_width]
        incoming = (gates.unsqueeze(-1) * send[:, :, None, :]).sum(1)
        # `route_incoming_norm` rescales that sum between the aggregation and the context MLP, so the
        # recomputed sum is not what `route_ctx` read whenever the switch is not `none`. Take the value
        # off the module's own input (metadata columns stripped) and keep the raw sum beside it.
        aggregate, incoming_sum = round_['aggregate'][..., :incoming.shape[-1]], incoming
        hidden, routed, new = round_['hidden'], round_['routed'], round_['new']
        stats = {}
        if index + 1 < len(with_traffic):
            # The bounded rule's `new` is assembled from the hook rather than read from a module output,
            # so prove it describes the state the kernel actually carries into the next round.
            stats['state_carried_forward_max_abs'] = round(float(
                (new - with_traffic[index + 1]['hidden']).abs().max()), 6)
        if kernel.route_update is not None:
            _, z, n = gru_gates(kernel.route_update,
                torch.cat((hidden.flatten(0, 1), routed.flatten(0, 1)), -1), hidden.flatten(0, 1))
            # The gate fields are recomputed by hand, so prove they describe this module before any
            # number derived from them is trusted: the reconstruction must match the GRU's own output.
            stats['gate_reconstruction_max_abs'] = round(float(((1 - z) * n + z
                * hidden.flatten(0, 1) - new.flatten(0, 1)).abs().max()), 6)
            stats['update_gate_extreme'] = round(float(((z < 0.02) | (z > 0.98)).float().mean()), 3)
            stats['candidate_saturated'] = round(float((n.abs() > 0.98).float().mean()), 3)
        else:
            accept = round_['accept']
            stats['accept_gate_extreme'] = round(float(((accept < 0.02)
                | (accept > 0.98)).float().mean()), 3)
            stats['context_tanh_saturated'] = round(float((routed.abs() > 3.0).float().mean()), 3)
        delta = (new - hidden).flatten(0, 1)
        delta_quiet = (quiet['new'] - quiet['hidden']).flatten(0, 1)
        carrier = (round_['fed'] - quiet['fed']).flatten(0, 1)
        delivered = (delta - delta_quiet).flatten(0, 1)
        out.append(dict(
            rewrite='gru' if kernel.route_update is not None else 'bounded',
            gate_mass_per_slot=round(float(gates.sum(1).mean()), 3),
            in_degree=round(float(keep.sum(1).float().mean()), 3),
            incoming_rms=round(rms(aggregate), 3), incoming_sum_rms=round(rms(incoming_sum), 3),
            hidden_rms=round(rms(hidden), 3),
            routed_rms=round(rms(routed), 3), fed_rms=round(rms(round_['fed']), 3),
            fed_over_hidden=round(rms(round_['fed']) / max(rms(hidden), EPS), 2),
            delta_h_rms=round(rms(delta), 3),
            traffic_carrier_rms=round(rms(carrier), 4),
            delivered_traffic_rms=round(rms(delivered), 4),
            delivery=round(rms(delivered) / max(rms(carrier), EPS), 3),
            carrier_over_hidden=round(rms(carrier) / max(rms(hidden), EPS), 4),
            answer_delta_cos=round(float(torch.nn.functional.cosine_similarity(
                delta, delta_quiet, dim=-1).mean()), 4), **stats))
    return out


@torch.inference_mode()
def run(checkpoint: Path, exponents: int, seed: int, held_exponents: int, held_op: str) -> dict:
    model = MixedProofReasoner.from_pretrained(checkpoint).eval()
    kernel = model.gln
    if kernel.route_score is None:
        raise SystemExit('this checkpoint was trained with route_rounds=0; nothing to trace')
    rows, ops, _ = build(exponents, seed, held_exponents, held_op)
    train = [row for row in rows if row['held'] == 'train' and row['legal']
             and row['target'] is not None]
    coords, metas = batch_of(model, train)
    if kernel.route_mask is not None and not int(kernel.route_mask_ready.item()):
        raise SystemExit('the fixed-set arms pin their topology during the first pass; run one '
                         'unscored forward pass before tracing so the probe cannot rewrite it')
    rounds = summarise(kernel, collect(model, coords, metas, delete=False),
                       collect(model, coords, metas, delete=True))
    answers = [int(model.gln(*coordinates(model, row, None)).consequent_logits.argmax(-1)[0])
               for row in train]
    kernel.selection = lambda logits, step=0: torch.zeros_like(logits, dtype=torch.bool)
    quiet = [int(model.gln(*coordinates(model, row, None)).consequent_logits.argmax(-1)[0])
             for row in train]
    kernel.selection = type(kernel).selection.__get__(kernel)
    return dict(tool='tools/probe_route_rewrite.py', checkpoint=str(checkpoint),
        generated='2026-12-13', rows=len(train),
        config=dict(route_rounds=kernel.config.route_rounds, route_fanout=kernel.config.route_fanout,
            route_inbound_cap=kernel.config.route_inbound_cap, symbols=kernel.config.symbols,
            gln_width=kernel.config.gln_width, route_incoming_norm=kernel.config.route_incoming_norm,
            route_rewrite=kernel.config.route_rewrite),
        rounds=rounds, answers_changed_by_deletion=sum(int(a != b) for a, b in zip(answers, quiet)),
        verdict=('traffic reaches the state' if min(r['delivery'] for r in rounds) > 0.1 else
                 'the rewrite is self-driven: deleting the selected edges changes the state by less '
                 'than 10% of the signal the edges carry'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='checkpoints/algebra-gln-neuron-routing')
    parser.add_argument('--exponents', type=int, default=16)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--held-exponents', type=int, default=3)
    parser.add_argument('--held-op', default='times3')
    parser.add_argument('--json', default='')
    args = parser.parse_args(argv)
    result = run(Path(args.checkpoint), args.exponents, args.seed, args.held_exponents, args.held_op)
    header = ('round', 'gate mass', 'in-deg', 'in_rms', 'sum_rms', 'hid_rms', 'fed_rms', 'fed/hid',
              'gate sat', 'term sat', 'carrier', 'delivered', 'delivery', 'cos')
    print('  '.join(f'{h:>10}' for h in header))
    for k, r in enumerate(result['rounds']):
        saturating = (r.get('update_gate_extreme'), r.get('candidate_saturated')) \
            if r['rewrite'] == 'gru' else (r.get('accept_gate_extreme'),
                                           r.get('context_tanh_saturated'))
        print('  '.join(f'{v:>10}' for v in (k, r['gate_mass_per_slot'], r['in_degree'],
            r['incoming_rms'], r['incoming_sum_rms'], r['hidden_rms'], r['fed_rms'],
            r['fed_over_hidden'],
            saturating[0], saturating[1], r['traffic_carrier_rms'],
            r['delivered_traffic_rms'], r['delivery'], r['answer_delta_cos'])), flush=True)
    print('answers changed by deleting every edge:', result['answers_changed_by_deletion'])
    print('verdict:', result['verdict'])
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
        print('wrote', args.json)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
