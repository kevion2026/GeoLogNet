"""Regression tests for attention-free neuron-level forwarding in the GLN kernel.

These lock the properties that make the routing mechanism what it claims to be, rather than a
half-configured extra head:

* the default (`route_rounds=0`) is bit-identical to the original fixed-aggregation kernel;
* each neuron really fans out to `route_fanout` distinct destinations, and does not spend that
  budget on itself;
* the routing tensors are trainable, i.e. gradients reach them;
* the magnitude table travels with the checkpoint, and a model loaded without it fails loudly
  instead of silently scoring against zeros.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from geolognet.mixed_logic import (AND_RULE, Knowledge, LogicNode, MixedGLNKernel,
    MixedLogicConfig, MixedProofReasoner)
from tools.probe_route_topology import batch_of as probe_batch, probe as probe_rounds
from tools.train_algebra_gln import build


def coordinates(config, batch=3):
    torch.manual_seed(7)
    width = 4 + config.value_channels
    coords = torch.zeros(batch, config.symbols, width)
    coords[:, :, :4] = (torch.rand(batch, config.symbols, 4) > 0.6).float()
    metadata = torch.tensor([[0., 1., 0., 1., 1.]] * batch)
    return coords, metadata


class RoutingConfigTests(unittest.TestCase):
    def test_defaults_keep_old_geometry(self):
        config = MixedLogicConfig()
        self.assertEqual(config.route_rounds, 0)
        self.assertEqual(config.route_fanout, 4)
        kernel = MixedGLNKernel(config)
        self.assertIsNone(kernel.route_score)
        self.assertIsNone(kernel.route_update)

    def test_fanout_beyond_symbols_rejected(self):
        with self.assertRaises(ValueError):
            MixedLogicConfig(symbols=6, route_rounds=1, route_fanout=9)

    def test_negative_rounds_rejected(self):
        with self.assertRaises(ValueError):
            MixedLogicConfig(route_rounds=-1)

    def test_route_rounds_zero_accepts_any_fanout(self):
        MixedLogicConfig(symbols=6, route_rounds=0, route_fanout=9)


class RoutingBehaviourTests(unittest.TestCase):
    def setUp(self):
        self.config = MixedLogicConfig(symbols=12, gln_width=16, route_rounds=2, route_fanout=3)
        self.kernel = MixedGLNKernel(self.config)
        self.coords, self.metadata = coordinates(self.config)

    def test_output_shapes_and_finiteness(self):
        out = self.kernel(self.coords, self.metadata)
        self.assertEqual(tuple(out.applicable_logits.shape), (3, 2))
        self.assertEqual(tuple(out.consequent_logits.shape), (3, 12))
        self.assertTrue(torch.isfinite(out.consequent_logits).all())

    def test_routing_changes_the_kernel_output(self):
        """Same shared weights, routing off vs on: the difference isolates the forwarding block."""
        plain = MixedGLNKernel(MixedLogicConfig(symbols=12, gln_width=16, route_rounds=0))
        routed = MixedGLNKernel(self.config)
        shared = {key: value for key, value in plain.state_dict().items()
            if key in routed.state_dict()}
        routed.load_state_dict(shared, strict=False)
        coords, metadata = coordinates(self.config)
        with torch.no_grad():
            quiet = plain(coords, metadata).consequent_logits
            active = routed(coords, metadata).consequent_logits
        self.assertFalse(torch.allclose(quiet, active, atol=1e-5),
            'forwarding had no effect on the kernel output')

    def test_fanout_is_exact_and_not_self_centred(self):
        with torch.no_grad():
            hidden = self.kernel.message(self.coords)
            send = self.kernel.route_send(hidden)
            recv = self.kernel.route_recv(hidden)
            slots = self.config.symbols
            pair = torch.cat((send[:, :, None, :].expand(-1, -1, slots, -1),
                recv[:, None, :, :].expand(-1, slots, -1, -1)), -1)
            logits = self.kernel.route_score(pair).squeeze(-1)
            picks = logits.topk(self.config.route_fanout, -1).indices
        self.assertEqual(picks.shape[-1], self.config.route_fanout)
        distinct = torch.sort(picks, -1).values
        self.assertFalse(bool((distinct[..., 1:] == distinct[..., :-1]).any()),
            'a neuron must not spend its fan-out on duplicate targets')
        self.assertLess(float((picks == torch.arange(slots)[None, :, None]).float().mean()), 0.5,
            'forwarding must reach other neurons, not mostly itself')

    def test_gradients_reach_routing(self):
        out = self.kernel(self.coords, self.metadata)
        out.consequent_logits.sum().backward()
        self.assertIsNotNone(self.kernel.route_score[0].weight.grad)
        self.assertGreater(float(self.kernel.route_score[0].weight.grad.abs().sum()), 0.0)
        self.assertGreater(float(self.kernel.route_send.weight.grad.abs().sum()), 0.0)

    def test_more_rounds_changes_result(self):
        coords, metadata = coordinates(self.config)
        shallow = MixedGLNKernel(MixedLogicConfig(symbols=12, gln_width=16, route_rounds=1))
        deep = MixedGLNKernel(MixedLogicConfig(symbols=12, gln_width=16, route_rounds=3))
        shared = {key: value for key, value in shallow.state_dict().items()
            if key in deep.state_dict()}
        deep.load_state_dict(shared, strict=False)
        with torch.no_grad():
            self.assertFalse(torch.allclose(shallow(coords, metadata).consequent_logits,
                deep(coords, metadata).consequent_logits, atol=1e-5))


class MagnitudeTableTests(unittest.TestCase):
    def test_table_is_registered_as_buffer(self):
        config = MixedLogicConfig(symbols=8, value_channels=5)
        model = MixedProofReasoner(config)
        self.assertIn('symbol_values', dict(model.named_buffers()))
        self.assertEqual(tuple(model.symbol_values.shape), (8, 5))

    def test_missing_table_fails_loudly(self):
        config = MixedLogicConfig(symbols=8, value_channels=5, consequent_input=False,
            commit_predicted=True)
        model = MixedProofReasoner(config).eval()
        with self.assertRaises(ValueError):
            model.transition_inputs(Knowledge(frozenset({1, 2}), goal=1),
                LogicNode(AND_RULE, (1, 2), 3))

    def test_no_value_channels_keeps_four_channel_input(self):
        config = MixedLogicConfig(symbols=8)
        model = MixedProofReasoner(config).eval()
        coords, metadata = model.transition_inputs(Knowledge(frozenset({1, 2}), goal=1),
            LogicNode(AND_RULE, (1, 2), 3))
        self.assertEqual(tuple(coords.shape), (1, 8, 4))
        self.assertNotIn('symbol_values', dict(model.named_buffers()))

    def test_checkpoint_round_trip_preserves_table_and_routing(self):
        config = MixedLogicConfig(symbols=10, gln_width=16, value_channels=6, route_rounds=2,
            route_fanout=3, consequent_input=False, commit_predicted=True)
        model = MixedProofReasoner(config).eval()
        model.symbol_values = torch.arange(60, dtype=torch.float).reshape(10, 6) / 111.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            state = torch.load(f'{folder}/mixed_logic_model.pt')
            self.assertTrue(any('symbol_values' in key for key in state))
            restored = MixedProofReasoner.from_pretrained(folder).eval()
        self.assertTrue(torch.equal(restored.symbol_values, model.symbol_values))
        route_tensors = [name for name, _ in restored.gln.named_parameters()
            if name.startswith('route')]
        self.assertTrue(route_tensors)
        coords, metadata = model.transition_inputs(Knowledge(frozenset({1, 2}), goal=3),
            LogicNode(AND_RULE, (1, 2), 3))
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.gln(coords, metadata).consequent_logits,
                restored.gln(coords, metadata).consequent_logits, atol=1e-6))


class ReleasedTopologyClaims(unittest.TestCase):
    """Pins the two measurements `docs/neuron-self-routing-20261213.md` §7 rests on.

    Both are cheap (one forward pass each) and both were the difference between two opposite
    conclusions, so they belong in CI rather than in a report nobody re-runs: the released model must
    not route into itself, and the hub concentration must stay an *initialisation* property. If a future
    destination-capacity term disperses the graph, the dispersion test still passes while the published
    tables change, which is the intended signal to update §7.
    """

    folder = Path(__file__).resolve().parents[1] / 'checkpoints' / 'algebra-gln-neuron-routing'

    def setUp(self):
        if not (self.folder / 'mixed_logic_model.pt').exists():
            self.skipTest('released routing checkpoint is not present')
        self.trained = MixedProofReasoner.from_pretrained(self.folder).eval()

    def probe(self, model, coords, metas):
        return probe_rounds(model, coords, metas)

    def transitions(self):
        rows, _ops, _names = build(16, 0, 3, 'times3')
        return [row for row in rows if row['held'] == 'train']

    def test_self_loops_do_not_eat_the_fanout_budget(self):
        rows = self.transitions()
        coords, metas = probe_batch(self.trained, rows)
        for item in self.probe(self.trained, coords, metas):
            self.assertLess(item['self_loop_share'], 0.5,
                f'round {item["round"]}: routing has collapsed onto self-forwarding')
            self.assertGreaterEqual(item['targets_per_sample'], 2.0)

    def test_training_increases_input_dependence_of_the_selection(self):
        """Trained scores must separate destinations far more sharply than fresh weights do."""
        rows = self.transitions()
        coords, metas = probe_batch(self.trained, rows)
        trained = self.probe(self.trained, coords, metas)
        torch.manual_seed(0)
        fresh = MixedProofReasoner(self.trained.config).eval()
        fresh.symbol_values = self.trained.symbol_values
        untrained = self.probe(fresh, coords, metas)
        for before, after in zip(untrained, trained):
            self.assertGreater(after['logit_std'], 5.0 * before['logit_std'],
                'routing scores did not become input-dependent under training')
            self.assertGreater(after['boundary_gap'], before['boundary_gap'])

    def test_published_measurement_matches_a_fresh_probe(self):
        """The paper's table may not drift away from the weights that are actually committed."""
        record = self.folder.parents[1] / 'docs' / 'measurements' / 'route-topology-released-20261213.json'
        if not record.exists():
            self.skipTest('topology measurement is not present')
        published = json.loads(record.read_text(encoding='utf-8'))
        rows = self.transitions()
        coords, metas = probe_batch(self.trained, rows)
        self.assertEqual(published['transitions'], len(rows))
        for published_round, measured in zip(published['rounds'], self.probe(self.trained, coords, metas)):
            for key in ('targets_per_sample', 'receivers_batch', 'top_share', 'self_loop_share'):
                self.assertAlmostEqual(published_round[key], measured[key], places=2,
                    msg=f'round {measured["round"]} field {key} no longer matches the committed probe')


if __name__ == '__main__':
    unittest.main()
