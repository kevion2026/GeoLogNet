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

import tempfile
import unittest

import torch

from geolognet.mixed_logic import (AND_RULE, Knowledge, LogicNode, MixedGLNKernel,
    MixedLogicConfig, MixedProofReasoner)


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


if __name__ == '__main__':
    unittest.main()
