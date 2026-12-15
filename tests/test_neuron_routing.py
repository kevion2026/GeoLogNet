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

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from geolognet.mixed_logic import (AND_RULE, Knowledge, LogicNode, MixedGLNKernel,
    MixedLogicConfig, MixedProofReasoner)
from tools.probe_route_topology import batch_of as probe_batch, probe as probe_rounds
from tools.train_algebra_gln import build
from tools.train_algebra_numeric import coordinates as coordinates_of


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
        # Every field here is a ratio over whole edges, so its last published digit moves by one edge:
        # 1/88 = 0.0114 for a per-sample mean, 1/(88 x fan-out) for a share. Comparing at `places=2`
        # demanded half of that, which a single tied-score re-ordering inside `topk` crosses between CPUs --
        # observed as round 2 reading 5.20 on Linux against the published 5.19, with every other cell
        # (including `receivers_batch` and both shares) identical. The bounds below are two edges wide,
        # which still catches the drift this test exists for: the tensor-pairing bug it was written after
        # moved `targets_per_sample` by whole tenths (7.28 against 4.12).
        edges = published['transitions'] * self.trained.config.route_fanout
        for published_round, measured in zip(published['rounds'], self.probe(self.trained, coords, metas)):
            for key, delta in (('targets_per_sample', 2.0 / len(rows)), ('receivers_batch', 1),
                ('top_share', 2.0 / edges), ('self_loop_share', 2.0 / edges)):
                self.assertLessEqual(abs(measured[key] - published_round[key]), delta + 1e-9,
                    msg=f'round {measured["round"]} field {key} no longer matches the committed probe '
                        f'({published_round[key]} against {round(measured[key], 4)}, bound {round(delta, 4)})')


class SelectionSensitivityTests(unittest.TestCase):
    """Pins §7.7's central measurement: the released selection is not what answers.

    Deleting every edge leaves the per-slot rewrite in place and, on this checkpoint, leaves every
    held-out answer alone. The assertion is written as equality because that *is* the finding; a change
    that makes the routing load-bearing should flip it to inequality in the same commit as the report
    edit, not be quietly deleted.
    """

    folder = Path(__file__).resolve().parents[1] / 'checkpoints' / 'algebra-gln-neuron-routing'

    def setUp(self):
        if not (self.folder / 'mixed_logic_model.pt').exists():
            self.skipTest('released routing checkpoint is not present')

    def picks(self, model, rows):
        return [int(model.gln(*coordinates_of(model, row, None)).consequent_logits.argmax(-1)[0])
                for row in rows]

    def test_deleting_every_edge_changes_no_held_answer(self):
        from tools.ablate_route_selection import set_selection
        from tools.probe_route_topology import captures, edges
        from tools.train_algebra_gln import build
        model = MixedProofReasoner.from_pretrained(self.folder).eval()
        rows, _ops, _names = build(16, 0, 3, 'times3')
        held = [row for row in rows if row['held'] == 'exponent' and row['legal']
            and row['target'] is not None]
        self.assertEqual(len(held), 34)
        reference = captures(model, *probe_batch(model, [r for r in rows if r['held'] == 'train']))
        learned_sets = edges(model, reference)
        before = self.picks(model, held)
        set_selection(model, 'none', reference, 0, learned_sets)
        without = self.picks(model, held)
        self.assertEqual(before, without,
            'the released checkpoint is now sensitive to its edge set; §7.7 and §1.2 (C4) must be revised')
        set_selection(model, 'learned', reference, 0, learned_sets)
        self.assertEqual(self.picks(model, held), before, 'restoring selection() did not restore behaviour')


class RoutingControlArmTests(unittest.TestCase):
    """The two fixed-set arms and the destination cap, which is what makes the §7 claim testable.

    `learned` must stay byte-for-byte the published mechanism -- no extra checkpoint keys, same
    outputs -- while `frozen` and `random` hold the destination set constant and leave only the gate
    weights trainable. If those two arms score like the learned arm, the routing is a sparse backbone
    with learned weights rather than a policy, and the report has to say so.
    """

    def config(self, **changes):
        base = dict(symbols=12, gln_width=16, route_rounds=2, route_fanout=3)
        base.update(changes)
        return MixedLogicConfig(**base)

    def pair_scores(self, kernel, coords, metadata):
        """Per-round [batch, source, destination] scores, captured the way the probe tool does."""
        found = []

        def hook(_module, _inputs, output):
            found.append(output.squeeze(-1).detach().clone())

        handle = kernel.route_score.register_forward_hook(hook)
        with torch.no_grad():
            kernel(coords, metadata)
        handle.remove()
        return found

    def test_published_arm_gains_no_checkpoint_keys(self):
        kernel = MixedGLNKernel(self.config())
        self.assertEqual(kernel.config.route_topology, 'learned')
        self.assertEqual(kernel.config.route_inbound_cap, 0)
        self.assertNotIn('route_mask', kernel.state_dict())
        self.assertIsNone(kernel.route_mask)

    def test_invalid_switches_are_rejected(self):
        with self.assertRaises(ValueError):
            self.config(route_topology='sinkhorn')
        with self.assertRaises(ValueError):
            self.config(route_topology='frozen', route_rounds=0)
        with self.assertRaises(ValueError):
            self.config(route_inbound_cap=13)
        with self.assertRaises(ValueError):
            self.config(route_inbound_cap=-1)

    def test_random_subset_is_fixed_and_covers_every_slot(self):
        config = self.config(route_topology='random')
        kernel = MixedGLNKernel(config).eval()
        fanout = config.route_fanout
        self.assertEqual(tuple(kernel.route_mask.shape), (config.route_rounds, 12, 12))
        self.assertEqual(int(kernel.route_mask[0].sum(1).min()), fanout)
        self.assertEqual(int(kernel.route_mask[0].sum(1).max()), fanout)
        self.assertEqual(int((kernel.route_mask[0].sum(0) > 0).sum()), 12,
            'a uniform draw must not reproduce the hub collapse it is the control for')
        coords, metadata = coordinates(config, batch=4)
        with torch.no_grad():
            first = kernel.selection(torch.randn(4, 12, 12), 0)
            second = kernel.selection(torch.randn(4, 12, 12), 0)
        self.assertTrue(torch.equal(first, second), 'the fixed subset followed the scores')

    def test_frozen_topology_pins_the_untrained_selection(self):
        config = self.config(route_topology='frozen')
        kernel = MixedGLNKernel(config).eval()
        coords, metadata = coordinates(config, batch=5)
        self.assertEqual(int(kernel.route_mask_ready.item()), 0)
        before = self.pair_scores(kernel, coords, metadata)
        self.assertEqual(int(kernel.route_mask_ready.item()), 1)
        fanout = config.route_fanout
        expected = torch.zeros_like(before[0][0], dtype=torch.bool)
        expected.scatter_(-1, before[0].mean(0).topk(fanout, -1).indices, True)
        self.assertTrue(torch.equal(kernel.route_mask[0].bool(), expected),
            'the pinned set is not the set the untrained score field chose')
        other = torch.rand_like(coords)
        after = self.pair_scores(kernel, other, metadata)
        self.assertTrue(torch.equal(kernel.selection(after[0], 0), kernel.selection(before[0], 0)),
            'a frozen arm let one input choose a different destination set')

    def test_fixed_sets_still_train_their_gates(self):
        for variant in ('frozen', 'random'):
            with self.subTest(variant=variant):
                config = self.config(route_topology=variant)
                kernel = MixedGLNKernel(config)
                coords, metadata = coordinates(config)
                kernel(coords, metadata).consequent_logits.sum().backward()
                self.assertGreater(float(kernel.route_score[0].weight.grad.abs().sum()), 0.0,
                    'a fixed edge set must still learn which edges to open')
                self.assertGreater(float(kernel.route_send.weight.grad.abs().sum()), 0.0)

    def test_inbound_cap_limits_each_destination(self):
        coords, metadata = coordinates(self.config(), batch=6)
        plain = MixedGLNKernel(self.config()).eval()
        with torch.no_grad():
            logits = self.pair_scores(plain, coords, metadata)
            loose = [plain.selection(field, step) for step, field in enumerate(logits)]
        self.assertGreater(int(loose[0].sum(1).max()), 1, 'nothing to cap: the graph is already flat')
        for cap in (1, 2):
            with self.subTest(cap=cap):
                capped = MixedGLNKernel(self.config(route_inbound_cap=cap)).eval()
                capped.load_state_dict(plain.state_dict())
                with torch.no_grad():
                    kept = [capped.selection(field, step) for step, field in enumerate(logits)]
                self.assertLessEqual(int(kept[0].sum(1).max()), cap,
                    f'cap={cap} left a destination fed by more than {cap} sources')
                self.assertLess(int(kept[0].sum()), int(loose[0].sum()),
                    'the cap must actually prune, not just relabel the same edges')
                self.assertTrue((kept[0] & ~loose[0]).sum() == 0,
                    'the cap may only remove offered edges, never invent one')

    def test_a_cap_that_cannot_bind_changes_nothing(self):
        plain = MixedGLNKernel(self.config()).eval()
        loaded = MixedGLNKernel(self.config(route_inbound_cap=12)).eval()
        loaded.load_state_dict(plain.state_dict())
        coords, metadata = coordinates(self.config(), batch=4)
        with torch.no_grad():
            torch.testing.assert_close(plain(coords, metadata).consequent_logits,
                loaded(coords, metadata).consequent_logits)

    def test_probe_scores_a_fixed_arm_as_fully_static(self):
        """The dynamism metric must see what the mechanism guarantees, or it measures nothing.

        A pinned subset gives every input the same destination set by construction, so the batch-wide
        Jaccard has to be exactly 1.0 -- which is also the value the untrained `learned` arm produces.
        """
        for variant in ('frozen', 'random'):
            with self.subTest(variant=variant):
                config = self.config(route_topology=variant)
                model = MixedProofReasoner(config).eval()
                coords, metadata = coordinates(config, batch=6)
                rounds = probe_rounds(model, coords, metadata)
                self.assertEqual(len(rounds), config.route_rounds)
                for item in rounds:
                    self.assertEqual(item['destination_jaccard'], 1.0)
                if variant == 'random':
                    self.assertEqual(rounds[0]['receivers_batch'], config.symbols,
                        'a uniform draw reaches every slot somewhere in the batch')

    def test_frozen_checkpoint_round_trips_with_its_topology(self):
        config = self.config(route_topology='frozen')
        model = MixedProofReasoner(config).eval()
        coords, metadata = coordinates(config, batch=4)
        with torch.no_grad():
            model.gln(coords, metadata)
        self.assertEqual(int(model.gln.route_mask_ready.item()), 1)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            restored = MixedProofReasoner.from_pretrained(folder)
        self.assertTrue(torch.equal(restored.gln.route_mask, model.gln.route_mask))
        other = torch.rand_like(coords)
        with torch.no_grad():
            self.assertTrue(torch.equal(restored.gln(other, metadata).consequent_logits,
                model.gln(other, metadata).consequent_logits))


class RouteWriteRuleTests(unittest.TestCase):
    """§7.4(v): the two switches that decide whether the selected traffic reaches the state.

    `tools/probe_route_rewrite.py` measures why the released checkpoint's edge set is invisible from
    its answers: the unnormalised destination sum arrives 43-54x larger than the slot state it writes
    into, 43-52% of the GRU's update gates sit outside (0.02, 0.98), and 1.2% of the difference between
    routing normally and deleting every edge survives into the state. `route_incoming_norm` bounds the
    aggregate, `route_rewrite='bounded'` bounds the write. Both must leave the published arm alone.

    What these tests deliberately do *not* claim: amplifying `route_ctx` on freshly drawn weights does
    not reproduce the insensitivity (`outputs/scan-write-transmission-20261213.py`: at ctx RMS 15 the
    untrained GRU arm still moves its logits by 0.61 relative to deleting every edge). The collapse is
    something training produces, not something the scale forces at initialisation, so no threshold here
    is derived from the overload. The scale-bound properties are structural and are tested as such.
    """

    def config(self, **changes):
        base = dict(symbols=12, gln_width=16, route_rounds=2, route_fanout=3)
        base.update(changes)
        return MixedLogicConfig(**base)

    def kernel(self, **changes):
        """One seed per arm. `route_send/recv/score/ctx` are allocated before the write rule, so an
        identical draw leaves everything except the rule itself the same across arms."""
        torch.manual_seed(11)
        return MixedGLNKernel(self.config(**changes)).eval()

    def overload(self, kernel, factor=50.):
        """Reproduce the trained condition the probe found: a context far larger than the state."""
        with torch.no_grad():
            kernel.route_ctx[2].weight.mul_(factor)
        return kernel

    def capture(self, kernel, coords, metadata, module, fn=None):
        found = []
        handle = module.register_forward_hook(
            lambda _m, _i, o: found.append(fn(o) if fn else o.detach()))
        try:
            with torch.no_grad():
                kernel(coords, metadata)
        finally:
            handle.remove()
        return found

    def ctx_scale(self, kernel, coords, metadata):
        return [float(field.pow(2).mean().sqrt())
                for field in self.capture(kernel, coords, metadata, kernel.route_ctx)]

    def edges(self, kernel, coords, metadata):
        """The per-round executed sets, recovered through the kernel's own `selection()`."""
        found = []

        def hook(_module, _inputs, logits):
            field = logits.squeeze(-1)
            found.append(kernel.selection(field, len(found)))

        handle = kernel.route_score.register_forward_hook(hook)
        try:
            with torch.no_grad():
                kernel(coords, metadata)
        finally:
            handle.remove()
        return found

    def test_published_defaults_keep_both_rules_off(self):
        kernel = self.kernel()
        self.assertEqual((kernel.config.route_incoming_norm, kernel.config.route_rewrite),
            ('none', 'gru'))
        self.assertIsNone(kernel.route_accept)
        self.assertIsInstance(kernel.route_update, torch.nn.GRUCell)
        self.assertNotIn('route_accept.weight', kernel.state_dict())

    def test_invalid_write_switches_are_rejected(self):
        for changes in (dict(route_incoming_norm='softmax'), dict(route_incoming_norm=None),
                        dict(route_rewrite='attention'), dict(route_rewrite=1)):
            with self.subTest(**changes):
                with self.assertRaises(ValueError):
                    self.config(**changes)
        with self.assertRaises(ValueError):
            self.config(route_rounds=0, route_incoming_norm='mean')
        with self.assertRaises(ValueError):
            self.config(route_rounds=0, route_rewrite='bounded')

    def test_norm_bounds_an_overloaded_context_without_touching_the_graph(self):
        coords, metadata = coordinates(self.config(), batch=5)
        loud = self.overload(self.kernel())
        reference = self.ctx_scale(loud, coords, metadata)
        self.assertGreater(max(reference), 10.0, 'the overload did not create the condition under test')
        for norm in ('mean', 'rms'):
            with self.subTest(norm=norm):
                arm = self.overload(self.kernel(route_incoming_norm=norm))
                self.assertLess(max(self.ctx_scale(arm, coords, metadata)), max(reference),
                    f'{norm} left the context as oversized as the published aggregate')
                plain = self.kernel()
                held = self.edges(plain, coords, metadata)
                moved = self.edges(self.kernel(route_incoming_norm=norm), coords, metadata)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(held, moved)),
                    f'{norm} changed which edges execute; it is a scale knob, not a selector')

    def test_bounded_write_bounds_the_move_and_vanishes_without_traffic(self):
        width, slots = self.config().gln_width, self.config().symbols
        bounded = self.kernel(route_rewrite='bounded')
        gru = self.kernel()
        self.assertIsNone(bounded.route_update, 'the bounded arm must not carry dead GRU weights')
        torch.manual_seed(5)
        hidden = torch.randn(2, slots, width)
        for scale in (1., 30., 1e4):
            with torch.no_grad():
                context = torch.randn(2, slots, width) * scale
                moved = bounded.write_back(hidden, context) - hidden
            self.assertLessEqual(float(moved.abs().max()), 1.0 + 1e-6,
                f'a context of scale {scale} pushed the bounded state further than its own gate')
        with torch.no_grad():
            silence = bounded.write_back(hidden, torch.zeros_like(hidden))
            gru_silence = gru.write_back(hidden, torch.zeros_like(hidden))
            first = bounded.write_back(hidden, torch.randn(2, slots, width))
            second = bounded.write_back(hidden, torch.randn(2, slots, width))
        self.assertTrue(torch.equal(silence, hidden),
            'with no traffic the bounded write must be an exact no-op, which is what makes deleting '
            'the edge set cost something')
        self.assertFalse(torch.equal(gru_silence, hidden),
            'the released rewrite fires on its own bias even with zero traffic; §7.7 measures this')
        self.assertFalse(torch.equal(first, second),
            'two different contexts must not write the same state')

    def test_bounded_checkpoint_round_trips(self):
        config = self.config(route_rewrite='bounded', route_incoming_norm='rms')
        model = MixedProofReasoner(config).eval()
        coords, metadata = coordinates(config, batch=4)
        with torch.no_grad():
            before = model.gln(coords, metadata).consequent_logits
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            restored = MixedProofReasoner.from_pretrained(folder)
        self.assertEqual(restored.gln.config.route_rewrite, 'bounded')
        self.assertEqual(restored.gln.config.route_incoming_norm, 'rms')
        self.assertIsNone(restored.gln.route_update)
        with torch.no_grad():
            self.assertTrue(torch.equal(restored.gln(coords, metadata).consequent_logits, before))


class SelectionAblationArmTests(unittest.TestCase):
    """The `shuffle` arm must mispair, not echo.

    Its topology columns are only meaningful if a row never receives its own set. Advancing a walk
    counter by `rows` did exactly that whenever the measured batch was the same size as the captured
    reference -- the case `run()` uses for `probe` -- so `shuffle` reported the learned graph, and the
    published ablation table carried those columns as if they described the mispaired arm.
    """

    def setUp(self):
        from tools.ablate_route_selection import set_selection
        self.set_selection = set_selection
        self.config = MixedLogicConfig(symbols=6, gln_width=8, message_rounds=1, value_channels=0,
            route_rounds=2, route_fanout=2)
        self.model = MixedProofReasoner(self.config).eval()

    def captured_sets(self, count=4):
        rounds = []
        for _ in range(self.config.route_rounds):
            field = torch.zeros(count, self.config.symbols, self.config.symbols, dtype=torch.bool)
            for row in range(count):
                field[row, row, (row + 1) % self.config.symbols] = True
            rounds.append(field)
        return rounds

    def test_full_batch_call_never_returns_a_rows_own_set(self):
        sets = self.captured_sets()
        self.set_selection(self.model, 'shuffle', [], 0, sets)
        kernel = self.model.gln
        for step, field in enumerate(sets):
            keep = kernel.selection(torch.zeros(field.shape), step)
            self.assertEqual(keep.dtype, torch.bool)
            self.assertEqual(tuple(keep.shape), tuple(field.shape))
            self.assertFalse(bool(torch.equal(keep, field)),
                f'round {step}: the shuffle arm returned the learned sets')
            own = (keep & field).flatten(1).any(1)
            self.assertFalse(bool(own.any()),
                f'round {step}: {int(own.sum())} rows kept their own destination set')

    def test_repeated_measurement_loops_stay_mispaired(self):
        sets = self.captured_sets()
        self.set_selection(self.model, 'shuffle', [], 0, sets)
        kernel = self.model.gln
        for _ in range(6):
            for step, field in enumerate(sets):
                self.assertFalse(bool(torch.equal(kernel.selection(torch.zeros(field.shape), step),
                    field)), f'loop returned the identity at round {step}')

    def test_single_row_scoring_is_mispaired_too(self):
        sets = self.captured_sets()
        self.set_selection(self.model, 'shuffle', [], 0, sets)
        kernel = self.model.gln
        seen = []
        for _ in range(3):
            keep = kernel.selection(torch.zeros(1, self.config.symbols, self.config.symbols), 0)
            seen.append(tuple(keep[0].any(1).nonzero().flatten().tolist()))
        self.assertEqual(len(set(seen)), 3, f'the per-row walk stayed on one reference row: {seen}')

    def test_reference_of_one_row_cannot_mispair(self):
        field = torch.zeros(1, self.config.symbols, self.config.symbols, dtype=torch.bool)
        with self.assertRaises(ValueError):
            self.set_selection(self.model, 'shuffle', [], 0, [field])

    def test_reset_reproduces_the_same_walk(self):
        sets = self.captured_sets()
        self.set_selection(self.model, 'shuffle', [], 0, sets)
        kernel = self.model.gln
        first = [kernel.selection(torch.zeros(field.shape), step).clone()
                 for step, field in enumerate(sets)]
        kernel.selection.reset()
        again = [kernel.selection(torch.zeros(field.shape), step)
                 for step, field in enumerate(sets)]
        self.assertTrue(all(torch.equal(before, after)
            for before, after in zip(first, again)), 'the mispairing walk is not reproducible')


class CheckpointOverrideTests(unittest.TestCase):
    """`from_pretrained` may change the free switches and must refuse the rest, loudly.

    The distinction is not cosmetic: `route_rounds`/`route_fanout` above are read by a loop that
    reuses the same five modules, so a released `learned` checkpoint can be walked deeper without a
    single new weight -- that is the inference-time depth claim in `docs/neuron-self-routing-...` §3.2
    made checkable. Everything that allocates or resizes a tensor must raise instead of being
    answered by torch's silent reinitialisation, because a checkpoint that loads with half its
    routing parameters fresh is a different model wearing the same name.
    """

    routed = Path('checkpoints/algebra-gln-neuron-routing')
    dense = Path('checkpoints/algebra-gln-dense')

    def test_depth_extends_without_adding_a_single_weight(self):
        base = MixedProofReasoner.from_pretrained(self.routed)
        deeper = MixedProofReasoner.from_pretrained(self.routed, route_rounds=6)
        self.assertEqual(deeper.config.route_rounds, 6)
        before, after = base.state_dict(), deeper.state_dict()
        self.assertEqual(set(before), set(after), 'the override changed the parameter set')
        self.assertTrue(all(torch.equal(before[key], after[key]) for key in before),
            'the override changed a weight instead of only the round count')
        self.assertEqual(sum(p.numel() for p in base.parameters()),
            sum(p.numel() for p in deeper.parameters()))

    def test_the_extra_rounds_are_actually_executed(self):
        for rounds, expected in ((3, 3), (6, 6)):
            model = MixedProofReasoner.from_pretrained(self.routed, route_rounds=rounds)
            seen = []
            hook = model.gln.route_score.register_forward_hook(lambda *_: seen.append(1))
            try:
                model.gln(torch.zeros(1, model.config.symbols, model.gln.coordinate_width),
                    torch.zeros(1, 5))
            finally:
                hook.remove()
            self.assertEqual(len(seen), expected,
                f'route_rounds={rounds} ran the scorer {len(seen)} times')

    def test_turning_routing_off_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            MixedProofReasoner.from_pretrained(self.routed, route_rounds=0)
        self.assertIn('forwarding parameters', str(caught.exception))

    def test_a_dense_checkpoint_cannot_grow_parameters(self):
        with self.assertRaises(ValueError) as caught:
            MixedProofReasoner.from_pretrained(self.dense, route_rounds=3)
        self.assertIn('route_rounds', str(caught.exception))

    def test_resizing_the_kernel_is_refused(self):
        for overrides, needle in ((dict(route_width=4), 'route_width'),
                (dict(route_rewrite='bounded'), 'route_rewrite'),
                (dict(route_topology='random'), 'route_topology')):
            with self.assertRaises(ValueError, msg=f'{overrides} was accepted') as caught:
                MixedProofReasoner.from_pretrained(self.routed, **overrides)
            self.assertIn(needle, str(caught.exception))

    def test_out_degree_is_free_on_a_learned_kernel_only(self):
        narrowed = MixedProofReasoner.from_pretrained(self.routed, route_fanout=2)
        self.assertEqual(narrowed.config.route_fanout, 2)
        self.assertEqual(sum(p.numel() for p in narrowed.parameters()),
            sum(p.numel() for p in MixedProofReasoner.from_pretrained(self.routed).parameters()))
        config = MixedLogicConfig(symbols=6, gln_width=8, route_rounds=2, route_topology='random')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            MixedProofReasoner(config).save_pretrained(folder)
            with self.assertRaises(ValueError) as caught:
                MixedProofReasoner.from_pretrained(folder, route_fanout=3)
            self.assertIn('mask buffer', str(caught.exception))
            # The same fixed-set arm still accepts the switches that touch no tensor at all.
            MixedProofReasoner.from_pretrained(folder, route_incoming_norm='mean')

    def test_an_unknown_field_names_itself(self):
        with self.assertRaises(ValueError) as caught:
            MixedProofReasoner.from_pretrained(self.routed, route_roundz=2)
        self.assertIn('route_roundz', str(caught.exception))

    def test_incoming_norm_is_accepted_and_really_read(self):
        base = MixedProofReasoner.from_pretrained(self.routed)
        normalized = MixedProofReasoner.from_pretrained(self.routed, route_incoming_norm='mean')
        self.assertEqual(sum(p.numel() for p in normalized.parameters()),
            sum(p.numel() for p in base.parameters()))
        torch.manual_seed(0)
        coords = torch.zeros(2, base.config.symbols, base.gln.coordinate_width)
        metas = torch.tensor([[0., 1., 0., 1., 1.]] * 2)
        with torch.no_grad():
            self.assertFalse(torch.allclose(base.gln(coords, metas).consequent_logits,
                normalized.gln(coords, metas).consequent_logits),
                'route_incoming_norm loaded but had no effect on the readout')

    def test_the_cli_forwards_the_switches_and_reports_a_refusal(self):
        from tools import infer_mixed_logic
        captured = io.StringIO()
        argv = ['infer_mixed_logic', str(self.routed), '--route-rounds', '4',
            '--problem', 'A;B;A&B>C;?C:']
        with mock.patch('sys.argv', argv), contextlib.redirect_stdout(captured):
            infer_mixed_logic.main()
        self.assertEqual(json.loads(captured.getvalue())['status'], 'control_error')
        with mock.patch('sys.argv', ['infer_mixed_logic', str(self.routed),
                '--route-rounds', '0', '--problem', 'A;B;A&B>C;?C:']), \
                self.assertRaises(ValueError):
            with contextlib.redirect_stdout(io.StringIO()):
                infer_mixed_logic.main()


class TrainingSwitchTests(unittest.TestCase):
    """The training tool has to be able to turn routing on, or no arm comparison can exist."""

    class _Stop(Exception):
        pass

    def switches(self, argv):
        """Build the config the trainer would use, without training anything."""
        from dataclasses import asdict
        from tools import train_mixed_logic
        seen = {}

        def spy(config):
            seen.update(asdict(config))
            raise self._Stop

        with mock.patch('sys.argv', ['train_mixed_logic'] + argv), \
                mock.patch.object(train_mixed_logic, 'MixedProofReasoner', spy), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(self._Stop):
            train_mixed_logic.main()
        return seen

    def test_the_default_keeps_the_fixed_kernel(self):
        config = self.switches([])
        self.assertEqual(config['route_rounds'], 0)
        self.assertEqual(config['route_topology'], 'learned')

    def test_the_arms_the_report_compares_are_reachable(self):
        config = self.switches(['--route-rounds', '3', '--route-fanout', '4',
            '--route-width', '8', '--route-incoming-norm', 'rms', '--route-inbound-cap', '2'])
        self.assertEqual(config['route_rounds'], 3)
        self.assertEqual((config['route_fanout'], config['route_width']), (4, 8))
        self.assertEqual((config['route_incoming_norm'], config['route_inbound_cap']), ('rms', 2))


if __name__ == '__main__':
    unittest.main()
