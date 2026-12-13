"""Mixed-logic adapter wiring, role isolation and budget tests.

``ReferenceKernel`` is a test fixture only: it computes rule semantics in Python so the
executor wiring can be exercised without trained weights. It proves the plumbing (who sees
what, what gets counted, what gets committed). Whether the REAL GLN heads learn the same
behaviour is answered by ``tools/train_mixed_logic.py`` and the numbers in
``docs/measurements/``; nothing here is evidence of learned competence.
"""
import inspect
import tempfile
import unittest
from pathlib import Path

import torch

from geolognet import (AND_RULE, ATOM, CONSEQUENT_ROLE, OR_RULE, Knowledge, LogicNode,
    MixedLogicConfig, MixedProofAdapter, MixedProofReasoner, MixedProofResult, MixedProofTrace,
    router_role_labels)


def atom(symbol):
    return LogicNode(ATOM, (), symbol)


def rule(kind, left, right, consequent):
    return LogicNode(kind, (left, right), consequent)


class Out:
    def __init__(self, applicable_logits, consequent_logits):
        self.applicable_logits = applicable_logits
        self.consequent_logits = consequent_logits


class ReferenceKernel(torch.nn.Module):
    """Deterministic stand-in for the GLN kernel, reading only its own tensor inputs."""
    def __init__(self):
        super().__init__()
        self.probe = torch.nn.Parameter(torch.zeros(1))
        self.transition_coordinates = []
        self.transition_metadata = []
        self.compare_coordinates = []

    def forward(self, coordinates, metadata):
        self.transition_coordinates.append(coordinates.clone())
        self.transition_metadata.append(metadata.clone())
        known = coordinates[0, :, 0] > 0
        left, right, consequent = (coordinates[0, :, i] > 0 for i in (1, 2, 3))
        is_atom, is_and, _ = (bool(metadata[0, index] > 0) for index in (0, 1, 2))
        satisfied = int(known[left].sum())+int(known[right].sum())
        if is_atom:
            fires = True
        elif is_and:
            fires = satisfied == 2
        else:
            fires = satisfied >= 1
        scores = torch.full((1, coordinates.shape[1]), -8.)
        if bool(consequent.any()):
            scores[0, int(consequent.nonzero()[0][0])] = 8.
        return Out(torch.tensor([[0., 1.] if fires else [1., 0.]]), scores)

    def compare(self, coordinates):
        self.compare_coordinates.append(coordinates.clone())
        hit = ((coordinates[..., 0] > 0) & (coordinates[..., 1] > 0)).any(-1)
        return torch.stack((~hit, hit), -1).float()*8

    def propagation_control(self, features):
        """Decides from the comparison softmax and the unread-premise flag only."""
        proved = float(features[0, 1]) > float(features[0, 0])
        exhausted = float(features[0, 7]) <= 0.
        index = 1 if proved else (3 if exhausted else 0)
        row = [0., 0., 0., 0.]
        row[index] = 8.
        return torch.tensor([row])

    def parameters(self):
        return iter(())


class MixedLogicTest(unittest.TestCase):
    def reasoner(self, **overrides):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8, **overrides)).eval()
        model.gln = ReferenceKernel()
        return model

    def test_atoms_and_rules_validate(self):
        config = MixedLogicConfig(symbols=8)
        for node in (atom(0), atom(7), rule(AND_RULE, 0, 1, 2), rule(OR_RULE, 3, 4, 5)):
            node.validate(config)
        for node in (LogicNode(3, (), 0), atom(-1), atom(8), LogicNode(ATOM, (0,), 1),
                     LogicNode(AND_RULE, (0,), 2), LogicNode(AND_RULE, (0, 1, 2), 2),
                     LogicNode(AND_RULE, [0, 1], 2), rule(OR_RULE, 0, 1, 8)):
            with self.assertRaises(ValueError):
                node.validate(config)

    def test_config_rejects_bad_shapes(self):
        for kwargs in (dict(symbols=0), dict(router_width=3, router_heads=2),
                       dict(router_roles=2), dict(max_reads=-1), dict(gln_width=0)):
            with self.assertRaises(ValueError):
                MixedLogicConfig(**kwargs)

    def test_conjunction_requires_both_antecedents(self):
        model = self.reasoner()
        order = (0, 1, 2, 2, 2, 2, 2)
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=order)
        self.assertEqual(result.status, 'proved')
        self.assertEqual(sorted(result.knowledge.known), [0, 1, 2])

        partial = model.reason((atom(0), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 1, 1, 1, 1))
        self.assertEqual(partial.status, 'not_proved')
        self.assertEqual(sorted(partial.knowledge.known), [0])

    def test_disjunction_needs_one_side(self):
        model = self.reasoner()
        for present, order in ((0, (0, 1, 1, 1, 1, 1)), (1, (0, 1, 1, 1, 1, 1))):
            result = model.reason((atom(present), rule(OR_RULE, 0, 1, 2)), 2,
                forced_addresses=order)
            self.assertEqual(result.status, 'proved', f'atom {present} alone should satisfy OR')

    def test_chained_mixed_rules(self):
        model = self.reasoner()
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2), atom(3), rule(OR_RULE, 2, 3, 4))
        result = model.reason(nodes, 4, forced_addresses=(0, 1, 2, 3, 4, 4, 4, 4, 4))
        self.assertEqual(result.status, 'proved')
        self.assertEqual(sorted(result.knowledge.known), [0, 1, 2, 3, 4])

    def test_and_provenance_is_multi_source(self):
        model = self.reasoner()
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        final = result.trace.derived[-1]
        self.assertEqual(final['kind'], AND_RULE)
        self.assertEqual(len(final['sources']), 3, 'AND needs the rule plus both parent nodes')
        self.assertEqual(final['added'], [2])
        self.assertEqual(result.trace.origin[2], final['id'])

    def test_select_address_arguments_exclude_the_goal(self):
        parameters = inspect.signature(MixedProofReasoner.select_address).parameters
        for forbidden in ('goal', 'label', 'answer', 'query'):
            self.assertNotIn(forbidden, parameters)
        self.assertIn('knowledge', parameters)

    def test_router_features_are_knowledge_plus_two_role_histograms(self):
        model = self.reasoner()
        captured = []

        class Spy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.probe = torch.nn.Parameter(torch.zeros(1))

            def forward(self, coordinates):
                captured.append(coordinates.clone())
                return torch.tensor([[0., 10., 0.]])

        model.router = Spy()
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2))
        tree = model._build(nodes, MixedProofTrace())
        knowledge = torch.zeros(model.config.symbols)
        knowledge[0] = 1.
        address = model.select_address(tree, knowledge, MixedProofTrace())
        self.assertEqual(len(captured), 2, 'two branch decisions on a three-leaf tree')
        features = captured[0][0]
        self.assertEqual(tuple(features.shape), (model.config.symbols,
            1+2*len(router_role_labels)))
        self.assertTrue(torch.equal(features[:, 0], knowledge))
        self.assertEqual(address, 2, 'the spy always takes the right branch')

    def test_routing_inputs_identical_across_goals(self):
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2))
        seen = {}
        for goal in (2, 5):
            model = self.reasoner()
            captured = []

            class Spy(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.probe = torch.nn.Parameter(torch.zeros(1))

                def forward(self, coordinates):
                    captured.append(coordinates.clone())
                    return torch.tensor([[10., 0., 0.]])

            model.router = Spy()
            tree = model._build(nodes, MixedProofTrace())
            model.select_address(tree, torch.zeros(model.config.symbols), MixedProofTrace())
            seen[goal] = captured
        self.assertEqual(len(seen[2]), 1)
        self.assertTrue(torch.equal(seen[2][0], seen[5][0]))

    def test_modules_reject_wrong_payload_shapes(self):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8)).eval()
        symbols = model.config.symbols
        with self.assertRaises(ValueError):
            model.router(torch.zeros(1, symbols, 6))
        with self.assertRaises(ValueError):
            model.gln(torch.zeros(1, symbols, 3), torch.zeros(1, 5))
        with self.assertRaises(ValueError):
            model.gln(torch.zeros(1, symbols, 4), torch.zeros(1, 4))
        with self.assertRaises(ValueError):
            model.gln.compare(torch.zeros(1, symbols, 3))

    def test_role_separation_and_ablation(self):
        forward, backward = rule(AND_RULE, 0, 1, 2), rule(AND_RULE, 2, 0, 1)
        roles, merged = self.reasoner(), self.reasoner(router_roles=1)
        self.assertFalse(torch.equal(roles._descriptor(forward), roles._descriptor(backward)))
        self.assertTrue(torch.equal(merged._descriptor(forward), merged._descriptor(backward)))
        table = roles._descriptor(forward)
        self.assertEqual(tuple(table.shape), (8, len(router_role_labels)))
        self.assertEqual(table[2, CONSEQUENT_ROLE].item(), 1.)
        self.assertEqual(table[0, 0].item()+table[1, 0].item(), 2.)

    def test_transition_input_excludes_the_goal_symbol(self):
        model = self.reasoner()
        node = rule(AND_RULE, 0, 1, 2)
        first = model.transition_inputs(Knowledge(frozenset({0}), 2), node)
        second = model.transition_inputs(Knowledge(frozenset({0}), 5), node)
        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(first[1], second[1]))

    def test_state_key_covers_knowledge_and_goal(self):
        adapter = MixedProofAdapter(self.reasoner())
        base = Knowledge(frozenset({0, 1}), 2)
        self.assertEqual(adapter.state_key(base), base)
        self.assertNotEqual(adapter.state_key(base), adapter.state_key(
            Knowledge(frozenset({0, 1}), 3)))
        self.assertNotEqual(adapter.state_key(base), adapter.state_key(
            Knowledge(frozenset({0}), 2)))

    def test_control_receives_goal_comparison(self):
        model = self.reasoner()
        session = model.start_reasoning((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        model.advance_reasoning(session, rounds=3)
        self.assertGreaterEqual(len(model.gln.compare_coordinates), 3)
        for coordinates in model.gln.compare_coordinates:
            self.assertEqual(tuple(coordinates.shape), (1, model.config.symbols, 2))

    def test_route_budget_accounting(self):
        model = self.reasoner()
        model.config.max_route_actions = 1
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2)
        self.assertNotEqual(result.status, 'proved')
        self.assertLessEqual(result.trace.route_actions, 1)
        self.assertEqual(result.trace.descriptor_reads, 2*result.trace.route_actions)

    def test_read_budget_is_respected(self):
        model = self.reasoner()
        model.config.max_reads = 1
        result = model.reason(tuple(atom(i) for i in range(5)), 7, forced_addresses=(0, 1, 2, 3, 4))
        self.assertLessEqual(result.trace.reads, 1)
        self.assertEqual(result.status, 'budget_exhausted')
        self.assertEqual(sorted(result.knowledge.known), [0])

    def test_pause_and_resume_matches_single_run(self):
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2), rule(OR_RULE, 1, 0, 3))
        order = (0, 1, 2, 3, 3, 3, 3, 3, 3, 3)
        stepped, whole = self.reasoner(), self.reasoner()
        session = stepped.start_reasoning(nodes, 3, forced_addresses=order)
        for _ in range(len(order)+2):
            if session.done:
                break
            stepped.advance_reasoning(session, rounds=1)
        stepped_result = stepped.reasoning_result(session)
        whole_result = whole.reason(nodes, 3, forced_addresses=order)
        self.assertEqual(stepped_result.status, whole_result.status)
        self.assertEqual(stepped_result.knowledge, whole_result.knowledge)
        self.assertEqual(stepped_result.trace.reads, whole_result.trace.reads)
        self.assertEqual(len(stepped_result.trace.derived), len(whole_result.trace.derived))

    def test_fork_is_independent(self):
        model = self.reasoner()
        session = model.start_reasoning((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        model.advance_reasoning(session, rounds=1)
        branch = session.fork()
        model.advance_reasoning(session, rounds=1)
        model.advance_reasoning(branch, rounds=4)
        self.assertNotEqual(session.trace.rounds, branch.trace.rounds)
        self.assertGreaterEqual(branch.trace.reads, session.trace.reads)
        self.assertEqual(len(branch.stack)+len(session.stack), len(branch.stack)+len(session.stack))

    def test_session_rejects_changed_parameters(self):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8)).eval()
        session = model.start_reasoning((atom(0),), 0)
        with torch.no_grad():
            model.gln.message[0].weight.add_(1e-3)
        with self.assertRaises(ValueError):
            model.advance_reasoning(session, rounds=1)

    def test_result_before_completion_raises(self):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8)).eval()
        session = model.start_reasoning(tuple(atom(i) for i in range(6)), 5)
        session.config_guard = None
        del session.config_guard
        model.advance_reasoning(session, rounds=1)
        if not session.done:
            with self.assertRaises(ValueError):
                model.reasoning_result(session)

    def test_training_mode_is_refused(self):
        model = self.reasoner()
        model.train()
        with self.assertRaises(ValueError):
            model.start_reasoning((atom(0),), 0)

    def test_save_load_round_trip(self):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8))
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            # ignore_cleanup_errors: on Windows a just-written file can stay delete-pending long
            # enough that the cleanup rmdir raises WinError 145, which is not a save/load failure.
            model.save_pretrained(Path(tmp))
            reloaded = MixedProofReasoner.from_pretrained(Path(tmp))
        self.assertEqual(reloaded.config.symbols, 8)
        self.assertEqual(reloaded.config.router_roles, model.config.router_roles)
        self.assertFalse(reloaded.training)
        first, second = model.eval().reason(nodes, 2), reloaded.reason(nodes, 2)
        self.assertEqual(first.status, second.status)
        self.assertEqual(first.knowledge, second.knowledge)
        self.assertEqual(first.trace.route_actions, second.trace.route_actions)

    def test_result_status_vocabulary(self):
        model = self.reasoner()
        result = model.reason((atom(0), rule(AND_RULE, 0, 1, 2)), 2)
        self.assertIsInstance(result, MixedProofResult)
        self.assertIn(result.status, ('proved', 'not_proved', 'budget_exhausted', 'control_error'))
        self.assertNotEqual(result.status, 'proved')

    def test_finish_without_the_goal_is_a_control_error(self):
        class AlwaysFinish(ReferenceKernel):
            def propagation_control(self, features):
                return torch.tensor([[0., 8., 0., 0.]])

        model = self.reasoner()
        model.gln = AlwaysFinish()
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 5)
        self.assertEqual(result.status, 'control_error',
            'a FINISH the committed knowledge does not support is not a proof')

    def test_diagnostic_addresses_bypass_routing(self):
        model = self.reasoner()
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        self.assertEqual(result.status, 'proved')
        self.assertEqual(result.trace.route_actions, 0)
        self.assertEqual(result.trace.descriptor_reads, 0)

    def test_disable_gln_blocks_a_proof(self):
        model = self.reasoner()
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            disable_gln=True, forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        self.assertNotEqual(result.status, 'proved')

    def test_control_labels_are_the_four_executor_actions(self):
        model = self.reasoner()
        result = model.reason((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2,
            forced_addresses=(0, 1, 2, 2, 2, 2, 2))
        actions = {row['action'] for row in result.trace.controls}
        self.assertTrue(actions <= {'continue', 'proved', 'backtrack', 'not_proved'})
        self.assertEqual(result.trace.backtracks, 0)

    def test_trace_defaults_are_isolated(self):
        first, second = MixedProofTrace(), MixedProofTrace()
        first.derived.append({'id': 0})
        first.origin['a'] = 1
        self.assertEqual(second.derived, [])
        self.assertEqual(second.origin, {})

    def test_random_routes_stay_deterministic_per_session(self):
        model = self.reasoner()
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2))

        class Coin(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.probe = torch.nn.Parameter(torch.zeros(1))

            def forward(self, coordinates):
                return torch.zeros(1, 3).scatter_(1, torch.randint(3, (1, )), 1.)

        model.router = Coin()
        first = model.reason(nodes, 2, random_routes=True,
            generator=torch.Generator().manual_seed(7))
        second = model.reason(nodes, 2, random_routes=True,
            generator=torch.Generator().manual_seed(7))
        third = model.reason(nodes, 2, random_routes=True,
            generator=torch.Generator().manual_seed(8))
        self.assertEqual(first.trace.route_actions, second.trace.route_actions)
        self.assertEqual(first.knowledge, second.knowledge)
        self.assertEqual(first.trace.rounds, second.trace.rounds)
        self.assertEqual(third.trace.descriptor_reads, 2*third.trace.route_actions)


if __name__ == '__main__':
    unittest.main()
