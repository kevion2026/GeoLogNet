"""Depth curriculum, on-policy control labelling and the dead-read probe.

These cover the stage-4 rewrite in ``tools/train_mixed_logic``: which decisions a control row may
honestly carry, that a collected row is the same tensor the executor feeds the head, the two control
flag contracts, and that the chain generator really produces the hop count it claims.
``ReferenceKernel`` (from ``test_mixed_logic``) is a Python stand-in for the learned heads, so the
collection tests below are plumbing checks. Whether the trained model extrapolates to eight hops is
answered by ``docs/measurements/mixed-logic-depth-control-20261212-seed-*.json``, not here.
"""
import inspect
import random
import unittest
from dataclasses import asdict

import torch

from geolognet import (AND_RULE, ATOM, OR_RULE, Knowledge, LogicNode, MixedLogicConfig,
    MixedProofReasoner)
from geolognet.mixed_logic import CONTROL_EXHAUSTION, CONTROL_NAMES
from tests.test_mixed_logic import ReferenceKernel, atom, rule
from tools.eval_mixed_logic import dead_needed_rounds, dead_reads, goal_cone
from tools.train_mixed_logic import (NEGATIVE_STYLES, balance_labels, build_problem, chain,
    chain_split, control_batch, control_flags, control_label, max_distractors,
    onpolicy_control_batch)


class ControlLabelTest(unittest.TestCase):
    def test_own_knowledge_is_the_only_proved_trigger(self):
        # Failure flags notwithstanding, a goal the model has actually reached ends the proof. That
        # is the same test `reasoning_result` uses to veto a FINISH, so head and verdict agree.
        self.assertEqual(control_label({7}, 7, stack_depth=0, active_leaves=9,
            lookup_failed=True, repeated_state=True), 1)

    def test_a_branch_with_nothing_left_returns_to_the_parent(self):
        self.assertEqual(control_label(set(), 7, stack_depth=4, active_leaves=0,
            lookup_failed=False, repeated_state=False), 2)
        self.assertEqual(control_label(set(), 7, stack_depth=0, active_leaves=0,
            lookup_failed=False, repeated_state=False), 3)

    def test_a_failed_lookup_backtracks_only_if_there_is_somewhere_to_go(self):
        self.assertEqual(control_label(set(), 7, stack_depth=1, active_leaves=3,
            lookup_failed=True, repeated_state=False), 2)
        self.assertEqual(control_label(set(), 7, stack_depth=0, active_leaves=3,
            lookup_failed=True, repeated_state=False), 3)

    def test_a_repeated_state_ends_the_search(self):
        """Backtracking into a state the session has already seen is the loop, not the escape."""
        for stack_depth in (0, 1, 9):
            self.assertEqual(control_label(set(), 7, stack_depth=stack_depth, active_leaves=4,
                lookup_failed=False, repeated_state=True), 3)
            self.assertEqual(control_label(set(), 7, stack_depth=stack_depth, active_leaves=0,
                lookup_failed=True, repeated_state=True), 3)

    def test_work_still_available_is_continue(self):
        self.assertEqual(control_label(set(), 7, stack_depth=2, active_leaves=1,
            lookup_failed=False, repeated_state=False), 0)
        self.assertEqual(control_label({1, 2}, 7, stack_depth=0, active_leaves=8,
            lookup_failed=False, repeated_state=False), 0)

    def test_labels_cannot_read_the_future(self):
        """No argument may name a premise or its productivity, so a label cannot leak the answer."""
        parameters = set(inspect.signature(control_label).parameters)
        self.assertEqual(parameters, {'known', 'goal', 'stack_depth', 'active_leaves',
            'lookup_failed', 'repeated_state'})
        for smuggled in ('nodes', 'useful', 'order', 'entailed'):
            with self.assertRaises(TypeError):
                control_label(set(), 7, stack_depth=0, active_leaves=2, lookup_failed=False,
                    repeated_state=False, **{smuggled: ()})

    def test_every_action_is_reachable(self):
        reached = {control_label({1}, 1, stack_depth=0, active_leaves=0, lookup_failed=False,
            repeated_state=False),
            control_label(set(), 1, stack_depth=0, active_leaves=0, lookup_failed=False,
                repeated_state=False),
            control_label(set(), 1, stack_depth=2, active_leaves=0, lookup_failed=True,
                repeated_state=False),
            control_label(set(), 1, stack_depth=0, active_leaves=1, lookup_failed=False,
                repeated_state=False)}
        self.assertEqual(reached, set(range(4)))


class ControlContractTest(unittest.TestCase):
    def reasoner(self, **overrides):
        return MixedProofReasoner(MixedLogicConfig(symbols=8, **overrides)).eval()

    def test_default_config_keeps_the_measured_ratio_contract(self):
        model = self.reasoner()
        self.assertEqual(model.config.control_exhaustion, 'ratio')
        session = model.start_reasoning((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2)
        flags = model.control_features(session.workspace.state, session)[0][0, 2:].tolist()
        self.assertEqual(flags, [0., 0., 0., 0., 0., 1.])

    def test_remaining_contract_carries_the_boolean_exhaustion_flag(self):
        model = self.reasoner(control_exhaustion='remaining')
        session = model.start_reasoning((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2)
        flags = model.control_features(session.workspace.state, session)[0][0, 2:].tolist()
        self.assertEqual(flags, [0., 0., 1., 0., 0., 1.])

    def test_a_checkpoint_config_without_the_field_still_loads(self):
        stored = {k: v for k, v in asdict(MixedLogicConfig(symbols=9)).items()
                  if k != 'control_exhaustion'}
        self.assertEqual(MixedLogicConfig(**stored).control_exhaustion, 'ratio')

    def test_only_the_documented_contracts_exist(self):
        self.assertEqual(CONTROL_EXHAUSTION, ('ratio', 'remaining'))
        with self.assertRaises(ValueError):
            MixedLogicConfig(control_exhaustion='both')
        with self.assertRaises(ValueError):
            MixedLogicConfig(symbols='8')

    def test_teacher_flags_match_the_runtime_contract(self):
        for contract in CONTROL_EXHAUSTION:
            ratio = control_flags(contract, stack_depth=4, max_stack=32, streak=8, rounds=16,
                max_rounds=128, unread=3, nodes=9)
            if contract == 'ratio':
                self.assertEqual(ratio, [0., 1., .125, 1., .125, 1/3])
            else:
                self.assertEqual(ratio, [0., 1., 1/3, 1., .125, 1.])
            self.assertEqual(len(ratio), 6)

    def test_head_input_width_matches_the_head(self):
        model = self.reasoner()
        session = model.start_reasoning((atom(0), atom(1)), 0)
        head_input, comparison = model.control_features(session.workspace.state, session)
        self.assertEqual(head_input.shape, (1, model.gln.propagation_control[0].in_features))
        self.assertEqual(comparison.shape[-1], 2)

    def test_collected_row_is_the_row_the_head_sees(self):
        torch.manual_seed(0)
        model = self.reasoner()
        session = model.start_reasoning((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2)
        with torch.no_grad():
            head_input = model.control_features(session.workspace.state, session)[0]
            logits = model.gln.propagation_control(head_input)
            expected = float(logits.softmax(-1)[0, int(logits.argmax(-1)[0])])
        model.advance_reasoning(session, rounds=1)
        self.assertEqual(len(session.trace.controls), 1)
        self.assertAlmostEqual(session.trace.controls[0]['confidence'], expected, places=6)

    def test_reading_features_leaves_the_session_alone(self):
        torch.manual_seed(0)
        model = self.reasoner()
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2))
        probed = model.start_reasoning(nodes, 2)
        twin = model.start_reasoning(nodes, 2)
        model.control_features(probed.workspace.state, probed)
        model.control_features(probed.workspace.state, probed)
        for counter in ('reads', 'rounds', 'comparison_calls', 'route_actions', 'backtracks',
                        'rejected_streak'):
            self.assertEqual(getattr(probed.trace, counter), getattr(twin.trace, counter), counter)


class OnPolicyCollectionTest(unittest.TestCase):
    """ReferenceKernel decides the way ``control_label`` reads the flags, so coverage is checkable."""

    def reasoner(self, **overrides):
        model = MixedProofReasoner(MixedLogicConfig(symbols=8, **overrides)).eval()
        model.gln = ReferenceKernel()
        return model

    def test_forced_rollouts_reach_a_terminal_label_for_every_problem(self):
        problems = [((atom(0),), 0), ((atom(1),), 5), ((atom(2), atom(3)), 2),
            ((atom(4), atom(6)), 7)]
        rows, labels, buckets, stats = onpolicy_control_batch(self.reasoner(), problems,
            max_events=24, mode='forced')
        self.assertEqual(len(rows), len(labels))
        self.assertEqual(len(rows), len(buckets))
        self.assertEqual(stats['problems'], len(problems))
        self.assertEqual(stats['capped'], 0)
        self.assertEqual(sum(stats['terminal'].values()), len(problems))
        self.assertIn('proved', stats['terminal'])
        self.assertGreater(len(set(labels)), 1)
        self.assertTrue(all(value in CONTROL_NAMES for value in stats['terminal']))

    def test_collection_is_not_mode_dependent(self):
        """A training loop leaves the model in train mode, and collection must still run.

        ``start_reasoning`` refuses train mode by design, so the collector switches to eval itself.
        It used to inherit eval mode from the untrained-head evaluation that happens to run earlier,
        which is skipped when the report carries no chain problems.
        """
        model = self.reasoner()
        model.train()
        problems = [((atom(0),), 0), ((atom(1),), 5)]
        rows, labels, buckets, stats = onpolicy_control_batch(model, problems, max_events=12)
        self.assertEqual(len(rows), len(labels))
        self.assertEqual(len(rows), len(buckets))
        self.assertTrue(model.training, 'train mode restored')

    def test_greedy_statuses_follow_the_executor_verdict(self):
        problems = [((atom(0),), 0), ((atom(1),), 1), ((atom(2),), 6), ((atom(3),), 7)]
        rows, labels, buckets, stats = onpolicy_control_batch(self.reasoner(), problems,
            max_events=24, mode='greedy')
        self.assertEqual(stats['statuses'].get('proved'), 2)
        self.assertEqual(stats['statuses'].get('not_proved'), 2)
        self.assertEqual(stats['capped'], 0)

    def test_rows_are_bounded_by_the_event_cap(self):
        problems = [((atom(0), rule(AND_RULE, 0, 1, 2)), 2)] * 6
        rows, labels, buckets, stats = onpolicy_control_batch(self.reasoner(), problems,
            max_events=2, mode='forced')
        self.assertLessEqual(stats['mean_events'], 2)
        self.assertLessEqual(len(rows), 2*len(problems))

    def test_collection_does_not_touch_parameters(self):
        model = self.reasoner()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        onpolicy_control_batch(model, [((atom(0), atom(1)), 1)], max_events=8, mode='forced')
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)

    def test_active_histogram_is_recorded(self):
        rows, labels, buckets, stats = onpolicy_control_batch(self.reasoner(),
            [((atom(0),), 0), ((atom(1),), 4)], max_events=12, mode='forced')
        self.assertEqual(sum(stats['active_histogram'].values()), len(rows))
        self.assertIn('1', stats['active_histogram'])


class BalanceLabelsTest(unittest.TestCase):
    def test_classes_are_equalised(self):
        labels = [0]*400+[1]*8+[3]*4
        rows = [torch.zeros(2) for _ in labels]
        _, balanced, info = balance_labels(rows, labels, 0, per_class=10)
        self.assertEqual([balanced.count(0), balanced.count(1), balanced.count(3)], [10, 10, 10])
        self.assertEqual(info['per_class'], 10)
        self.assertEqual(info['rows'], 30)

    def test_default_target_is_the_median_class_size(self):
        labels = [0]*500+[1]*20+[2]*10+[3]*30
        rows = [torch.zeros(2) for _ in labels]
        _, balanced, info = balance_labels(rows, labels, 1)
        self.assertEqual(info['per_class'], 25)
        self.assertEqual(info['rows'], 100)

    def test_continue_is_spread_over_remaining_premise_counts(self):
        # Skewed the way a real rollout is skewed: nearly all `continue` rows have many leaves left.
        labels, buckets = [], []
        for active in (8, 7, 6, 5, 4):
            labels += [0]*active
            buckets += [active]*active
        labels += [3]*3
        buckets += [0]*3
        rows = [torch.zeros(2) for _ in labels]
        _, balanced, info = balance_labels(rows, labels, 2, per_class=12, buckets=buckets)
        kept = {key: value['kept'] for key, value in info['continue_buckets'].items()}
        self.assertEqual(sorted(kept), ['4', '5', '6', '7', '8'])
        self.assertEqual(len(set(kept.values())), 1, kept)
        self.assertEqual(balanced.count(0), sum(kept.values()))
        self.assertEqual(balanced.count(3), 12)

    def test_without_buckets_the_shape_is_plain_equalisation(self):
        labels = [0]*50+[1]*2
        rows = [torch.zeros(2) for _ in labels]
        _, balanced, info = balance_labels(rows, labels, 3, per_class=6)
        self.assertEqual([balanced.count(0), balanced.count(1)], [6, 6])
        self.assertEqual(info['continue_buckets'], {})


class DepthCurriculumTest(unittest.TestCase):
    def test_chain_has_exactly_the_requested_hops(self):
        for depth in range(1, 9):
            for family in ('and', 'or', 'mixed'):
                nodes, goal = build_problem(random.Random(depth), family, depth, 0, True)
                order, states, useful, entailed = chain(nodes, goal)
                self.assertTrue(entailed, f'{family} depth {depth}')
                self.assertEqual(len(nodes), 2*depth+1, f'{family} depth {depth}')
                self.assertEqual(len([n for n in nodes if n.kind != ATOM]), depth)
                fired = sum(1 for i, hit in zip(order, useful) if hit and nodes[i].kind)
                self.assertEqual(fired, depth, f'{family} depth {depth} productive rule reads')

    def test_negatives_are_never_entailed(self):
        for depth in range(1, 9):
            for style in NEGATIVE_STYLES:
                nodes, goal = build_problem(random.Random(100+depth), 'mixed', depth, 0, False,
                    style=style)
                self.assertFalse(chain(nodes, goal)[3], f'depth {depth} {style} leaked')
                self.assertIn(len(nodes), (2*depth, 2*depth+1), f'depth {depth} {style}')

    def test_decoy_negative_names_the_goal_without_entailing_it(self):
        nodes, goal = build_problem(random.Random(7), 'mixed', 3, 0, False, style='decoy-rule')
        naming = [n for n in nodes if n.kind and n.consequent == goal]
        self.assertEqual(len(naming), 1)
        self.assertEqual(naming[0].kind, AND_RULE)
        for symbol in naming[0].antecedents:
            self.assertNotIn(symbol, [n.consequent for n in nodes if n.kind and n is not naming[0]])

    def test_split_cycles_negative_styles(self):
        cell = chain_split(3, 6, 'mixed', 4, 26)
        sizes = sorted(len(nodes) for nodes, _ in cell)
        self.assertEqual(sizes.count(8), 2, 'two drop-rule negatives of nine minus one')
        self.assertEqual(sizes.count(9), 4)
        self.assertEqual(sum(1 for p in cell if chain(*p)[3]), 3)

    def test_split_content_is_unique_and_disjoint_across_seeds(self):
        from tools.train_mixed_logic import problem_key
        left = chain_split(11, 6, 'and', 5, 26)
        right = chain_split(29, 6, 'and', 5, 26)
        self.assertEqual(len({problem_key(*p) for p in left}), len(left))
        self.assertFalse({problem_key(*p) for p in left} & {problem_key(*p) for p in right})

    def test_distractors_are_capped_by_the_symbol_table(self):
        self.assertEqual(max_distractors(8), 2)
        self.assertEqual(max_distractors(11), 0)
        nodes, goal = chain_split(5, 2, 'mixed', 8, 26, distractors=99)[0]
        self.assertLessEqual(len(nodes), 26)
        self.assertTrue(chain(nodes, goal)[3])

    def test_teacher_batch_follows_the_chosen_contract(self):
        model = MixedProofReasoner(MixedLogicConfig(symbols=12)).eval()
        problems = [((atom(0), atom(1), rule(AND_RULE, 0, 1, 2)), 2)]
        for contract in CONTROL_EXHAUSTION:
            rows, flags, labels = control_batch(model, problems, contract)
            self.assertEqual(flags.shape[1], 6)
            self.assertTrue(set(labels.tolist()) <= {0, 1, 3}, f'{contract} label set')
            last = set(flags[:, 5].tolist())
            self.assertTrue(last <= {0., 1.} if contract == 'remaining' else not last <= {0., 1.},
                f'{contract} last flag {sorted(last)}')
        ratio = control_batch(model, problems, 'ratio')[1]
        remaining = control_batch(model, problems, 'remaining')[1]
        self.assertFalse(torch.equal(ratio[:, 2], remaining[:, 2]))


class DeadReadProbeTest(unittest.TestCase):
    def test_goal_cone_names_the_rules_that_can_reach_the_goal(self):
        nodes = (atom(0), atom(1), rule(AND_RULE, 0, 1, 2), rule(AND_RULE, 2, 3, 4),
            rule(OR_RULE, 9, 8, 4))
        self.assertEqual(goal_cone(nodes, 4), {2, 3, 4})
        self.assertEqual(goal_cone(nodes, 0), set())

    def test_dead_round_counting_ignores_useful_reads_and_unneeded_rules(self):
        attempts = [dict(round=0, address=2, applicable=False),
            dict(round=1, address=0, applicable=True),
            dict(round=2, address=3, applicable=True),
            dict(round=3, address=7, applicable=False)]
        self.assertEqual(dead_needed_rounds(attempts, {2, 3}), [0])
        self.assertEqual(dead_needed_rounds(attempts, set()), [])
        self.assertEqual(dead_needed_rounds([], {2}), [])

    def test_probe_reports_no_runs_for_an_all_negative_group(self):
        torch.manual_seed(0)
        model = MixedProofReasoner(MixedLogicConfig(symbols=8)).eval()
        problems = [((atom(0), rule(AND_RULE, 0, 1, 2)), 2)]
        self.assertFalse(chain(*problems[0])[3])
        value = dead_reads(model, problems, torch.device('cpu'))
        self.assertEqual(value['runs'], 0)
        self.assertEqual(value['rate'], 0.0)
        self.assertIsNone(value['mean_first_round'])

    def test_probe_shape_on_a_positive_group(self):
        torch.manual_seed(0)
        model = MixedProofReasoner(MixedLogicConfig(symbols=12)).eval()
        problems = [p for p in chain_split(7, 4, 'and', 2, 12) if chain(*p)[3]]
        value = dead_reads(model, problems, torch.device('cpu'))
        self.assertEqual(value['runs'], len(problems))
        self.assertTrue(0.0 <= value['rate'] <= 1.0)
        self.assertGreaterEqual(value['dead_reads_per_run'], 0.0)


if __name__ == '__main__':
    unittest.main()
