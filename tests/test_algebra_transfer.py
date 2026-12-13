"""Tests for the algebra-transfer probe: the semantic checker must be trustworthy on its own.

No weights here. ``algebra_check`` is the only thing that separates "the prover walked a chain" from
"the chain was valid arithmetic", so these tests pin what it accepts, what it rejects, and the
claim-size invariant that keeps the untrained controls honest: premises are the starting equation and
the licensed operations -- never a derived state.
"""

from __future__ import annotations

import random
import unittest

from geolognet.mixed_logic import AND_RULE
from geolognet.mixed_memory import Lemma
from tools import algebra_transfer as algebra


def honest_lemmas(problem, ids):
    """The lemma list a correct solver would certify: one per licensed step, in order."""
    return [Lemma(symbol=ids[f'E{index + 1}'], kind=AND_RULE,
        premises=(ids[f'E{index}'], ids[op.name]), rule_id=index, segment=index, position=index,
        reads=2, rounds=3) for index, op in enumerate(problem['forward'])]


class LinearFamilyTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(20261212)

    def test_walk_never_leaves_the_answer_already_reached(self):
        for steps in (2, 3, 6):
            problem = algebra.make_problem(self.rng, steps, 'linear')
            self.assertFalse(algebra.is_canonical(problem['start']), msg=str(problem))
            self.assertTrue(algebra.is_canonical(problem['states'][-1]), msg=str(problem))

    def test_shortest_solution_is_exactly_two_steps(self):
        # Measured, not assumed: over the licensed operations every reachable equation is two steps
        # from ``x = s`` (clear b, then clear a), so this family cannot test depth -- see the docs.
        for steps in (2, 4, 8, 12):
            problem = algebra.make_problem(self.rng, steps, 'linear')
            self.assertEqual(len(problem['forward']), 2, msg=str(problem['states']))

    def test_checker_accepts_the_honest_chain(self):
        problem = algebra.make_problem(self.rng, 4, 'linear')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 2)
        report = algebra.algebra_check(honest_lemmas(problem, ids), atoms, state_of, op_of, goal,
            problem)
        self.assertTrue(report['legal'], report['failures'])
        self.assertTrue(report['canonical'], report['final'])
        self.assertEqual(report['steps'], len(problem['forward']))

    def test_checker_rejects_an_empty_certificate(self):
        problem = algebra.make_problem(self.rng, 3, 'linear')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 0)
        report = algebra.algebra_check([], atoms, state_of, op_of, goal, problem)
        self.assertFalse(report['legal'])
        self.assertEqual(report['steps'], 0)

    def test_checker_rejects_a_step_that_uses_an_unlicensed_operation(self):
        problem = algebra.make_problem(self.rng, 3, 'linear')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 1)
        lemmas = honest_lemmas(problem, ids)
        lemmas[0] = Lemma(symbol=lemmas[0].symbol, kind=AND_RULE,
            premises=(lemmas[0].premises[0], max(op_of) + 99), rule_id=0, segment=0, position=0)
        report = algebra.algebra_check(lemmas, atoms, state_of, op_of, goal, problem)
        self.assertFalse(report['legal'])
        self.assertTrue(any('no operation' in failure for failure in report['failures']),
            report['failures'])

    def test_checker_rejects_a_chain_that_stops_short(self):
        problem = algebra.make_problem(self.rng, 3, 'linear')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 1)
        lemmas = honest_lemmas(problem, ids)[:-1]  # legal arithmetic, wrong endpoint
        report = algebra.algebra_check(lemmas, atoms, state_of, op_of, goal, problem)
        self.assertTrue(report['legal'], report['failures'])
        self.assertFalse(report['canonical'])

    def test_premises_are_only_the_start_and_the_operations(self):
        problem = algebra.make_problem(self.rng, 4, 'linear')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 2)
        self.assertEqual(atoms[0], ids['E0'])
        self.assertTrue(all(symbol in op_of for symbol in atoms[1:]), atoms)
        self.assertNotIn(goal, atoms)
        for rule in rules:
            self.assertNotIn(rule[3], atoms, 'a derived state must never be a premise')


class PowerFamilyTests(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)

    def test_chain_depth_equals_requested_steps(self):
        for steps in (3, 12, 40):
            problem = algebra.make_problem(self.rng, steps, 'pow')
            self.assertEqual(len(problem['forward']), steps)
            self.assertEqual(len(problem['states']), steps + 1)

    def test_checker_follows_exponent_arithmetic(self):
        problem = algebra.make_problem(self.rng, 8, 'pow')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 1)
        report = algebra.algebra_check(honest_lemmas(problem, ids), atoms, state_of, op_of, goal,
            problem)
        self.assertTrue(report['legal'], report['failures'])
        self.assertTrue(report['canonical'], report['final'])

    def test_checker_catches_a_symbol_reused_for_two_exponents(self):
        problem = algebra.make_problem(self.rng, 6, 'pow')
        atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 0)
        lemmas = honest_lemmas(problem, ids)
        # E1 is certified twice, from a licensed step that yields a different exponent.
        rival = next(symbol for symbol, op in op_of.items() if symbol != lemmas[0].premises[1]
            and op.apply(state_of[ids['E0']]) not in (None, state_of[ids['E1']]))
        clash = Lemma(symbol=lemmas[0].symbol, kind=AND_RULE, premises=(ids['E0'], rival),
            rule_id=9, segment=0, position=0)
        report = algebra.algebra_check([lemmas[0], clash] + lemmas[1:], atoms, state_of, op_of, goal,
            problem)
        self.assertFalse(report['legal'])
        self.assertTrue(any('already means' in failure for failure in report['failures']),
            report['failures'])

    def test_clause_text_round_trips_through_the_deep_parser(self):
        from tools.deep_mixed_logic import parse_deep_problem
        for family in ('linear', 'pow'):
            for steps in (2, 5):
                problem = algebra.make_problem(self.rng, steps, family)
                atoms, rules, goal, ids, state_of, op_of = algebra.compile_problem(problem, self.rng, 0)
                text = algebra.clauses(problem, ids)
                parsed_atoms, parsed_rules, parsed_goal = parse_deep_problem(text)
                self.assertEqual(len(parsed_atoms), len(atoms), f'{family}/{steps}: {text}')
                self.assertEqual(len(parsed_rules), len(rules), f'{family}/{steps}: {text}')
                self.assertEqual(len(parsed_atoms), 1 + len(problem['forward']),
                    f'{family}/{steps}: {text}')


class OpLegalityTests(unittest.TestCase):
    def test_division_refuses_a_non_divisible_state(self):
        self.assertIsNone(algebra.Op('div3', 'div', 3).apply((2, 1, 1)))
        self.assertEqual(algebra.Op('div3', 'div', 3).apply((3, 0, 6)), (1, 0, 2))

    def test_exponent_subtraction_refuses_to_go_negative(self):
        self.assertIsNone(algebra.Op('minus4', 'minus', 4, family='pow').pow_apply(3))
        self.assertEqual(algebra.Op('minus4', 'minus', 4, family='pow').pow_apply(9), 5)

    def test_negative_values_get_parser_safe_names(self):
        self.assertEqual(algebra.op_name('add', -3), 'addn3')
        self.assertEqual(algebra.op_name('plus', 3), 'plus3')


if __name__ == '__main__':
    unittest.main(verbosity=2)
