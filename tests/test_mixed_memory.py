"""Tests for ``geolognet.mixed_memory``: segmentation, lemma memory, and the verifier.

``MixedProofReasoner`` weights are not involved here: every prover test swaps in a Python closure
oracle (``oracle_reason``) that decides ``proved`` by re-deriving the segment itself. That keeps the
subject under test the *loop* -- how a deep problem is cut into segments, what the ledger stores, and
whether the certificate replays -- while the question "can the trained network prove an 8-hop segment"
stays with ``tools/train_mixed_logic.py`` and ``docs/measurements/``.
"""
import json
import unittest

from geolognet import AND_RULE, ATOM, Knowledge, LogicNode, MixedLogicConfig, MixedProofReasoner, \
    MixedProofResult, MixedProofTrace, OR_RULE
from geolognet.mixed_memory import (DeepMixedProver, DeepProof, Lemma, LemmaLedger,
    MixedMemoryConfig, SegmentReport, chain_problem, verify_certificate)

GIVEN = 0  # chain_problem always starts from symbol 0


def oracle_reason(model, *, succeed=True):
    """Replace ``model.reason`` with a Python closure over the segment it is handed.

    It also emits ``trace.derived`` rows, because ``prove`` now refuses to certify a rule the trace
    does not show being committed from that rule's own node. A test double that skipped the trace
    would be testing a contract the real executor does not offer.
    """
    def reason(nodes, goal, **kwargs):
        known = {node.consequent for node in nodes if node.kind == ATOM}
        attempts, derived, changed = [], [], True
        while changed:
            changed = False
            for address, node in enumerate(nodes):
                if node.kind == ATOM:
                    continue
                ignitable = (known >= set(node.antecedents) if node.kind == AND_RULE
                    else bool(known & set(node.antecedents)))
                attempts.append(dict(applicable=ignitable))
                if ignitable and node.consequent not in known:
                    known.add(node.consequent)
                    derived.append(dict(id=address, added=[node.consequent], kind=node.kind,
                        sources=[address], created_step=len(derived)))
                    changed = True
        trace = MixedProofTrace(reads=len(nodes), rounds=len(nodes) + 1,
            route_actions=3 * len(nodes), descriptor_reads=len(nodes), backtracks=0,
            kernel_calls=len(nodes), control_calls=len(nodes) + 1,
            peak_stack_depth=min(2, len([n for n in nodes if n.kind != ATOM])), attempts=attempts,
            derived=derived)
        status = 'proved' if (succeed and goal in known) else 'not_proved'
        return MixedProofResult(status=status, knowledge=Knowledge(frozenset(known), goal),
            trace=trace)
    model.reason = reason
    return model


def tiny_model(symbols=26):
    return MixedProofReasoner(MixedLogicConfig(symbols=symbols)).eval()


class ConfigTests(unittest.TestCase):
    def test_rejects_nonsense(self):
        for kwargs in (dict(segment_hops=0), dict(max_depth=-1), dict(capacity=0),
                dict(segment_letters=1), dict(segment_hops='8'), dict(capacity=True)):
            with self.assertRaises(ValueError):
                MixedMemoryConfig(**kwargs)

    def test_theoretical_depth_follows_memory(self):
        self.assertEqual(MixedMemoryConfig(segment_hops=8, capacity=128).theoretical_depth(), 1024)
        self.assertEqual(MixedMemoryConfig(segment_hops=8, capacity=128, max_depth=3)
            .theoretical_depth(), 24)

    def test_chain_problem_is_wider_than_the_symbol_table(self):
        atoms, rules, goal = chain_problem(16)
        self.assertEqual(len(rules), 16)
        self.assertEqual(goal, 33)
        touched = {GIVEN} | set(atoms) | {symbol for rule in rules for symbol in rule[1:]}
        self.assertEqual(len(touched), 33)  # > 26 letters, so one run cannot hold it
        self.assertEqual(chain_problem(4, kind=OR_RULE)[1][0][0], OR_RULE)
        with self.assertRaises(ValueError):
            chain_problem(0)
        with self.assertRaises(ValueError):
            chain_problem(4, kind=ATOM)


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.atoms, self.rules, self.goal = chain_problem(6)
        self.lemmas = [Lemma(symbol=consequent, kind=AND_RULE, premises=(left, right),
            rule_id=index, segment=0, position=index)
            for index, (kind, left, right, consequent) in enumerate(self.rules)]

    def test_accepts_a_genuine_certificate(self):
        self.assertTrue(verify_certificate(set(self.atoms), self.rules, self.lemmas, self.goal))

    def test_rejects_a_rule_the_problem_does_not_contain(self):
        tampered = list(self.lemmas)
        tampered[2] = replace_at(tampered[2], rule_id=4)
        self.assertFalse(verify_certificate(set(self.atoms), self.rules, tampered, self.goal))

    def test_rejects_an_invented_conclusion(self):
        tampered = list(self.lemmas)
        tampered[3] = replace_at(tampered[3], kind=OR_RULE)
        self.assertFalse(verify_certificate(set(self.atoms), self.rules, tampered, self.goal))

    def test_rejects_a_step_that_outruns_its_premises(self):
        self.assertFalse(verify_certificate(set(self.atoms), self.rules, self.lemmas[::-1],
            self.goal))

    def test_rejects_a_missing_link(self):
        self.assertFalse(verify_certificate(set(self.atoms), self.rules, self.lemmas[:4], self.goal))

    def test_rejects_an_out_of_range_rule_id(self):
        bogus = [replace_at(self.lemmas[0], rule_id=99)] + self.lemmas[1:]
        self.assertFalse(verify_certificate(set(self.atoms), self.rules, bogus, self.goal))

    def test_distractor_rules_do_not_weaken_the_certificate(self):
        extra = self.rules + [(AND_RULE, GIVEN, 2, 1234)]
        self.assertTrue(verify_certificate(set(self.atoms), extra, self.lemmas, self.goal))


def replace_at(lemma, **overrides):
    from dataclasses import replace
    return replace(lemma, **overrides)


class LedgerTests(unittest.TestCase):
    def test_records_are_visible_at_later_positions(self):
        ledger = LemmaLedger(MixedMemoryConfig(capacity=64))
        lemma = Lemma(symbol=81, kind=AND_RULE, premises=(79, 80), rule_id=39, segment=4, position=0)
        stored = ledger.record(lemma)
        self.assertEqual(stored.position, 0)
        for index in range(5):  # the clock moves on; the fact stays addressable
            ledger.record(Lemma(symbol=100 + index, kind=AND_RULE, premises=(0, 1), rule_id=index,
                segment=index, position=0))
        self.assertEqual(ledger.justification(81), ['79&80>81'])
        self.assertEqual(ledger.proven, {81} | {100 + i for i in range(5)})

    def test_repeated_symbol_is_not_rewritten(self):
        ledger = LemmaLedger()
        lemma = Lemma(symbol=5, kind=AND_RULE, premises=(3, 4), rule_id=1, segment=0, position=0)
        ledger.record(lemma)
        again = ledger.record(lemma)
        self.assertIs(again, ledger.lemmas[5])
        self.assertEqual(len(ledger.edges), 1)

    def test_capacity_raises_instead_of_losing_a_proof(self):
        ledger = LemmaLedger(MixedMemoryConfig(capacity=3))
        for index in range(3):
            ledger.record(Lemma(symbol=index, kind=AND_RULE, premises=(0, 1), rule_id=index,
                segment=0, position=0))
        with self.assertRaises(MemoryError):
            ledger.record(Lemma(symbol=9, kind=AND_RULE, premises=(0, 1), rule_id=9, segment=1,
                position=0))
        self.assertEqual(ledger.stats()['lemmas'], 3)

    def test_or_lemma_is_described_by_its_operator(self):
        self.assertEqual(Lemma(symbol=7, kind=OR_RULE, premises=(5, 6), rule_id=0, segment=0,
            position=0).describe(), '5|6>7')


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig())

    def test_plan_orders_by_dependency_and_skips_unreachable_rules(self):
        atoms, rules, goal = chain_problem(5)
        rules = rules + [(AND_RULE, 0, 2, 900), (AND_RULE, 900, 0, 901)]  # irrelevant branch
        order = self.prover.plan(set(atoms), rules, goal, set())
        self.assertEqual(order, [0, 1, 2, 3, 4])

    def test_plan_uses_certified_lemmas_as_premises(self):
        atoms, rules, goal = chain_problem(6)  # conclusions 3,5,7,9,11,13
        self.assertEqual(self.prover.plan(set(atoms), rules, goal, set()), [0, 1, 2, 3, 4, 5])
        # 7 already certified: the cone stops there instead of re-walking hops 1-2.
        self.assertEqual(self.prover.plan(set(atoms), rules, goal, {7}), [3, 4, 5])
        self.assertEqual(self.prover.missing_premises(set(atoms), rules, goal, {7}), [])

    def test_plan_returns_none_when_a_premise_is_unsupplied(self):
        atoms, rules, goal = chain_problem(4)
        rules[1] = (AND_RULE, 777, 4, 5)
        self.assertIsNone(self.prover.plan(set(atoms), rules, goal, set()))
        self.assertEqual(self.prover.missing_premises(set(atoms), rules, goal, set()), [777])

    def test_segment_rebinds_onto_letters(self):
        atoms, rules, goal = chain_problem(40)
        batch = list(range(8))
        nodes, binding, letter = self.prover.segment_nodes(rules, batch, {0, 81} | set(atoms))
        self.assertTrue(all(0 <= node.consequent < 26 for node in nodes))
        self.assertTrue(all(all(0 <= symbol < 26 for symbol in node.antecedents)
            for node in nodes if node.kind != ATOM))
        self.assertEqual([node.kind for node in nodes].count(ATOM), len(binding) - 8)
        self.assertEqual(letter, binding[17])  # rules[7] concludes symbol 17

    def test_segment_reports_width_instead_of_overflowing(self):
        atoms, rules, goal = chain_problem(16)
        prover = DeepMixedProver(oracle_reason(tiny_model()),
            MixedMemoryConfig(segment_letters=10))
        nodes, _, count = prover.segment_nodes(rules, list(range(8)), set(atoms))
        self.assertEqual(nodes, [])
        self.assertEqual(count, 17)


class ProverTests(unittest.TestCase):
    def test_deep_chain_is_certified_segment_by_segment(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=8))
        proof = prover.prove(*chain_problem(64))
        self.assertEqual(proof.status, 'proved')
        self.assertTrue(proof.proved and proof.verified)
        self.assertEqual(proof.certified, 64)
        self.assertEqual(len(proof.segments), 8)
        self.assertEqual([row.depth for row in proof.segments], [8] * 8)
        self.assertEqual([row.target for row in proof.segments], [17, 33, 49, 65, 81, 97, 113, 129])
        self.assertEqual({row.index for row in proof.segments}, set(range(8)))

    def test_depth_is_additive_across_calls_on_one_ledger(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=8))
        ledger = LemmaLedger(MixedMemoryConfig(segment_hops=8))
        first = prover.prove(*chain_problem(24), ledger=ledger)
        self.assertEqual(len(first.segments), 3)
        second = prover.prove(*chain_problem(64), ledger=ledger)
        self.assertEqual(second.status, 'proved')
        self.assertEqual(len(second.segments), 5)  # only the missing part of the chain
        self.assertEqual(second.certified, 64)
        self.assertTrue(all(row.index >= 3 for row in second.segments[1:]))
        self.assertTrue(second.verified)

    def test_segment_numbers_stay_unique_across_shared_ledgers(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=4))
        ledger = LemmaLedger(MixedMemoryConfig(segment_hops=4))
        prover.prove(*chain_problem(8), ledger=ledger)
        second = prover.prove(*chain_problem(16), ledger=ledger)
        self.assertEqual([row.index for row in second.segments], [2, 3])
        self.assertTrue(second.proved)

    def test_certificate_order_is_certification_order(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=3))
        proof = prover.prove(*chain_problem(12))
        self.assertEqual([lemma.symbol for lemma in proof.lemmas],
            [rule[3] for rule in chain_problem(12)[1]])
        self.assertTrue(json.loads(json.dumps(proof.as_dict()))['proved'])

    def test_broken_chain_reports_no_progress_without_certifying(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=8))
        atoms, rules, goal = chain_problem(24)
        rules[11] = (AND_RULE, 999, rules[11][2], rules[11][3])
        proof = prover.prove(atoms, rules, goal)
        self.assertEqual(proof.status, 'no_progress')
        self.assertFalse(proof.proved)
        self.assertEqual(proof.certified, 0)
        self.assertIn('999', ' '.join(proof.failures))

    def test_failing_segment_is_reported_as_segment_failed(self):
        prover = DeepMixedProver(oracle_reason(tiny_model(), succeed=False),
            MixedMemoryConfig(segment_hops=8))
        proof = prover.prove(*chain_problem(16))
        self.assertEqual(proof.status, 'segment_failed')
        self.assertFalse(proof.verified)
        self.assertEqual(len(proof.segments), 1)
        self.assertIn('segment 0', ' '.join(proof.failures))

    def test_model_claiming_success_without_the_goal_is_not_certified(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=8))
        prover.model.reason = lambda nodes, goal, **kwargs: MixedProofResult(status='proved',
            knowledge=Knowledge(frozenset({0, 1}), goal), trace=MixedProofTrace(reads=4, rounds=5))
        proof = prover.prove(*chain_problem(16))
        self.assertEqual(proof.status, 'segment_failed')
        self.assertFalse(proof.proved)

    def test_max_depth_is_a_hard_ceiling(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()),
            MixedMemoryConfig(segment_hops=8, max_depth=16))
        proof = prover.prove(*chain_problem(64))
        self.assertEqual(proof.status, 'depth_limit')
        self.assertEqual(proof.certified, 16)
        self.assertFalse(proof.proved)

    def test_memory_capacity_is_reported_as_memory_full(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()),
            MixedMemoryConfig(segment_hops=8, capacity=12))
        proof = prover.prove(*chain_problem(64))
        self.assertEqual(proof.status, 'memory_full')
        self.assertEqual(proof.certified, 12)
        self.assertIn('capacity', ' '.join(proof.failures))

    def test_goal_already_given_needs_no_segment(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig())
        proof = prover.prove([0, 3], [(AND_RULE, 0, 2, 3)], 3)
        self.assertEqual(proof.status, 'already_given')
        self.assertTrue(proof.verified)
        self.assertEqual(proof.segments, [])

    def test_narrow_segment_reports_too_wide(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()),
            MixedMemoryConfig(segment_hops=8, segment_letters=10))
        proof = prover.prove(*chain_problem(16))
        self.assertEqual(proof.status, 'too_wide')
        self.assertIn('segment_letters=10', ' '.join(proof.failures))

    def test_cost_accounting_sums_the_segments(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=4))
        proof = prover.prove(*chain_problem(8))
        self.assertEqual(proof.cost['reads'], sum(row.reads for row in proof.segments))
        # A segment is handed only what already exists: 5 in-hand symbols + 4 rules, then 5 + 4 again.
        self.assertEqual([row.nodes for row in proof.segments], [9, 9])
        self.assertEqual([row.reads for row in proof.segments], [9, 9])
        self.assertEqual(proof.cost['rounds'], 20)
        self.assertIsInstance(proof.segments[0], SegmentReport)

    def test_a_segment_never_receives_its_own_conclusion_as_a_premise(self):
        # If the prover bound the goal letter as an atom, the segment would be trivially "proved".
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=4))
        atoms, rules, goal = chain_problem(8)
        nodes, binding, letter = prover.segment_nodes(rules, [0, 1, 2, 3], set(atoms))
        self.assertNotIn(letter, [node.consequent for node in nodes if node.kind == ATOM])
        self.assertEqual(letter, binding[9])

    def test_rejects_malformed_rules(self):
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig())
        for rules in ([[0, 1, 2]], [[AND_RULE, 0, 1, 2, 3]], [[7, 0, 1, 2]], [[ATOM, 1, 2, 3]]):
            with self.assertRaises(ValueError):
                prover.prove([0, 1, 2], rules, 9)

    def test_rejects_segment_wider_than_the_checkpoint_table(self):
        with self.assertRaises(ValueError):
            DeepMixedProver(oracle_reason(tiny_model(symbols=8)), MixedMemoryConfig())

    def test_rejects_a_non_reasoner(self):
        with self.assertRaises(ValueError):
            DeepMixedProver(object(), MixedMemoryConfig())

    def test_proved_always_means_verified(self):
        # A status of ``proved`` whose replay fails must not report ``proved`` through ``.proved``.
        proof = DeepProof(status='proved', goal=3, verified=False)
        self.assertFalse(proof.proved)
        self.assertTrue(DeepProof(status='proved', goal=3, verified=True).proved)


class CertificateHonestyTests(unittest.TestCase):
    """A lemma must cite a derivation the network actually made, not one the rule set allows.

    `commit_predicted=True` lets the GLN name its own conclusion; the rule's `consequent` field is
    never consulted. `prove` used to write a lemma for every planned rule regardless, so a segment that
    ended `proved` on the goal letter alone still produced a certificate claiming two intermediate
    derivations -- a valid replay of a proof nobody ran. These pin the gate that stops it.
    """

    def cheat(self, model, rows):
        """A reasoner that reports `proved` for the goal letter and commits only `rows`."""
        def reason(nodes, goal, **kwargs):
            trace = MixedProofTrace(reads=len(nodes), rounds=len(nodes), route_actions=0,
                descriptor_reads=0, backtracks=0, kernel_calls=len(nodes),
                control_calls=len(nodes), peak_stack_depth=1, attempts=[], derived=list(rows))
            return MixedProofResult(status='proved', knowledge=Knowledge(frozenset({goal}), goal),
                trace=trace)
        model.reason = reason
        return model

    def test_a_segment_that_skips_its_intermediate_conclusion_certifies_nothing(self):
        atoms, rules, goal = chain_problem(2)
        prover = DeepMixedProver(tiny_model(), MixedMemoryConfig(segment_hops=2))
        batch = prover.plan(set(atoms), rules, goal, set())
        nodes, binding, _ = prover.segment_nodes(rules, batch, set(atoms))
        # Commit the last planned rule only, which is what a `commit_predicted` model does when it
        # names the goal itself and skips the step that was supposed to produce it.
        address = len(nodes) - len(batch) + len(batch) - 1
        committed = binding[rules[batch[-1]][3]]
        prover.model = self.cheat(tiny_model(), [dict(sources=[address], added=[committed],
            kind=AND_RULE)])
        proof = prover.prove(atoms, rules, goal)
        self.assertEqual(proof.status, 'segment_failed')
        self.assertFalse(proof.proved)
        self.assertFalse(proof.verified)
        self.assertEqual(proof.lemmas, [], 'a rule the network never committed was certified')
        self.assertIn('without committing rules [0]', ' '.join(proof.failures))

    def test_committing_nothing_but_the_goal_is_refused(self):
        atoms, rules, goal = chain_problem(2)
        prover = DeepMixedProver(tiny_model(), MixedMemoryConfig(segment_hops=2))
        prover.model = self.cheat(tiny_model(), [])
        proof = prover.prove(atoms, rules, goal)
        self.assertEqual(proof.status, 'segment_failed')
        self.assertEqual(proof.lemmas, [])
        self.assertIn('[0, 1]', ' '.join(proof.failures))

    def test_a_fully_committed_segment_still_certifies(self):
        atoms, rules, goal = chain_problem(4)
        prover = DeepMixedProver(oracle_reason(tiny_model()), MixedMemoryConfig(segment_hops=4))
        proof = prover.prove(atoms, rules, goal)
        self.assertEqual(proof.status, 'proved')
        self.assertTrue(proof.verified)
        self.assertEqual([lemma.symbol for lemma in proof.lemmas], [rule[3] for rule in rules])


if __name__ == '__main__':
    unittest.main()
