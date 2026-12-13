import random
import unittest
from unittest.mock import patch

import torch

from tools.experiment_strong_logic import (FAMILIES, SYMBOL, TRAIN_LETTERS, UNSEEN_LETTERS,
    YES, build_test, example, serialize, solve)


class StrongLogicDataTests(unittest.TestCase):
    def test_semantics_transitivity_symmetry_and_direction(self):
        facts = [('A', '=', 'B'), ('B', '=', 'C')]
        self.assertTrue(solve('equality', facts, ('C', '=', 'A')))
        directed = [('A', '>', 'B'), ('B', '>', 'C')]
        self.assertTrue(solve('directed', directed, ('A', '>', 'C')))
        self.assertFalse(solve('directed', directed, ('C', '>', 'A')))

    def test_and_requires_both_or_requires_either_and_cycles_cannot_prove_themselves(self):
        for family, op, expected in [('and', '&', False), ('or', '|', True)]:
            facts = [('A',), ('A', op, 'B', '>', 'C'), ('C', '>', 'D')]
            self.assertEqual(solve(family, facts, ('D',)), expected)
            self.assertTrue(solve(family, facts+[('B',)], ('D',)))
        facts = [('A', '>', 'B'), ('B', '>', 'A')]
        self.assertFalse(solve('and', facts, ('A',)))

    def test_generated_test_labels_balance_and_unseen_symbols(self):
        groups = build_test(8)
        self.assertEqual(len(groups), 27)
        for name, rows in groups.items():
            self.assertEqual(sum(e['truth'] for e in rows), 4)
            for e in rows:
                self.assertEqual(solve(e['family'], e['facts'], e['query']), e['truth'])
                self.assertNotIn(YES, e['input_ids'])
                self.assertTrue(all(a < len(e['input_ids'])-1 for a in e['sources']))
                if name.endswith('unseen_symbols'):
                    self.assertTrue(set(e['variables']) <= set(UNSEEN_LETTERS))

    def test_train_validation_test_variable_sets_are_disjoint_partitions(self):
        rng = random.Random(2)
        signatures = {}
        for split in ('train','validation','test'):
            signatures[split] = {tuple(sorted(example(rng,f,split=split)['variables']))
                                 for f in FAMILIES for _ in range(120)}
        self.assertFalse(signatures['train'] & signatures['test'])
        self.assertFalse(signatures['train'] & signatures['validation'])
        self.assertFalse(signatures['validation'] & signatures['test'])
        self.assertFalse(set(TRAIN_LETTERS)&set(UNSEEN_LETTERS))

    def test_reordering_and_renaming_preserve_semantics(self):
        rng = random.Random(4)
        rename = dict(zip(TRAIN_LETTERS, reversed(TRAIN_LETTERS)))
        for f in FAMILIES:
            for _ in range(20):
                e = example(rng,f)
                facts = list(reversed(e['facts']))
                mapped = [tuple(rename.get(c,c) for c in fact) for fact in facts]
                query = tuple(rename.get(c,c) for c in e['query'])
                self.assertEqual(solve(f,mapped,query), e['truth'])

    def test_parser_encodes_without_solver_and_prediction_cannot_access_gold(self):
        from tools.infer_strong_logic import parse
        from tools.experiment_strong_logic import evaluate
        from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
        torch.set_num_threads(1)
        family, facts, query = parse('@and;A;B;A&B>C;C>D;?D:')
        self.assertEqual(family,'and')
        self.assertTrue(solve(family,facts,query))
        e = example(random.Random(8),'and')
        model = GeoLogNetForCausalLM(SparseGraphConfig(propagation_architecture='discrete',
            discrete_router='transformer', vocab_size=42, hidden_size=8, max_position_embeddings=128,
            cluster_count=2, discrete_channels=1, discrete_blocks=1, discrete_edge_budget=1,
            summary_slots=2, router_width=8, router_descriptor_tokens=6, stop_head=False)).eval()
        with patch('tools.experiment_strong_logic.solve', side_effect=AssertionError('solver in inference')):
            result = evaluate(model,{'test':[e]})
        poisoned = dict(e, sources=[999], target=YES if e['target'] != YES else 10)
        with patch('tools.experiment_strong_logic.solve', side_effect=AssertionError('solver in inference')):
            changed = evaluate(model,{'test':[poisoned]})
        self.assertEqual(result['test']['records'][0]['prediction'],changed['test']['records'][0]['prediction'])
        self.assertEqual(result['test']['records'][0]['addresses'],changed['test']['records'][0]['addresses'])
        with self.assertRaises(ValueError):
            parse('@directed;A>B;?A=B:')
        with self.assertRaises(ValueError):
            parse('@equality;A=B;?A>B:')

    def test_binary_rule_semantics_exhaust_all_three_variable_assignments(self):
        import itertools
        for op in ('&','|'):
            for a,b in itertools.product((False,True), repeat=2):
                facts = [('A',)] if a else []
                if b:
                    facts.append(('B',))
                facts.append(('A',op,'B','>','C'))
                self.assertEqual(solve('and' if op=='&' else 'or',facts,('C',)),
                                 a and b if op=='&' else a or b)

    def test_durable_pause_resume_preserves_training_exactly(self):
        import argparse
        import contextlib
        import io
        import tempfile
        from pathlib import Path
        from tools.experiment_strong_logic import train
        torch.set_num_threads(1)
        def cheap_evaluation(model, groups, **kwargs):
            return {name:dict(accuracy=.5, records=[]) for name in groups}
        def options(output, resume=False):
            return argparse.Namespace(output=output, steps=2, batch_size=1, seeds=[0],
                width=8, router_width=8, blocks=1, lr=.001, action_weight=.3,
                policy_weight=0., validate_every=2, test_examples=2, checkpoint_every=1, resume=resume)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory, contextlib.redirect_stdout(io.StringIO()), \
                patch('tools.experiment_strong_logic.evaluate', side_effect=cheap_evaluation):
            full = Path(directory)/'full'
            paused = Path(directory)/'paused'
            paused.mkdir()
            (paused/'PAUSE').touch()
            train(options(full))
            train(options(paused))
            snapshot = torch.load(paused/'resume-0.pt', weights_only=False)
            self.assertEqual(snapshot['next_update'], 1)
            self.assertEqual(snapshot['report']['examples_seen'], 1)
            (paused/'PAUSE').unlink()
            train(options(paused, resume=True))
            complete = torch.load(full/'resume-0.pt', weights_only=False)
            continued = torch.load(paused/'resume-0.pt', weights_only=False)
            self.assertEqual(continued['next_update'], 2)
            self.assertEqual(complete['training_rows'], continued['training_rows'])
            for name in complete['model']:
                torch.testing.assert_close(complete['model'][name], continued['model'][name], rtol=0, atol=0)
            for name in ('answer_loss','action_loss','accuracy','gradient_norm'):
                self.assertEqual(complete['report']['history'][-1][name], continued['report']['history'][-1][name])


if __name__ == '__main__':
    unittest.main()
