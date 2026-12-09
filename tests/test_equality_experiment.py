import random
import unittest

import torch

from tools.experiment_equality import (HELDOUT, SYMBOL, TRAIN, build_sets,
                                       conditional_supervision, encode, guidance, make_example)
from geolognet import GeoLogNetForCausalLM, SparseGraphConfig


def entails(facts, query):
    visited, frontier = set(), [query[0]]
    while frontier:
        current = frontier.pop()
        if current in visited:
            continue
        visited.add(current)
        for a, b in facts:
            if a == current:
                frontier.append(b)
            if b == current:
                frontier.append(a)
    return query[1] in visited


class EqualityDataTests(unittest.TestCase):
    def test_all_labels_follow_undirected_equality(self):
        groups = build_sets(32, 42)
        for group in groups.values():
            for example in group:
                self.assertEqual(example['truth'], entails(example['facts'], example['query']))

    def test_symbol_and_combination_splits(self):
        self.assertFalse(set(TRAIN) & set(HELDOUT))
        self.assertTrue(set('ZEF') <= set(HELDOUT))
        rng = random.Random(42)
        train = {e['text'] for e in (make_example(rng) for _ in range(1000))}
        groups = build_sets(64, 73)
        self.assertFalse(train & {e['text'] for e in groups['new_combinations']})
        for e in groups['new_symbols']:
            self.assertTrue(all(c in HELDOUT for fact in e['facts'] for c in fact))

    def test_balanced_counterfactual_facts(self):
        for name, examples in build_sets(32, 1).items():
            if name == 'literal_examples':
                continue
            self.assertEqual(sum(e['truth'] for e in examples), 16)
            for a, b in zip(examples[::2], examples[1::2]):
                self.assertEqual(a['facts'], b['facts'])
                self.assertNotEqual(a['truth'], b['truth'])

    def test_guidance_does_not_use_answer_and_sources_are_causal(self):
        config = SparseGraphConfig(discrete_channels=1, discrete_blocks=3)
        a = encode([('Z', 'E'), ('E', 'F')], ('Z', 'F'), True)
        b = encode([('Z', 'E'), ('E', 'F')], ('Z', 'F'), False)
        self.assertEqual(guidance(config, a), guidance(config, b))
        self.assertTrue(all(i < len(a['input_ids'])-2 for i in a['sources']))
        self.assertEqual(a['input_ids'][-4], 2)
        self.assertEqual(a['input_ids'][-3], SYMBOL['F'])

    def test_sampled_paths_only_receive_conditional_labels(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        config = SparseGraphConfig(propagation_architecture='discrete', discrete_router='linear', vocab_size=34,
            hidden_size=8, cluster_count=2, discrete_channels=1, discrete_blocks=3,
            discrete_edge_budget=3, discrete_route_budget=32, summary_slots=2)
        model = GeoLogNetForCausalLM(config)
        example = make_example(random.Random(3))
        ids = torch.tensor([example['input_ids']])
        labels = torch.full_like(ids, -100)
        labels[0, -1] = example['target']
        for _ in range(3):
            with conditional_supervision():
                output = model(ids, labels=labels, action_labels=guidance(config, example))
            self.assertTrue(torch.isfinite(output.loss))

    def test_teacher_reads_facts_without_answer_forward_input(self):
        torch.set_num_threads(1)
        config = SparseGraphConfig(propagation_architecture='discrete', discrete_router='linear', vocab_size=34,
            hidden_size=8, cluster_count=2, discrete_channels=1, discrete_blocks=3,
            discrete_edge_budget=3, discrete_route_budget=32, summary_slots=2)
        model = GeoLogNetForCausalLM(config)
        example = make_example(random.Random(1))
        ids = torch.tensor([example['input_ids'][:-1]])
        out = model(ids, action_labels=guidance(config, example), teacher_force_actions=True)
        reads = [a for _, _, a in out.discrete_trace.steps[0][-1].addresses]
        self.assertEqual(reads, example['sources'])

    def test_completion_prefix_omits_target_and_provenance_is_valid(self):
        for group in build_sets(32, 4, task='complete').values():
            for example in group:
                prefix = example['input_ids'][:-1]
                self.assertEqual(prefix[-1], 2)  # query ends '='
                self.assertEqual(prefix[-3], 4)  # question marker
                self.assertEqual(len(prefix), 4*len(example['facts'])+3)
                self.assertTrue(entails(example['facts'], example['query']))
                self.assertEqual(example['target'], SYMBOL[example['query'][1]])
                self.assertEqual(prefix[example['sources'][-1]], example['target'])
                self.assertTrue(all(a < len(prefix)-1 for a in example['sources']))


if __name__ == '__main__':
    unittest.main()
