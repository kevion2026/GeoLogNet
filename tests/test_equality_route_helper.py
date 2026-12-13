import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from tools.equality_route_helper import (RouteHelper, RouteTrace, build_tree,
    helper_actions, remove_record, route, training_batch)
from tools.experiment_equality import encode_completion


class HelperTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.helper = RouteHelper().eval()

    def test_renaming_equivariance_is_structural(self):
        features, kind, _ = training_batch(random.Random(1), 10)
        permutation = torch.randperm(26)
        with torch.no_grad():
            original = self.helper(features, kind)
            renamed = self.helper(features[:, permutation], kind)
        torch.testing.assert_close(original, renamed, atol=2e-6, rtol=2e-6)

    def test_no_dense_history_in_forward_and_serialisation(self):
        shapes = []
        hook = self.helper.register_forward_pre_hook(lambda m, inputs: shapes.append(inputs[0].shape))
        facts = [(chr(65+i), chr(66+i)) for i in range(20)]
        result = route(self.helper, facts, 'A', hops=3, route_budget=4)
        hook.remove()
        self.assertTrue(shapes)
        self.assertTrue(all(tuple(s) == (1, 26, 3) for s in shapes))
        self.assertLessEqual(len(result.decisions), 4)
        self.assertLessEqual(result.descriptors_read, 8)
        self.assertEqual(result.index_nodes_built, 39)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            from pathlib import Path
            self.helper.save(Path(directory))
            loaded = RouteHelper.load(directory)
            x, k, _ = training_batch(random.Random(1), 2)
            torch.testing.assert_close(self.helper(x, k), loaded(x, k))

    def test_local_descriptors_do_not_encode_reachability(self):
        facts = [('A', 'B'), ('B', 'C'), ('D', 'G')]
        tree = build_tree(facts)
        self.assertEqual(float(tree.descriptor.sum()), 6.)
        revised = remove_record(tree, 1)
        self.assertEqual(float(revised.descriptor.sum()), 4.)
        self.assertEqual(float(tree.descriptor.sum()), 6.)
        self.assertEqual(revised.active, 2)

    def test_hard_execution_follows_only_learned_actions_and_stops(self):
        # Simulate predicted decisions to check graph execution, without invoking
        # a gold solver or passing labels into the route function.
        facts = [('Z', 'E'), ('E', 'F'), ('Y', 'X')]
        with patch('tools.equality_route_helper.decide', side_effect=[0, 1, 1, 0, 1, 2]):
            result = route(self.helper, facts, 'Z', hops=3)
        self.assertEqual(result.symbols, ['Z', 'E', 'F'])
        self.assertEqual(result.sources, [2, 6])
        self.assertEqual(result.records, [0, 1])
        self.assertTrue(result.stopped)
        self.assertFalse(result.budget_exhausted)
        self.assertEqual(result.token_reads, 8)

    def test_hybrid_controls_cannot_see_target_or_gold_provenance(self):
        config = SparseGraphConfig(propagation_architecture='discrete', vocab_size=34,
            hidden_size=8, cluster_count=2, discrete_channels=1, discrete_blocks=3,
            discrete_edge_budget=3, discrete_route_budget=32, summary_slots=2)
        gln = GeoLogNetForCausalLM(config).eval()
        example = encode_completion([('Z', 'E'), ('E', 'F')], 'Z', 'F', ['Z', 'E', 'F'])
        poisoned = dict(example, sources=[999, -4], target=12345, query=('Z', 'Q'))
        predicted = RouteTrace(sources=[2, 6], symbols=['Z', 'E', 'F'])
        with helper_actions(gln, example, predicted) as first:
            a = gln(torch.tensor([example['input_ids'][:-1]]), hard_action_overrides=first).logits
        with helper_actions(gln, poisoned, predicted) as second:
            b = gln(torch.tensor([example['input_ids'][:-1]]), hard_action_overrides=second).logits
        self.assertEqual(first, second)
        torch.testing.assert_close(a, b)

    def test_local_training_labels_and_content_gradients(self):
        self.helper.train()
        x, k, y = training_batch(random.Random(4), 32)
        loss = torch.nn.functional.cross_entropy(self.helper(x, k), y)
        loss.backward()
        self.assertGreater(float(self.helper.transformer.layers[0].self_attn.in_proj_weight.grad.norm()), 0)
        # Train features never activate any held-out variable coordinate.
        from tools.experiment_equality import ALPHABET, HELDOUT
        self.assertEqual(float(x[:, [ALPHABET.index(c) for c in HELDOUT]].sum()), 0.)

    def test_external_action_interface_validates_and_does_not_fake_policy_samples(self):
        from geolognet.discrete_propagation import HardController, StepTrace
        trace = StepTrace()
        control = HardController(True, trace, action_overrides={'branch': 1})
        self.assertEqual(control.choose('branch', torch.tensor([5., -2., 0.])), 1)
        self.assertFalse(trace.actions[-1].sampled)
        self.assertTrue(trace.actions[-1].external)
        self.assertIsNone(trace.actions[-1].supervised_loss)
        with self.assertRaisesRegex(ValueError, 'invalid external'):
            control.choose('branch', torch.tensor([5., -2., 0.]), valid=[0, 2])


if __name__ == '__main__':
    unittest.main()
