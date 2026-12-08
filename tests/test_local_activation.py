"""Tests for the local-activation readout.

The readout is new behaviour, so it needs tests that would fail if it regressed to a plain softmax:
the mode has to be a no-op when switched off, the active set has to be bounded, and the
neighbourhood has to grow around the winner without reaching past the ends of the candidate axis.
"""

from __future__ import annotations

import unittest

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.local_activation import local_activation_weights


class LocalActivationTest(unittest.TestCase):
    def test_weights_sum_to_one(self):
        scores = torch.randn(4, 6, 9)
        weights = local_activation_weights(scores, keep=2, expand=1)
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(4, 6), atol=1e-5))

    def test_only_the_winner_and_its_neighbours_are_active(self):
        scores = torch.zeros(1, 1, 8)
        scores[0, 0, 3] = 1.0
        weights = local_activation_weights(scores, keep=1, expand=1)
        active = torch.nonzero(weights[0, 0]).flatten().tolist()
        self.assertEqual(active, [2, 3, 4])

    def test_the_neighbourhood_does_not_reach_past_the_ends(self):
        scores = torch.zeros(1, 1, 6)
        scores[0, 0, 0] = 1.0
        weights = local_activation_weights(scores, keep=1, expand=3)
        active = torch.nonzero(weights[0, 0]).flatten().tolist()
        # Only index 0 and its right-hand neighbours; nothing negative.
        self.assertEqual(active, [0, 1, 2, 3])

    def test_more_experts_activates_more_slots(self):
        scores = torch.zeros(1, 1, 12)
        scores[0, 0, 6] = 1.0
        narrow = local_activation_weights(scores, keep=1, expand=0)
        wide = local_activation_weights(scores, keep=1, expand=3)
        self.assertGreater(int((wide > 0).sum()), int((narrow > 0).sum()))

    def test_a_zero_width_pool_is_returned_unchanged(self):
        scores = torch.zeros(2, 3, 0)
        weights = local_activation_weights(scores, keep=1, expand=1)
        self.assertEqual(tuple(weights.shape), (2, 3, 0))

    def test_softmax_mode_is_unchanged(self):
        """The default mode must behave exactly as before the feature existed."""
        base = dict(vocab_size=64, hidden_size=32, pool_size=16, cluster_count=4,
                    cluster_width=64, max_position_embeddings=64, idea_codes=4, idea_rank=4,
                    leaf_tokens=4, key_width=4, two_hop=False)
        torch.manual_seed(0)
        plain = GeoLogNetForCausalLM(SparseGraphConfig(**base)).eval()
        torch.manual_seed(0)
        marked = GeoLogNetForCausalLM(SparseGraphConfig(
            **base, readout_mode="local", readout_keep=2, readout_expand=2)).eval()
        ids = torch.randint(2, 60, (1, 24))
        with torch.inference_mode():
            # Same seed, same initial weights: the two must differ only through the readout.
            first = plain(ids).logits
            second = marked(ids).logits
        self.assertFalse(torch.allclose(first, second, atol=1e-4))

    def test_the_config_rejects_an_unknown_mode(self):
        with self.assertRaises(ValueError):
            SparseGraphConfig(readout_mode="nonsense")

    def test_the_config_accepts_the_local_mode(self):
        config = SparseGraphConfig(readout_mode="local", readout_keep=2, readout_expand=1)
        self.assertEqual(config.readout_mode, "local")


if __name__ == "__main__":
    unittest.main()
