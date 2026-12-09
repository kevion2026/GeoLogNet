"""Behavioural regressions for fixed-prompt decoding and neural memory reads."""
import unittest
from unittest.mock import patch

import torch

from geolognet import HierarchicalMemory, SparseGraphConfig, GenerationConfig, generate
from geolognet.local_activation import local_activation_weights
from tests.test_geolognet_library import build, small


class LocalPropagationTest(unittest.TestCase):
    def test_invalid_neighbors_and_empty_rows_have_no_mass_or_nan_gradient(self):
        scores = torch.tensor([[2., -float('inf'), -float('inf')],
                               [-float('inf')] * 3], requires_grad=True)
        result = local_activation_weights(scores, keep=1, expand=1)
        torch.testing.assert_close(result, torch.tensor([[1., 0., 0.], [0., 0., 0.]]))
        result.sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_neighborhood_follows_original_addresses_not_pool_order(self):
        scores = torch.tensor([[5., 1., 2., 0.]])
        positions = torch.tensor([[10, 100, 11, 9]])
        result = local_activation_weights(scores, keep=1, expand=1, positions=positions)
        self.assertEqual((result > 0).tolist(), [[True, False, True, True]])

    def test_selected_edge_weights_train_the_scorer(self):
        scores = torch.tensor([[2., 1., 0.]], requires_grad=True)
        result = local_activation_weights(scores, keep=2, expand=0)
        (result * torch.tensor([[1., 3., 5.]])).sum().backward()
        self.assertGreater(float(scores.grad.abs().sum()), 0)
        self.assertEqual(float(scores.grad[0, 2]), 0)


class PromptContractTest(unittest.TestCase):
    def test_fixed_prompt_and_streaming_match_their_own_full_forward(self):
        for structured in (False, True):
            for two_stage in (False, True):
                model = build(leaf_tokens=2, leaf_fanout=2, structured_memory=structured,
                              two_stage=two_stage, retrieval_max_spans=8,
                              retrieval_read_spans=4, readout_mode='local')
                ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19, 21]])
                mask = torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1, 1]])
                for boundary in (None, 3):
                    cached = model.prefill(ids[:, :3], prompt_length=boundary,
                                           idea_index=2, attention_mask=mask[:, :3])
                    with torch.inference_mode():
                        for t in range(3, ids.shape[1]):
                            cached = model.decode_step(ids[:, t:t + 1], cached.cache,
                                                       attention_mask=mask[:, t:t + 1])
                            full = model(ids[:, :t + 1], prompt_length=boundary,
                                         idea_index=2, attention_mask=mask[:, :t + 1])
                            torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                                       atol=3e-6, rtol=1e-5)
                            torch.testing.assert_close(cached.stop_probability[:, -1],
                                                       full.stop_probability[:, -1], atol=1e-6, rtol=1e-5)

    def test_fixed_plan_does_not_rerun_reasoner_and_prompt_memory(self):
        model = build()
        cached = model.prefill(torch.tensor([[5, 7, 9]]), prompt_length=3)
        with patch.object(model.reasoner.recurrent, 'forward', wraps=model.reasoner.recurrent.forward) as reasoner:
            with patch.object(model.prompt_memory, 'forward', wraps=model.prompt_memory.forward) as prompt:
                model.decode_step(torch.tensor([[11]]), cached.cache)
                reasoner.assert_not_called()
                prompt.assert_not_called()
        self.assertIsNone(cached.cache.reasoned_prefix)

    def test_prompt_and_reply_memories_ingest_disjoint_segments(self):
        model = build()
        a = torch.randn(1, 8, model.config.hidden_size)
        b = a.clone()
        b[:, 4:] += 10
        mask = torch.ones(1, 8, dtype=torch.bool)
        ra = model._running_memory(a, mask, 4)
        rb = model._running_memory(b, mask, 4)
        torch.testing.assert_close(ra[3], rb[3])
        self.assertGreater(float((ra[4] - rb[4]).abs().max()), 1e-5)


class NeuralMemoryTest(unittest.TestCase):
    def bank(self, model, count):
        config = model.config
        tokens = torch.arange(count * config.leaf_tokens).reshape(1, count, config.leaf_tokens) % 200 + 2
        source = model.embedding(tokens)
        valid = torch.ones_like(tokens, dtype=torch.bool)
        ends = list(range(config.leaf_tokens, (count + 1) * config.leaf_tokens, config.leaf_tokens))
        return model.neural_memory.bank(source, tokens, valid, ends)

    def test_ordered_encoding_distinguishes_a_reversal_with_identical_mean(self):
        model = build(leaf_tokens=4)
        tokens = torch.tensor([[[5, 7, 9, 11]]])
        valid = torch.ones_like(tokens, dtype=torch.bool)
        source = model.embedding(tokens)
        a = model.neural_memory.bank(source, tokens, valid, [4])
        b = model.neural_memory.bank(source.flip(2), tokens.flip(2), valid, [4])
        torch.testing.assert_close(source.mean(2), source.flip(2).mean(2))
        self.assertGreater(float((a.summaries - b.summaries).abs().max()), 1e-5)

    def test_second_hop_opens_parents_and_respects_total_scoring_budget(self):
        for cap in (1, 2, 5, 8):
            model = build(leaf_tokens=2, leaf_fanout=2, retrieval_max_spans=cap,
                          retrieval_read_spans=min(4, cap), exact_read_tokens=3)
            bank = self.bank(model, 12)
            query = torch.randn(1, 2, model.config.hidden_size)
            out = model.neural_memory.read(query, bank, model.retriever, [4, 24])
            self.assertLessEqual(int(out.visited.max()), cap)
            self.assertLessEqual(int((out.copy_weights > 0).sum(-1).max()), 3)
            self.assertLessEqual(int((out.second_leaves[0, 0] >= 2).sum()), 0)
            if cap > 1:
                self.assertTrue(bool((out.second_leaves >= 0).any()))
                self.assertTrue(bool((out.first_nodes < bank.count // 2).any()))

    def test_uncommitted_children_do_not_leak_through_parent_summaries(self):
        model = build(leaf_tokens=2, leaf_fanout=2)
        a = self.bank(model, 4)
        b = self.bank(model, 4)
        b.keys[:, 1:] += 100
        b.summaries[:, 1:] += 100
        b.evidence[:, 1:] += 100
        b.parent_keys += 100
        b.parent_summaries += 100
        query = torch.randn(1, 1, model.config.hidden_size)
        left = model.neural_memory.read(query, a, model.retriever, [2])
        right = model.neural_memory.read(query, b, model.retriever, [2])
        torch.testing.assert_close(left.hidden, right.hidden)
        torch.testing.assert_close(left.copy_weights, right.copy_weights)

    def test_historical_raw_token_can_reach_output_without_current_workspace(self):
        model = build(leaf_tokens=2, leaf_fanout=2, capability_core=False)
        memory = HierarchicalMemory(model.config)
        for token in (171, 172, 173, 174):
            memory.add(token)
        ids = torch.tensor([[5, 7, 9]])
        with torch.inference_mode():
            encoded = model.prefill(ids, memory=memory, prompt_length=3)
            snapshot = encoded.cache.snapshot
            read = model.neural_memory.read(torch.randn(1, 1, model.config.hidden_size),
                                             snapshot.bank, model.retriever, [4])
            self.assertTrue(bool((read.copy_ids >= 171).any()))
            self.assertGreater(float(read.copy_gate.sum()), 0)
            fresh = model.prefill(ids, prompt_length=3)
            self.assertGreater(float((encoded.logits - fresh.logits).abs().max()), 1e-5)

    def test_session_encoding_cache_reuses_and_invalidates_on_updates(self):
        model = build(leaf_tokens=2)
        memory = HierarchicalMemory(model.config)
        for token in (5, 7, 9):
            memory.add(token)
        hidden = torch.randn(1, 2, model.config.hidden_size)
        with torch.inference_mode():
            with patch.object(model.neural_memory, 'encode', wraps=model.neural_memory.encode) as encode:
                first = model.snapshot_memory(memory, hidden)
                second = model.snapshot_memory(memory, hidden)
                self.assertIs(first.bank, second.bank)
                self.assertEqual(encode.call_count, 2)
                model.embedding.weight.add_(0.01)
                model.snapshot_memory(memory, hidden)
                self.assertEqual(encode.call_count, 4)
                memory.add(11)
                model.snapshot_memory(memory, hidden)
                # The completed first leaf is reused; only the changed tail is encoded.
                self.assertEqual(encode.call_count, 5)

    def test_all_memory_parameters_receive_finite_training_gradients(self):
        model = build(leaf_tokens=2, leaf_fanout=2)
        ids = torch.randint(3, 200, (2, 24))
        model(ids, labels=ids, prompt_length=5).loss.backward()
        for name, parameter in model.neural_memory.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_output_gru_ablation_preserves_cached_equivalence(self):
        model = build(output_recurrence=False, leaf_tokens=2)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15]])
        self.assertIsNone(model.output_recurrent)
        cached = model.prefill(ids[:, :3], prompt_length=3)
        with torch.inference_mode():
            for t in range(3, ids.shape[1]):
                cached = model.decode_step(ids[:, t:t + 1], cached.cache)
                full = model(ids[:, :t + 1], prompt_length=3)
                torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], atol=3e-6, rtol=1e-5)

    def test_session_and_partial_leaf_match_incremental_at_every_commit(self):
        model = build(leaf_tokens=2, leaf_fanout=2)
        memory = HierarchicalMemory(model.config)
        for token in (5, 7, 9):
            memory.add(token)
        ids = torch.tensor([[11, 13, 15, 17, 19, 21, 23]])
        cached = model.prefill(ids[:, :3], memory=memory, prompt_length=3, idea_index=2)
        with torch.inference_mode():
            for t in range(3, ids.shape[1]):
                cached = model.decode_step(ids[:, t:t + 1], cached.cache)
                full = model(ids[:, :t + 1], memory=memory, prompt_length=3, idea_index=2)
                torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1], atol=3e-6, rtol=1e-5)

    def test_legacy_configuration_does_not_create_untrained_new_modules(self):
        values = small().to_dict()
        del values['structured_memory']
        self.assertFalse(SparseGraphConfig.from_dict(values).structured_memory)

    def test_generation_reports_actual_memory_budgets(self):
        model = build(leaf_tokens=2, leaf_fanout=2, retrieval_max_spans=5,
                      retrieval_read_spans=3, exact_read_tokens=4)
        output = generate(model, torch.tensor([[5, 7, 9, 11, 13, 15]]),
                          GenerationConfig(max_new_tokens=3, stop_threshold=2, plan_id=2))
        self.assertTrue(output.retrieval)
        self.assertGreater(output.retrieval[0].memory_nodes_scored, 0)
        for attempt in output.retrieval:
            self.assertLessEqual(attempt.memory_nodes_scored, 5)
            self.assertLessEqual(attempt.memory_nodes_read, 3)
            self.assertLessEqual(attempt.memory_tokens_active, 4)

    def test_single_node_budget_can_still_read_original_tokens(self):
        model = build(leaf_tokens=2, leaf_fanout=2, retrieval_max_spans=1, retrieval_read_spans=1)
        bank = self.bank(model, 8)
        read = model.neural_memory.read(torch.randn(1, 1, model.config.hidden_size),
                                        bank, model.retriever, [16])
        self.assertGreater(float(read.copy_gate.sum()), 0)
        self.assertEqual(int(read.visited.max()), 1)

    def test_neural_memory_query_chunking_preserves_outputs_and_gradients(self):
        model = build(leaf_tokens=2, leaf_fanout=2, propagation_chunk=0)
        other = build(leaf_tokens=2, leaf_fanout=2, propagation_chunk=3)
        other.load_state_dict(model.state_dict())
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]])
        left = model(ids, labels=ids, prompt_length=3)
        right = other(ids, labels=ids, prompt_length=3)
        torch.testing.assert_close(left.logits, right.logits, atol=2e-6, rtol=1e-5)
        left.loss.backward()
        right.loss.backward()
        for (name, a), (_, b) in zip(model.neural_memory.named_parameters(),
                                     other.neural_memory.named_parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4, msg=name)

    def test_multi_slot_parent_and_leaf_summaries_both_reach_predictions(self):
        model = build(leaf_tokens=2, leaf_fanout=2)
        bank = self.bank(model, 4)
        query = torch.randn(1, 1, model.config.hidden_size)
        before = model.neural_memory.read(query, bank, model.retriever, [8]).hidden
        bank.parent_summaries = bank.parent_summaries + 0.5
        parent_changed = model.neural_memory.read(query, bank, model.retriever, [8]).hidden
        self.assertGreater(float((before - parent_changed).abs().max()), 1e-6)
        bank.summaries = bank.summaries + 0.5
        leaf_changed = model.neural_memory.read(query, bank, model.retriever, [8]).hidden
        self.assertGreater(float((parent_changed - leaf_changed).abs().max()), 1e-6)

    def test_session_eviction_discards_cached_leaves(self):
        model = build(leaf_tokens=2)
        memory = HierarchicalMemory(model.config, capacity=2)
        hidden = torch.randn(1, 1, model.config.hidden_size)
        with torch.inference_mode():
            for token in range(5, 25):
                memory.add(token)
                model.snapshot_memory(memory, hidden)
            self.assertLessEqual(len(model._session_encodings[memory][3]), 3)


if __name__ == '__main__':
    unittest.main()
