import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from geolognet import (GenerationConfig, GeoLogNetForCausalLM, HierarchicalMemory,
                       SparseGraphConfig, generate)
from geolognet.discrete_propagation import (Action, DiscreteTrace, HardController,
                                           StepTrace, discrete_objective)
from geolognet.discrete_tasks import constructed_task, tree_path_labels


def config(**kwargs):
    values = dict(propagation_architecture='discrete', discrete_router='linear', vocab_size=64, hidden_size=12,
                  max_position_embeddings=128, cluster_count=3, expert_rank=4,
                  discrete_channels=2, discrete_blocks=3, discrete_edge_budget=4,
                  discrete_route_budget=24, stop_head=False)
    values.update(kwargs)
    return SparseGraphConfig(**values)


class DiscreteTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = GeoLogNetForCausalLM(config())
        self.ids = torch.tensor([[2, 8, 33, 2, 9, 42, 3, 8]])

    def test_explicit_mode_and_no_legacy_read_modules(self):
        self.assertEqual(SparseGraphConfig.from_dict({'vocab_size': 64}).propagation_architecture, 'legacy')
        for name in ['reasoner', 'workspace', 'neural_memory', 'retriever', 'clusters']:
            self.assertFalse(hasattr(self.model, name))
        with patch.object(self.model, '_sparse_mix', side_effect=AssertionError('legacy mix')):
            self.assertTrue(torch.isfinite(self.model(self.ids).logits).all())

    def test_full_cache_equal_including_fixed_prompt_mask_and_scan(self):
        self.model.eval()
        for boundary in [None, 3]:
            for scan in [False, True]:
                mask = torch.tensor([[1, 1, 0, 1, 1, 1, 1, 1]])
                full = self.model(self.ids, attention_mask=mask, prompt_length=boundary,
                                  scan_mode=scan)
                first = self.model.prefill(self.ids[:, :3], attention_mask=mask[:, :3],
                                           prompt_length=boundary, scan_mode=scan)
                pieces = [first.logits]
                for t in range(3, self.ids.shape[1]):
                    first = self.model.decode_step(self.ids[:, t:t+1], first.cache,
                                                    attention_mask=mask[:, t:t+1])
                    pieces.append(first.logits)
                torch.testing.assert_close(full.logits, torch.cat(pieces, 1), atol=1e-6, rtol=1e-6)

    def test_causality_and_masked_tokens_do_not_write(self):
        self.model.eval()
        original = self.model(self.ids).logits
        changed = self.ids.clone()
        changed[:, 5:] = 55
        torch.testing.assert_close(original[:, :5], self.model(changed).logits[:, :5])
        mask = torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1]])
        changed = self.ids.clone()
        changed[:, 1] = 60
        a = self.model(self.ids, attention_mask=mask, use_cache=True)
        b = self.model(changed, attention_mask=mask, use_cache=True)
        torch.testing.assert_close(a.logits, b.logits)
        self.assertIsNone(a.discrete_trace.steps[0][1])
        self.assertEqual(len(a.cache.states[0].nodes), 7)

    def test_budget_shared_and_empty_safe(self):
        for budget in [1, 2, 7]:
            model = GeoLogNetForCausalLM(config(discrete_edge_budget=budget,
                                               discrete_route_budget=budget)).eval()
            out = model(self.ids, use_cache=True)
            for t, step in enumerate(out.discrete_trace.steps[0]):
                self.assertLessEqual(step.edges_executed, budget)
                self.assertLessEqual(step.route_steps, budget)
                self.assertLessEqual(step.descriptors_read, step.route_steps)
                self.assertEqual(step.token_nodes_read, step.edges_executed)
                for _, _, a in step.addresses:
                    self.assertLess(a, t)
            self.assertEqual(out.discrete_trace.steps[0][0].token_nodes_read, 0)
        out = self.model(self.ids, labels=torch.full_like(self.ids, -100),
                          attention_mask=torch.zeros_like(self.ids))
        self.assertEqual(float(out.loss.detach()), 0.)
        out.loss.backward()

    def test_actual_task_policy_and_content_gradients(self):
        out = self.model(self.ids, labels=self.ids)
        self.assertTrue(torch.isfinite(out.loss))
        out.discrete_trace.task_loss.backward(retain_graph=True)
        self.assertGreater(float(self.model.discrete.message[0][0].weight.grad.norm()), 0)
        # Content loss itself has no gradient through hard entry indices.
        self.assertIsNone(self.model.discrete.entry[0].weight.grad)
        self.model.zero_grad(set_to_none=True)
        out.discrete_trace.policy_loss.backward(retain_graph=True)
        self.assertGreater(float(self.model.discrete.entry[0].weight.grad.norm()), 0)
        self.model.zero_grad(set_to_none=True)
        out.discrete_trace.value_loss.backward()
        self.assertGreater(float(self.model.discrete.value.weight.grad.norm()), 0)

    def test_legal_set_supervision_and_forcing(self):
        trace = StepTrace()
        controller = HardController(True, trace, {'x': [0, 2]}, True)
        logits = torch.tensor([0., 5., 1.], requires_grad=True)
        self.assertEqual(controller.choose('x', logits), 2)
        self.assertFalse(trace.actions[0].sampled)
        trace.actions[0].supervised_loss.backward()
        self.assertLess(float(logits.grad[0]), 0)
        self.assertLess(float(logits.grad[2]), 0)
        self.assertGreater(float(logits.grad[1]), 0)
        with self.assertRaises(ValueError):
            HardController(True, StepTrace(), {'x': 3}).choose('x', logits)

    def test_policy_estimator_matches_exact_expected_task_gradient(self):
        # Enumerate a two-action experiment. An action-independent baseline must
        # cancel, and expected REINFORCE must equal the exact expected LM gradient.
        scores = torch.tensor([0.3, -0.2], requires_grad=True)
        probabilities = scores.softmax(0)
        losses, estimates = [], []
        for action, target_logit in enumerate([-1., 2.]):
            logits = torch.tensor([[[0., target_logit], [0., 0.]]])
            trace = DiscreteTrace([[StepTrace(
                actions=[Action('read', action, scores.log_softmax(0)[action], sampled=True)],
                value=torch.tensor(7.)), None]])
            discrete_objective(logits, torch.tensor([[-100, 1]]), trace, config())
            losses.append(trace.task_loss.detach())
            estimates.append(probabilities[action].detach()*trace.policy_loss)
        exact = torch.autograd.grad((probabilities*torch.stack(losses)).sum(), scores,
                                     retain_graph=True)[0]
        estimate = torch.autograd.grad(torch.stack(estimates).sum(), scores)[0]
        torch.testing.assert_close(exact, estimate, atol=1e-6, rtol=1e-5)

    def test_delayed_answer_credits_earlier_write_actions(self):
        scores = torch.tensor([0.1, 0.2], requires_grad=True)
        trace = DiscreteTrace([[StepTrace(actions=[Action('write', 0,
            scores.log_softmax(0)[0], sampled=True)], value=torch.tensor(0.)), None, None]])
        logits = torch.zeros(1, 3, 2)
        discrete_objective(logits, torch.tensor([[-100, -100, 1]]), trace, config())
        trace.policy_loss.backward()
        self.assertGreater(float(scores.grad.norm()), 0.)

    def test_known_remote_route_and_supervision(self):
        labels = {(0, 7): tree_path_labels(self.model.config, 7, [0])}
        out = self.model(self.ids, labels=self.ids, action_labels=labels, teacher_force_actions=True)
        self.assertTrue(out.discrete_trace.steps[0][7].addresses)
        self.assertTrue(all(a == 0 for _, _, a in out.discrete_trace.steps[0][7].addresses))
        out.discrete_trace.action_loss.backward()
        self.assertGreater(float(self.model.discrete.branch[0].weight.grad.norm()), 0)

    @torch.no_grad()
    def test_evidence_changes_hidden_without_copy_and_processed_write(self):
        self.model.eval()
        first = self.model.prefill(self.ids[:, :3])
        state = first.cache.states[0]
        # Route deterministically to the most recent exact node, not copy-only.
        with torch.no_grad():
            for head in self.model.discrete.entry:
                head.weight.zero_()
                head.bias.fill_(-100)
                head.bias[0] = 100
            for head in self.model.discrete.offset:
                head.weight.zero_()
                head.bias.zero_()
                head.bias[2] = 100
        state_a, state_b = state.fork(), state.fork()
        state_b.nodes[2] = replace(state_b.nodes[2], raw=state_b.nodes[2].raw+10)
        raw = self.model.embedding(torch.tensor(5))
        a = self.model.discrete.step(raw, 5, 3, state_a)[0]
        b = self.model.discrete.step(raw, 5, 3, state_b)[0]
        self.assertGreater(float((a-b).abs().max()), 1e-5)
        self.assertTrue(torch.equal(state_a.nodes[-1].processed, state_a.recurrent))
        self.assertTrue(torch.equal(state.nodes[2].raw, state_a.nodes[2].raw))

    def test_dynamic_reroute_and_channel_separation(self):
        self.model.train()
        # Labels enforce a first evidence -> different second evidence path; every
        # block invokes fresh controller decisions after a neural state update.
        labels = {(0, 7): tree_path_labels(self.model.config, 7, [0, 4, 2])}
        seen = []
        hook = self.model.discrete.entry[0].register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[0].detach().clone()))
        out = self.model(self.ids, action_labels=labels, teacher_force_actions=True)
        hook.remove()
        addresses = out.discrete_trace.steps[0][7].addresses
        self.assertEqual([a for b, c, a in addresses if c == 0], [0, 4])
        self.assertGreater(float((seen[-1]-seen[-2]).abs().max()), 1e-6)
        self.assertIsNot(self.model.discrete.message[0], self.model.discrete.message[1])

    def test_hard_slots_protection_scope_and_boundaries(self):
        core = self.model.discrete
        state = core.empty_state(self.model.embedding.weight)
        z = self.model.embedding.weight[2]
        def act(labels):
            trace = StepTrace()
            defaults = {'scope.action': 0, 'binding.action': 0, 'plan.action': 0}
            defaults.update(labels)
            core._slots(state, z, HardController(True, trace, defaults, True))
        act({'binding.action': 1, 'binding.slot': 0})
        old = state.bindings[0]
        act({'binding.action': 3, 'binding.slot': 0})
        act({'binding.action': 2, 'binding.slot': 0})
        self.assertEqual(state.status, 3)
        self.assertIs(state.bindings[0], old)
        act({'scope.action': 1})
        act({'binding.action': 4, 'binding.slot': 0})
        act({'binding.action': 2, 'binding.slot': 0})
        self.assertIsNone(state.bindings[0])
        act({'scope.action': 2})
        self.assertIs(state.bindings[0], old)
        act({'scope.action': 2})
        self.assertEqual(state.status, 1)
        for _ in range(core.config.scope_depth+1):
            act({'scope.action': 1})
        self.assertEqual(state.status, 2)
        self.assertEqual(len(state.stack), core.config.scope_depth)

    def test_counterfactual_isolation_rng_and_neural_graph(self):
        state = self.model.discrete.empty_state(self.model.embedding.weight)
        raw = self.model.embedding.weight[2]
        rng = torch.random.get_rng_state().clone()
        (_, _, trace), trial = self.model.discrete.isolated_trial(raw, 2, 0, state)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        self.assertEqual(len(state.nodes), 0)
        self.assertEqual(len(trial.nodes), 1)
        self.assertEqual(state.roots, {})
        self.assertEqual(state.semantic, {})
        self.assertEqual(state.stack, [])
        self.assertEqual(trace.commits, 1)

    def test_scan_cursor_and_coverage_are_real(self):
        self.model.eval()
        out = self.model(self.ids, scan_mode=True, use_cache=True)
        for t, step in enumerate(out.discrete_trace.steps[0]):
            self.assertEqual(step.scan_coverage, [a for _, _, a in step.addresses])
            self.assertTrue(all(a < t for a in step.scan_coverage))
        self.assertTrue(out.cache.scan_mode)

    def test_cache_invalidation_roundtrip_and_generation(self):
        self.model.eval()
        first = self.model.prefill(self.ids[:, :3])
        with torch.no_grad():
            self.model.discrete.address_code.weight.add_(0.1)
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.model.decode_step(self.ids[:, 3:4], first.cache)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            self.model.save_pretrained(folder)
            loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
            torch.testing.assert_close(self.model(self.ids).logits, loaded(self.ids).logits)
        result = generate(self.model, self.ids[:, :3], GenerationConfig(
            max_new_tokens=3, stop_threshold=2, use_idea=True, idea_seed=1))
        self.assertGreater(result.new_tokens, 0)
        self.assertTrue(result.retrieval)

    def test_session_rebuild_eviction_and_import_cost(self):
        self.model.eval()
        memory = HierarchicalMemory(self.model.config, capacity=4)
        for t in range(10):
            memory.add(2+t, t)
        out = self.model.prefill(self.ids[:, :2], memory=memory)
        self.assertEqual(out.discrete_trace.rebuild_tokens, len(memory.tokens))
        self.assertEqual(len(out.cache.states[0].nodes), len(memory.tokens)+2)
        self.assertEqual(out.cache.position_offset, 10)
        self.assertTrue(all(n.position < 10 for n in out.cache.states[0].nodes[:-2]))
        earlier = self.model.prefill(self.ids[:, :2], memory=memory, position_offset=0)
        self.assertEqual(earlier.discrete_trace.rebuild_tokens, 0)
        self.assertEqual(len(earlier.cache.states[0].nodes), 2)

    def test_constructed_curriculum_is_causal_and_executable(self):
        for kind in ['lookup', 'successor', 'pointer', 'assignment', 'scope', 'sum', 'negative']:
            ids, labels, actions, sources = constructed_task(self.model.config, kind, seed=10,
                                                             distance=3)
            self.assertTrue(all(a < len(ids)-2 for a in sources))
            out = self.model(torch.tensor([ids]), labels=torch.tensor([labels]),
                              action_labels=actions, teacher_force_actions=True)
            self.assertTrue(torch.isfinite(out.loss))


if __name__ == '__main__':
    unittest.main()
