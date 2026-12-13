import tempfile
import unittest
from unittest.mock import patch

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig, TransformerRouter
from geolognet.discrete_tasks import tree_path_labels


def config(**changes):
    values = dict(propagation_architecture='discrete', discrete_router='transformer',
        vocab_size=32, hidden_size=8, max_position_embeddings=32, cluster_count=2,
        expert_rank=4, discrete_channels=1, discrete_blocks=2, discrete_edge_budget=2,
        discrete_route_budget=20, summary_slots=2, router_width=8, router_heads=2,
        router_history=3, router_descriptor_tokens=6, stop_head=False)
    values.update(changes)
    return SparseGraphConfig(**values)


class CooperationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        self.model = GeoLogNetForCausalLM(config())
        self.ids = torch.tensor([[2, 8, 3, 9, 4]])

    def test_config_defaults_and_checkpoint_migration_are_explicit(self):
        self.assertEqual(SparseGraphConfig(propagation_architecture='discrete').discrete_router, 'transformer')
        self.assertEqual(SparseGraphConfig.from_dict({'propagation_architecture': 'discrete'}).discrete_router, 'linear')
        for change in [dict(router_heads=3), dict(router_history=-1), dict(router_layers=0),
                       dict(router_descriptor_tokens=2), dict(discrete_router='mixed')]:
            with self.assertRaises(ValueError):
                config(**change)

    def test_all_controller_actions_use_one_transformer_without_old_heads(self):
        self.assertIsInstance(self.model.discrete.router, TransformerRouter)
        for name in ['entry', 'branch', 'root', 'offset', 'successor', 'address_code',
                     'expert_router', 'binding_action', 'binding_slot', 'scope_action',
                     'plan_action', 'plan_slot', 'plan_read', 'binding_read', 'copy_source']:
            self.assertFalse(hasattr(self.model.discrete, name), name)
        self.model.eval()
        out = self.model(self.ids)
        for step in out.discrete_trace.steps[0]:
            self.assertEqual(step.router_calls, len(step.actions))
            self.assertLessEqual(step.router_max_context, self.model.discrete.router.max_context_tokens)
            self.assertGreaterEqual(step.router_attention_pairs, step.router_calls)

    def test_every_action_head_and_shared_backbone_support_supervision(self):
        core = self.model.discrete
        from geolognet.discrete_propagation import HardController, StepTrace
        state = core.empty_state(self.model.embedding.weight)
        trace = StepTrace()
        labels = {kind: 0 for kind in core.router.action_sizes}
        ctl = HardController(True, trace, labels, teacher_force=True)
        for kind in core.router.action_sizes:
            chosen = core._choose(ctl, state, torch.ones(8), kind, kind)
            self.assertEqual(chosen, 0)
        torch.stack([a.supervised_loss for a in trace.actions]).mean().backward()
        for head in core.router.heads.values():
            self.assertGreater(float(head.weight.grad.norm()), 0.)
        self.assertGreater(float(core.router.transformer.layers[0].self_attn.in_proj_weight.grad.norm()), 0.)
        self.assertLessEqual(len(state.router_history), core.config.router_history)

    def test_full_prefill_decode_match_including_bounded_action_state(self):
        self.model.eval()
        for boundary in (None, 2):
            full = self.model(self.ids, prompt_length=boundary, use_cache=True)
            first = self.model.prefill(self.ids[:, :2], prompt_length=boundary)
            pieces = [first.logits]
            for t in range(2, self.ids.shape[1]):
                first = self.model.decode_step(self.ids[:, t:t+1], first.cache)
                pieces.append(first.logits)
            torch.testing.assert_close(full.logits, torch.cat(pieces, 1), atol=1e-6, rtol=1e-6)
            for a, b in zip(full.cache.states[0].router_history, first.cache.states[0].router_history):
                torch.testing.assert_close(a, b)

    def test_causality_masks_and_trial_state_isolation(self):
        self.model.eval()
        changed = self.ids.clone()
        changed[:, 3:] = 27
        a = self.model(self.ids).logits
        b = self.model(changed).logits
        torch.testing.assert_close(a[:, :3], b[:, :3])
        mask = torch.tensor([[1, 0, 1, 1, 1]])
        changed = self.ids.clone()
        changed[:, 1] = 25
        a = self.model(self.ids, attention_mask=mask, use_cache=True)
        b = self.model(changed, attention_mask=mask, use_cache=True)
        torch.testing.assert_close(a.logits, b.logits)
        self.assertIsNone(a.discrete_trace.steps[0][1])
        state = self.model.discrete.empty_state(self.model.embedding.weight)
        with torch.no_grad():
            self.model.discrete.isolated_trial(self.model.embedding.weight[2], 2, 0, state)
        self.assertEqual(state.router_history, ())

    def test_known_tree_path_and_child_reads_share_actual_budget(self):
        labels = {(0, 4): tree_path_labels(self.model.config, 4, [0])}
        out = self.model(self.ids, labels=self.ids, action_labels=labels, teacher_force_actions=True)
        trace = out.discrete_trace.steps[0][-1]
        self.assertTrue(trace.addresses)
        self.assertTrue(all(a == 0 for _, _, a in trace.addresses))
        for step in out.discrete_trace.steps[0]:
            self.assertLessEqual(step.route_steps, self.model.config.discrete_route_budget)
            self.assertLessEqual(step.descriptors_read, step.route_steps)
            self.assertLessEqual(step.edges_executed, self.model.config.discrete_edge_budget)
        out.discrete_trace.action_loss.backward()
        self.assertGreater(float(self.model.discrete.router.heads['branch'].weight.grad.norm()), 0)

    def test_policy_gradient_trains_transformer_but_content_index_is_hard(self):
        out = self.model(self.ids, labels=self.ids)
        out.discrete_trace.task_loss.backward(retain_graph=True)
        self.assertIsNone(self.model.discrete.router.heads['entry'].weight.grad)
        self.model.zero_grad(set_to_none=True)
        out.discrete_trace.policy_loss.backward()
        self.assertGreater(float(self.model.discrete.router.heads['entry'].weight.grad.norm()), 0.)

    def test_no_unbounded_context_and_history_zero(self):
        router = self.model.discrete.router
        with self.assertRaises(ValueError):
            router(torch.zeros(8), 'entry', history=[torch.zeros(8)]*4)
        with self.assertRaises(ValueError):
            router(torch.zeros(8), 'entry', descriptors=[torch.zeros(8)]*7)
        model = GeoLogNetForCausalLM(config(router_history=0)).eval()
        out = model(self.ids, use_cache=True)
        self.assertEqual(out.cache.states[0].router_history, ())

    def test_save_reload_version_and_generation(self):
        from geolognet import GenerationConfig, generate
        self.model.eval()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            self.model.save_pretrained(path)
            loaded = GeoLogNetForCausalLM.from_pretrained(path, strict=True)
            self.assertEqual(loaded.config.discrete_router, 'transformer')
            torch.testing.assert_close(self.model(self.ids).logits, loaded(self.ids).logits)
        cache = self.model.prefill(self.ids[:, :2]).cache
        with torch.no_grad():
            self.model.discrete.router.heads['entry'].weight.add_(.1)
        with self.assertRaisesRegex(ValueError, 'stale'):
            self.model.decode_step(self.ids[:, 2:3], cache)
        output = generate(self.model, self.ids[:, :2], GenerationConfig(max_new_tokens=2,
                          stop_threshold=2, use_idea=False))
        self.assertGreater(output.new_tokens, 0)


if __name__ == '__main__':
    unittest.main()
