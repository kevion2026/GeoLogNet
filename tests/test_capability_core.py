"""Architecture verification only: no dataset fitting or optimizer updates."""

import json
import copy
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from geolognet import GeoLogNetForCausalLM, ReasoningWorkspace, SparseGraphConfig
from geolognet.capability import TokenTraceIndex
from tests.test_geolognet_library import build, small


class TokenEvidenceTest(unittest.TestCase):
    def test_hash_index_reaches_a_distant_identifier_and_its_successor(self):
        index = TokenTraceIndex(small(trace_buckets=256, exact_read_tokens=8), 1)
        for position in range(60):
            token = 37 if position == 2 else 100 + position
            index.append([token], [position], [True], position)
        row = index.candidates([37], [255], 60)[0]
        self.assertIn(2, row)
        self.assertIn(3, row)
        self.assertEqual(len(row), 8)
        self.assertTrue(all(position <= 60 for position in row))

    def test_index_storage_and_candidate_count_are_bounded(self):
        config = small(trace_buckets=4, trace_bucket_slots=2, exact_read_tokens=5)
        index = TokenTraceIndex(config, 2)
        for position in range(1000):
            index.append([position % 9, position % 13], [position % 4] * 2,
                         [True, True], position)
        size = sum(len(bucket) for sample in index.tables for channel in sample for bucket in channel)
        self.assertLessEqual(size, 2 * 3 * 4 * 2)
        rows = index.candidates([4, 5], [1, 2], 1000)
        self.assertTrue(all(len(row) == 5 for row in rows))

    def test_masked_tokens_are_not_indexed_and_do_not_join_pairs(self):
        index = TokenTraceIndex(small(trace_buckets=128), 1)
        index.append([17], [0], [True], 0)
        index.append([19], [1], [False], 1)
        self.assertIsNone(index.previous[0])
        self.assertEqual(index.tables[0][0][19], [])
        index.append([23], [2], [True], 2)
        self.assertEqual(index.tables[0][1][23], [2])

    def test_pointer_accumulates_exact_original_ids_without_losing_mass(self):
        model = build()
        source = torch.randn(1, 3, 64)
        ids = torch.tensor([[5, 5, 9]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        plan = torch.randn(1, 3, model.config.plan_slots, 64)
        output = model.workspace(source, ids, mask, plan)
        logits = torch.randn(1, 3, 256)
        with torch.no_grad():
            output.copy_ids.fill_(7)
            output.copy_weights.fill_(1 / output.copy_weights.shape[-1])
            output.copy_gate.fill_(0.4)
        mixed = model.workspace.mix_copy_logits(logits, output).exp()
        expected = 0.6 * logits.softmax(-1)
        expected[..., 7] += 0.4
        torch.testing.assert_close(mixed, expected)
        torch.testing.assert_close(mixed.sum(-1), torch.ones(1, 3))

    def test_all_masked_evidence_disables_the_copy_branch(self):
        core = ReasoningWorkspace(small())
        source = torch.zeros(2, 4, 64)
        ids = torch.zeros(2, 4, dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        plan = torch.zeros(2, 4, 6, 64)
        output = core(source, ids, mask, plan)
        self.assertEqual(int(torch.count_nonzero(output.copy_gate)), 0)
        self.assertTrue(torch.isfinite(output.hidden).all())
        logits = torch.randn(2, 4, 256)
        mixed = core.mix_copy_logits(logits, output)
        torch.testing.assert_close(mixed.exp(), logits.softmax(-1))
        for value in (output.state.fast, output.state.slow, output.state.keys,
                      output.state.values, output.state.scope, output.state.coverage):
            self.assertEqual(int(torch.count_nonzero(value)), 0)

    def test_half_precision_copy_mixture_is_a_normalised_distribution(self):
        for dtype in (torch.float16, torch.bfloat16):
            model = build().to(dtype=dtype)
            with torch.inference_mode():
                logits = model(torch.tensor([[5, 7, 9, 11, 13]])).logits
            self.assertTrue(torch.isfinite(logits).all())
            torch.testing.assert_close(logits.exp().sum(-1), torch.ones(1, 5), atol=1e-6, rtol=0)


class RecurrentWorkspaceTest(unittest.TestCase):
    def test_soft_stack_can_represent_push_pop_and_keep(self):
        config = small(scope_depth=3)
        core = ReasoningWorkspace(config)
        source = torch.randn(1, 3, 64)
        ids = torch.tensor([[5, 7, 9]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        plan = torch.randn(1, 6, 64)
        state = core.empty_state(source)
        state.scope = torch.randn_like(state.scope)
        old = state.scope.clone()
        for position, action in enumerate((1, 2, 0)):
            with torch.no_grad():
                core.scope_action.weight.zero_()
                core.scope_action.bias.fill_(-100)
                core.scope_action.bias[action] = 100
            output = core.step(source[:, position], ids[:, position], mask[:, position],
                               plan, state, source, ids, mask, position=position)
            if action == 1:
                torch.testing.assert_close(output.state.scope[:, 1:], old[:, :-1])
            elif action == 2:
                torch.testing.assert_close(output.state.scope[:, :-1], state.scope[:, 1:])
                self.assertEqual(int(torch.count_nonzero(output.state.scope[:, -1])), 0)
            else:
                torch.testing.assert_close(output.state.scope, state.scope)
            state = output.state

    def test_each_persistent_neural_state_has_a_path_to_the_prediction(self):
        torch.manual_seed(4)
        core = ReasoningWorkspace(small(slow_state_stride=2))
        source = torch.randn(1, 7, 64)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        plan = torch.randn(1, 7, 6, 64)
        with torch.inference_mode():
            state = core(source[:, :6], ids[:, :6], mask[:, :6], plan[:, :6]).state

            def read(current):
                fresh = replace(current, index=copy.deepcopy(state.index))
                return core.step(source[:, 6], ids[:, 6], mask[:, 6], plan[:, 6], fresh,
                                 source, ids, mask, position=6).hidden

            reference = read(state)
            for field in ("fast", "slow", "values", "scope"):
                altered = replace(state, **{field: torch.zeros_like(getattr(state, field))})
                self.assertGreater(float((reference - read(altered)).abs().max()), 1e-7, field)

    def test_workspace_bindings_and_slow_state_change_later_predictions(self):
        core = ReasoningWorkspace(small(slow_state_stride=2))
        source = torch.randn(1, 4, 64)
        ids = torch.tensor([[5, 7, 9, 11]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        plan = torch.randn(1, 4, 6, 64)
        first = core(source, ids, mask, plan)
        state = first.state
        self.assertGreater(float(state.values.abs().sum().detach()), 0)
        self.assertGreater(float(state.slow.abs().sum().detach()), 0)
        a = core.step(source[:, -1], ids[:, -1], mask[:, -1], plan[:, -1],
                     state, source, ids, mask, position=3)
        reset = core.empty_state(source)
        b = core.step(source[:, -1], ids[:, -1], mask[:, -1], plan[:, -1],
                     reset, source, ids, mask, position=3)
        self.assertGreater(float((a.hidden - b.hidden).abs().max().detach()), 1e-5)

    def test_plan_slots_affect_output_even_when_their_mean_is_unchanged(self):
        core = ReasoningWorkspace(small())
        source = torch.randn(1, 5, 64)
        ids = torch.tensor([[5, 7, 9, 11, 13]])
        mask = torch.ones_like(ids, dtype=torch.bool)
        plan = torch.randn(1, 5, 6, 64)
        shifted = plan.clone()
        direction = torch.randn(1, 5, 64)
        shifted[:, :, 0] += direction
        shifted[:, :, 1] -= direction
        torch.testing.assert_close(plan.mean(2), shifted.mean(2))
        first, second = core(source, ids, mask, plan), core(source, ids, mask, shifted)
        self.assertGreater(float((first.hidden - second.hidden).abs().max().detach()), 1e-5)
        self.assertTrue(bool((first.state.coverage > 0).all()))
        self.assertTrue(bool((first.state.coverage <= 1).all()))

    def test_deliberation_runs_the_configured_tied_cell_before_output(self):
        model = build(deliberation_steps=3)
        ids = torch.tensor([[5, 7, 9, 11]])
        with patch.object(model.workspace.refine, "forward", wraps=model.workspace.refine.forward) as refine:
            output = model(ids)
        self.assertEqual(refine.call_count, 3 * ids.shape[1])
        self.assertTrue(torch.isfinite(output.logits).all())

    def test_every_workspace_parameter_receives_nonzero_finite_gradients(self):
        model = build(slow_state_stride=3)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19, 21]])
        model(ids, labels=ids).loss.backward()
        for name, parameter in model.workspace.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_prompt_plan_conditions_the_expert_routes(self):
        model = build()
        hidden = torch.randn(1, 4, 64)
        positive = torch.randn(1, 4, 64) * 5
        a = model.clusters(hidden, context=positive)
        b = model.clusters(hidden, context=-positive)
        self.assertTrue(bool((a[1] != b[1]).any()))
        self.assertGreater(float((a[0] - b[0]).abs().max().detach()), 1e-4)


class CoreIntegrationTest(unittest.TestCase):
    def test_future_edits_and_longer_prefixes_do_not_change_earlier_predictions(self):
        model = build(leaf_tokens=4, slow_state_stride=3)
        ids = torch.tensor([[5, 7, 9, 5, 7, 11, 13, 15, 17, 19]])
        with torch.inference_mode():
            reference = model(ids).logits
            for edited in (1, 4, 8):
                altered = ids.clone()
                altered[:, edited] = 100
                changed = model(altered).logits
                torch.testing.assert_close(reference[:, :edited], changed[:, :edited],
                                           atol=2e-6, rtol=1e-5)
            for length in (1, 3, 7):
                prefix = model(ids[:, :length]).logits
                torch.testing.assert_close(prefix, reference[:, :length], atol=2e-6, rtol=1e-5)

    def test_batched_cache_matches_full_with_masks_and_segment_commits(self):
        model = build(leaf_tokens=4, slow_state_stride=3)
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19],
                            [21, 23, 25, 27, 29, 31, 33, 35]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 0, 1, 1, 1]])
        cached = model.prefill(ids[:, :2], idea_index=torch.tensor([2, 3]), attention_mask=mask[:, :2])
        with torch.inference_mode():
            for position in range(2, ids.shape[1]):
                cached = model.decode_step(ids[:, position:position + 1], cached.cache,
                                          attention_mask=mask[:, position:position + 1])
                full = model(ids[:, :position + 1], idea_index=torch.tensor([2, 3]),
                             attention_mask=mask[:, :position + 1])
                torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                           atol=3e-6, rtol=1e-5)

    def test_caches_are_independent_and_do_not_grow_per_step(self):
        model = build()
        ids = torch.tensor([[5, 7, 9]])
        first, second = model.prefill(ids), model.prefill(ids)
        storage = first.cache.workspace.evidence.data_ptr()
        count = len(second.cache.workspace.state.index.tables[0][0][5])
        model.decode_step(torch.tensor([[11]]), first.cache)
        self.assertEqual(first.cache.workspace.evidence.data_ptr(), storage)
        self.assertEqual(len(second.cache.workspace.state.index.tables[0][0][5]), count)
        self.assertEqual(second.cache.position, 3)

    def test_new_config_and_old_checkpoint_round_trip_without_silent_migration(self):
        self.assertTrue(SparseGraphConfig().capability_core)
        self.assertFalse(SparseGraphConfig.from_dict({}).capability_core)
        ids = torch.tensor([[5, 7, 9]])
        for enabled in (False, True):
            model = build(capability_core=enabled)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                model.save_pretrained(folder)
                if not enabled:
                    path = Path(folder) / "config.json"
                    values = json.loads(path.read_text(encoding="utf-8"))
                    values.pop("capability_core")
                    path.write_text(json.dumps(values), encoding="utf-8")
                loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
            self.assertEqual(loaded.config.capability_core, enabled)
            with torch.inference_mode():
                torch.testing.assert_close(model(ids).logits, loaded(ids).logits)

    def test_invalid_sizes_fail_when_the_config_is_created(self):
        for name in ("workspace_slots", "scope_depth", "deliberation_steps", "deliberation_rank",
                     "trace_buckets", "trace_bucket_slots", "exact_read_tokens", "slow_state_stride"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    small(**{name: 0})
                with self.assertRaises(ValueError):
                    small(**{name: 1.5})

    def test_candidate_budget_and_state_dimensions_follow_config(self):
        config = small(workspace_slots=3, plan_slots=2, deliberation_rank=7,
                       trace_buckets=5, trace_bucket_slots=1, exact_read_tokens=4)
        core = ReasoningWorkspace(config)
        source = torch.randn(2, 10, 64)
        ids = torch.randint(2, 250, (2, 10))
        mask = torch.ones_like(ids, dtype=torch.bool)
        output = core(source, ids, mask, torch.randn(2, 10, 2, 64))
        self.assertEqual(tuple(output.copy_ids.shape), (2, 10, 4))
        self.assertEqual(tuple(output.state.keys.shape), (2, 3, 7))
        self.assertEqual(tuple(output.state.values.shape), (2, 3, 64))
        self.assertEqual(tuple(output.state.coverage.shape), (2, 2))
        for position in range(10):
            self.assertTrue(bool((output.candidate_positions[:, position] <= position).all()))

    def test_small_budgets_and_ablation_switches_remain_finite_and_cached(self):
        variants = [dict(workspace_slots=1, scope_depth=1, deliberation_rank=1,
                         exact_read_tokens=1, trace_buckets=1, trace_bucket_slots=1),
                    dict(two_stage=False, long_memory=False, cluster_count=0),
                    dict(expert_layout="lowrank", deliberation_steps=3),
                    dict(expert_layout="shared", slow_state_stride=1)]
        ids = torch.tensor([[5, 7, 9, 11, 13]])
        for changes in variants:
            with self.subTest(changes=changes):
                model = build(**changes)
                cached = model.prefill(ids[:, :2], idea_index=2)
                with torch.inference_mode():
                    for position in range(2, ids.shape[1]):
                        cached = model.decode_step(ids[:, position:position + 1], cached.cache)
                        full = model(ids[:, :position + 1], idea_index=2)
                        self.assertTrue(torch.isfinite(cached.logits).all())
                        torch.testing.assert_close(cached.logits[:, -1], full.logits[:, -1],
                                                   atol=3e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()