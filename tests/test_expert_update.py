"""Expert signal, training, causality and checkpoint compatibility contracts."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, NeuronClusters, SparseGraphConfig
from tests.test_geolognet_library import build, small


class ExpertUpdateTest(unittest.TestCase):
    def test_update_has_a_controlled_scale_at_different_widths(self):
        for width, inner, count in ((32, 64, 4), (64, 256, 8), (256, 2816, 64)):
            torch.manual_seed(3)
            cluster = NeuronClusters(small(hidden_size=width, cluster_width=inner,
                                           cluster_count=count, expert_residual_init=0.25))
            hidden = torch.randn(1, 8, width)
            result, routes, _ = cluster(hidden)
            ratio = (result - hidden).norm(dim=-1) / hidden.norm(dim=-1)
            torch.testing.assert_close(ratio, torch.full_like(ratio, 0.25), atol=1e-5, rtol=0)
            self.assertEqual(routes.shape[-1], 2)

    def test_gate_can_suppress_the_update_instead_of_forcing_a_floor(self):
        cluster = NeuronClusters(small())
        with torch.no_grad():
            cluster.update_gate.weight.zero_()
            cluster.update_gate.bias.fill_(-30)
        hidden = torch.randn(2, 8, 64)
        torch.testing.assert_close(cluster(hidden)[0], hidden, atol=1e-6, rtol=0)

    def test_relative_update_does_not_vanish_when_the_residual_scale_changes(self):
        cluster = NeuronClusters(small(hidden_size=128, cluster_width=512, cluster_count=64))
        hidden = torch.randn(1, 8, 128)
        for scale in (0.1, 1., 10.):
            source = hidden * scale
            result = cluster(source)[0]
            ratio = (result - source).norm(dim=-1) / source.norm(dim=-1)
            torch.testing.assert_close(ratio, torch.full_like(ratio, 0.25), atol=1e-5, rtol=0)

    def test_gate_learns_content_dependent_amplitude(self):
        cluster = NeuronClusters(small())
        with torch.no_grad():
            cluster.update_gate.weight.zero_()
            cluster.update_gate.weight[0, 0] = 4
        hidden = torch.randn(2, 8, 64)
        hidden[0, :, 0] = -3
        hidden[1, :, 0] = 3
        result = cluster(hidden)[0]
        ratio = (result - hidden).norm(dim=-1) / hidden.norm(dim=-1)
        self.assertGreater(float(ratio[1].mean().detach()), float(ratio[0].mean().detach()) + 0.5)

    def test_expert_is_nonlinear_inside_the_wide_projection(self):
        # One route removes routing and mixture changes from the nonlinearity probe.
        cluster = NeuronClusters(small(cluster_count=1, cluster_active=1))
        a = torch.randn(4, 64)
        b = torch.randn(4, 64)

        def transform(value):
            return torch.nn.functional.linear(cluster._activation(
                torch.nn.functional.linear(value, cluster.up[0])), cluster.down[0])

        self.assertGreater(float((transform(a + b) - transform(a) - transform(b))
                                 .abs().mean().detach()), 0.01)

    def test_gate_and_selected_experts_receive_actual_nonzero_gradients(self):
        model = build()
        ids = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19]])
        model(ids, labels=ids).loss.backward()
        for name in ("up", "down", "router.weight", "update_gate.weight", "update_gate.bias"):
            parameter = dict(model.clusters.named_parameters())[name]
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0, name)

    def test_zero_expert_output_does_not_invent_an_update_or_nan(self):
        cluster = NeuronClusters(small())
        with torch.no_grad():
            cluster.down.zero_()
        hidden = torch.randn(1, 4, 64, requires_grad=True)
        result = cluster(hidden)[0]
        torch.testing.assert_close(result, hidden)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(cluster.down.grad).all())
        zeros = torch.zeros(1, 4, 64, requires_grad=True)
        cluster(zeros)[0].sum().backward()
        self.assertTrue(torch.isfinite(zeros.grad).all())

    def test_new_and_legacy_modes_round_trip_for_every_layout(self):
        ids = torch.tensor([[5, 7, 9, 11, 13, 15]])
        for layout in ("independent", "shared", "lowrank"):
            for update in ("legacy", "gated_rms"):
                with self.subTest(layout=layout, update=update):
                    model = build(expert_layout=layout, expert_update=update)
                    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                        model.save_pretrained(folder)
                        loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
                    with torch.inference_mode():
                        torch.testing.assert_close(model(ids).logits, loaded(ids).logits)

    def test_old_checkpoint_without_new_fields_keeps_legacy_function(self):
        model = build(expert_update="legacy")
        ids = torch.tensor([[5, 7, 9, 11, 13, 15]])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            model.save_pretrained(folder)
            path = Path(folder) / "config.json"
            values = json.loads(path.read_text(encoding="utf-8"))
            values.pop("expert_update")
            values.pop("expert_residual_init")
            path.write_text(json.dumps(values), encoding="utf-8")
            loaded = GeoLogNetForCausalLM.from_pretrained(folder, strict=True)
        self.assertEqual(loaded.config.expert_update, "legacy")
        self.assertIsNone(loaded.clusters.update_gate)
        with torch.inference_mode():
            torch.testing.assert_close(model(ids).logits, loaded(ids).logits)

    def test_new_config_and_old_dict_have_explicit_defaults(self):
        self.assertEqual(SparseGraphConfig().expert_update, "gated_rms")
        self.assertEqual(SparseGraphConfig.from_dict({}).expert_update, "legacy")
        self.assertEqual(small().clone().expert_update, "gated_rms")
        for changes in (dict(expert_update="unknown"), dict(expert_residual_init=0),
                        dict(expert_residual_init=1), dict(expert_residual_init=float("nan"))):
            with self.assertRaises(ValueError):
                small(**changes)


if __name__ == "__main__":
    unittest.main()
