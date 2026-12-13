"""Test the probe with known causal and deliberately leaking models, without fitting."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tools import probe_causality as tool


class ProbeModel(torch.nn.Module):
    def __init__(self, late_leak=False, nonfinite_call=None):
        super().__init__()
        # Exactly two content ids makes accidentally skipped no-op edits easy to catch.
        self.config = SimpleNamespace(vocab_size=4, max_position_embeddings=128,
                                      pad_token_id=0, bos_token_id=0, eos_token_id=1)
        self.dropout = torch.nn.Dropout(.8)
        self.late_leak = late_leak
        self.nonfinite_call = nonfinite_call
        self.calls = 0

    def forward(self, ids):
        self.calls += 1
        logits = self.dropout(ids.float()).unsqueeze(-1).repeat(1, 1, 2)
        if self.late_leak:
            # Position 0 reads only the final token. Editing position 1 cannot reveal it.
            logits[:, 0, 0] = ids[:, -1].float()
        if self.calls == self.nonfinite_call:
            logits[:, 0, 0] = float("nan")
        return SimpleNamespace(logits=logits)


class CausalityProbeTest(unittest.TestCase):
    def test_every_position_is_actually_edited_in_every_repeat(self):
        for length, repeats in ((2, 1), (8, 3), (20, 2)):
            model = ProbeModel()
            report = tool.probe(model, length=length, changes=repeats)
            self.assertTrue(report["coverage_complete"])
            self.assertEqual(report["completed_comparisons"], repeats * (length - 1))
            self.assertEqual(model.calls, 1 + repeats * (length - 1))
            self.assertEqual(report["position_counts"], {i: repeats for i in range(1, length)})
            for row in report["changes"]:
                self.assertNotEqual(row["original_token"], row["replacement_token"])

    def test_detects_a_leak_that_exists_only_at_the_last_position(self):
        report = tool.probe(ProbeModel(late_leak=True), length=10, changes=2)
        self.assertEqual(report["position"], 9)
        self.assertEqual(report["leak"], 1.)
        self.assertTrue(report["coverage_complete"])
        self.assertTrue(all(row["leak"] == 0 for row in report["changes"] if row["edited"] < 9))

    def test_causal_model_passes_and_training_mode_is_restored(self):
        model = ProbeModel().train()
        report = tool.probe(model, length=8, changes=2)
        self.assertEqual(report["leak"], 0)
        self.assertTrue(model.training)

    def test_nonfinite_logits_are_rejected_and_mode_is_restored(self):
        for call in (1, 2):
            model = ProbeModel(nonfinite_call=call).train()
            with self.assertRaisesRegex(ValueError, "logits"):
                tool.probe(model, length=5, changes=1)
            self.assertTrue(model.training)

    def test_empty_coverage_cannot_be_accepted(self):
        for length, repeats in ((1, 2), (8, 0), (8, -1)):
            with self.assertRaises(ValueError):
                tool.probe(ProbeModel(), length=length, changes=repeats)

    def test_context_overflow_and_uneditable_vocabulary_are_rejected(self):
        model = ProbeModel()
        with self.assertRaises(ValueError):
            tool.probe(model, length=129)
        model.config.vocab_size = 2
        with self.assertRaisesRegex(ValueError, "two non-padding"):
            tool.probe(model, length=8)

    def test_cli_reports_a_failure_exit_code_for_the_negative_control(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "nested" / "probe.json"
            stdout = io.StringIO()
            with patch.object(tool, "GeoLogNetForCausalLM", return_value=ProbeModel(late_leak=True)), \
                 patch("sys.argv", ["probe_causality", str(path), "--length", "8", "--changes", "2"]), \
                 contextlib.redirect_stdout(stdout):
                code = tool.main()
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(code, 1)
        self.assertFalse(report["causal"])
        self.assertEqual(report["completed_comparisons"], 14)
        self.assertIn("FAIL", stdout.getvalue())

    def test_cli_rejects_incomplete_coverage_even_if_the_recorded_leak_is_zero(self):
        report = {"leak": 0., "changes": [], "coverage_complete": False}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "probe.json"
            with patch.object(tool, "GeoLogNetForCausalLM", return_value=ProbeModel()), \
                 patch.object(tool, "probe", return_value=report), \
                 patch("sys.argv", ["probe_causality", str(path)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                code = tool.main()
        self.assertEqual(code, 1)
        self.assertFalse(report["causal"])


if __name__ == "__main__":
    unittest.main()
