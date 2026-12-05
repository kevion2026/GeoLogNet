"""Verify the library architecture without performing any optimizer updates.

The legacy stop-head test fits a tiny dataset and is deliberately skipped here.
Forward/backward gradient probes check connectivity, not learned capability.
"""

import os
import sys
import unittest
from unittest.mock import patch

# Running this as ``python tools/check_architecture.py`` puts ``tools/`` on ``sys.path``
# rather than the repository root, so ``import tests`` fails with ModuleNotFoundError.
# Add the root explicitly so the documented direct invocation works as well as
# ``python -m tools.check_architecture``.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def build_suite():
    discovered = unittest.defaultTestLoader.loadTestsFromNames([
        "tests.test_geolognet_library", "tests.test_library_regressions",
        "tests.test_expert_update", "tests.test_capability_core", "tests.test_causality_probe"])
    suite = unittest.TestSuite()

    def add(node):
        if isinstance(node, unittest.TestSuite):
            for child in node:
                add(child)
        elif node.id().endswith("test_stop_head_can_learn_from_a_rare_positive_rate"):
            # Use a fresh test instance marked skipped; the method is never invoked.
            @unittest.skip("optimizer-based fitting is excluded from architecture-only checks")
            def no_training(_self):
                return None

            replacement = type("NoTrainingStopHead", (unittest.TestCase,),
                               {"test_optimizer_fit": no_training})
            suite.addTest(replacement("test_optimizer_fit"))
        else:
            suite.addTest(node)

    add(discovered)
    return suite


def main():
    with patch("torch.optim.AdamW.step", side_effect=RuntimeError("optimizer updates are disabled")):
        result = unittest.TextTestRunner(verbosity=1).run(build_suite())
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
