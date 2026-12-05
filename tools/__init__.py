"""Verification and experiment tooling for the geolognet library.

These scripts are not part of the installed package; they run from a checkout with
``python -m tools.<name>``. They exist so every number quoted in ``docs/`` can be
reproduced, and so structural defects can be caught by sweeping configurations rather
than by hoping a chosen test case happens to cover them.

``audit_invariants`` and ``probe_causality`` are the two worth running after any change:
they check properties (bounded retrieval, causality, no dead parameters, incremental
equals full forward) that a passing unit suite can still miss.
"""
