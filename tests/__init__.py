"""Library test suite, runnable with ``python -m unittest tests.test_geolognet_library``.

These tests only need the installed library and torch: no corpus, no checkpoint and no
network. They cover the config contract, the forward shape and finiteness, causality, that
every parameter receives gradient, the idea variable reaching the logits, incremental
decoding matching the full forward, session isolation, bounded retrieval, save/load
equality, and a sweep of edge geometries.
"""
