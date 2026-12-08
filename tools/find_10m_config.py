"""Find a configuration near 10M parameters for the sparse-graph architecture.

The parameter budget is dominated by the neuron clusters, so the layout choice is the main knob:
``independent`` gives every expert its own wide up/down pair, ``lowrank`` shares a trunk and adds
a per-expert low-rank adapter, and ``shared`` has no experts at all. Measured on the 6.2M model,
``lowrank`` kept a distinct transform per route at a small fraction of the parameters.

Each candidate is built and counted for real rather than estimated, because the count depends on
which optional modules a configuration switches on (``capability_core``, ``cluster_relay``,
``long_memory``), and an estimate that ignores them lands on the wrong number.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dist-geolognet"))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402


def count(config: SparseGraphConfig) -> int:
    model = GeoLogNetForCausalLM(config)
    return int(sum(parameter.numel() for parameter in model.parameters()))


def breakdown(config: SparseGraphConfig) -> dict:
    model = GeoLogNetForCausalLM(config)
    groups = {}
    for name, parameter in model.named_parameters():
        head = name.split(".")[0]
        groups[head] = groups.get(head, 0) + int(parameter.numel())
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=float, default=10_000_000)
    args = parser.parse_args()

    base = dict(
        vocab_size=258,               # byte-level: 2 + byte, so 258 ids
        max_position_embeddings=1025, # 1024 context + 1
        two_stage=True,
        capability_core=True,
        long_memory=True,
        two_hop=True,
        expert_layout="lowrank",
        expert_update="gated_rms",
        output_layers=2,
        dropout=0.05,
    )

    candidates = [
        ("A", dict(hidden_size=320, pool_size=128, cluster_count=16, cluster_width=1024)),
        ("B", dict(hidden_size=384, pool_size=128, cluster_count=16, cluster_width=1024)),
        ("C", dict(hidden_size=256, pool_size=192, cluster_count=24, cluster_width=1024)),
        ("D", dict(hidden_size=320, pool_size=160, cluster_count=24, cluster_width=1024)),
        ("E", dict(hidden_size=384, pool_size=192, cluster_count=20, cluster_width=1024)),
        ("F", dict(hidden_size=320, pool_size=192, cluster_count=24, cluster_width=1024)),
        ("G", dict(hidden_size=448, pool_size=192, cluster_count=16, cluster_width=1024)),
    ]

    print(f"{'':2} {'hidden':>6} {'pool':>5} {'clu':>4} {'width':>6} {'params':>12} {'M':>7}")
    best = None
    for name, over in candidates:
        values = dict(base)
        values.update(over)
        config = SparseGraphConfig(**values)
        total = count(config)
        mark = ""
        distance = abs(total - args.target)
        if best is None or distance < best[0]:
            best = (distance, name, over, total)
        print(f"{name:2} {over['hidden_size']:6d} {over['pool_size']:5d} "
              f"{over['cluster_count']:4d} {over['cluster_width']:6d} {total:12,d} {total/1e6:7.3f}{mark}")

    print(f"\nclosest to {args.target/1e6:.1f}M: {best[1]}  {best[3]:,} params")
    groups = breakdown(SparseGraphConfig(**{**base, **best[2]}))
    print("\nparameter groups:")
    for name, value in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<22} {value:12,d}  {100*value/best[3]:5.1f}%")


if __name__ == "__main__":
    main()
