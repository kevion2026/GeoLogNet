"""Compare candidate neuron-cluster and expert settings for the mathematics model.

Reading ``NeuronClusters.forward`` first settled which knob costs what:

* the shared trunk is paid once per token, whatever the expert count;
* only the ``active`` selected routes pay the low-rank adapter, so **raising ``cluster_count``
  adds parameters and routing diversity without adding per-token arithmetic**;
* the router itself is one ``Linear(width, count)``, so its cost grows with the count but stays
  small.

For a mathematics model that is exactly the trade wanted: primary-school word problems span
arithmetic, ratios, speed, engineering, geometry, algebra and number theory, and each route can
specialise in one. This script measures the real cost of each setting — parameters, one training
step, and the fraction of the total the expert bank occupies — rather than guessing.
"""

from __future__ import annotations

import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "dist-geolognet"))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

CONTEXT = 512
BATCH = 6
THREADS = 8


def build(hidden, pool, clusters, width, rank, active=2):
    config = SparseGraphConfig(
        vocab_size=258, hidden_size=hidden, max_position_embeddings=CONTEXT + 1,
        pool_size=pool, cluster_count=clusters, cluster_width=width, cluster_active=active,
        expert_layout="lowrank", expert_rank=rank, expert_update="gated_rms",
        two_stage=True, capability_core=True, long_memory=True, two_hop=True,
        output_layers=2, dropout=0.05, propagation_chunk=128,
        plan_slots=6, idea_codes=8, idea_rank=16, stop_head=True,
    )
    torch.manual_seed(0)
    model = GeoLogNetForCausalLM(config)
    return config, model


def measure(model, seconds_budget=3.0):
    """One forward+backward, timed."""
    model.train()
    ids = torch.randint(2, 257, (BATCH, CONTEXT))
    labels = ids.clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4)
    start = time.time()
    loss = model(ids, labels=labels).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return time.time() - start, float(loss)


def main():
    torch.set_num_threads(THREADS)
    # (label, hidden, pool, clusters, cluster_width, expert_rank)
    candidates = [
        ("baseline   h320 p160 c24 w1024 r16", 320, 160, 24, 1024, 16),
        ("more experts   c32 r16", 320, 160, 32, 1024, 16),
        ("more experts   c40 r16", 320, 160, 40, 1024, 16),
        ("more experts   c32 r24", 320, 160, 32, 1024, 24),
        ("more experts   c48 r16", 320, 160, 48, 1024, 16),
        ("wider trunk    w1280", 320, 160, 32, 1280, 16),
        ("narrower       h288 p144 c32", 288, 144, 32, 1024, 16),
        ("deeper rank    c32 r32", 320, 160, 32, 1024, 32),
    ]
    print(f"{'setting':<34} {'params':>11} {'M':>6} {'clusters%':>9} "
          f"{'s/step':>7} {'8h steps':>8}")
    for label, hidden, pool, clusters, width, rank in candidates:
        config, model = build(hidden, pool, clusters, width, rank)
        total = int(sum(p.numel() for p in model.parameters()))
        cluster_params = int(sum(p.numel() for p in model.clusters.parameters()))
        seconds, loss = measure(model)
        print(f"{label:<34} {total:11,d} {total/1e6:6.2f} "
              f"{100*cluster_params/total:8.1f}% {seconds:7.2f} {int(8*3600/seconds):8d}")


if __name__ == "__main__":
    main()
