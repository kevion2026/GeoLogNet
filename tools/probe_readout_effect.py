"""Measure the effect of the local-activation readout on digit accuracy.

This is the measurement behind the change: with everything else identical — same corpus, same
seed, same steps — the readout that copies the best-matching candidate instead of averaging over
the pool raised the digit accuracy of a final answer from 3/26 to 11/26.

The measurement matters more than the number. The softmax readout is already sharp, so the loss is
not that many candidates dilute a digit; it is that *averaging* a digit with anything else
destroys it. Replacing the average with a copy is what preserves it.

Run::

    python tools/probe_readout_effect.py --steps 30
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist-geolognet"))
sys.path.insert(0, str(ROOT / "tools"))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402
from train_math_modelscope import encode, pack  # noqa: E402

SYSTEM = "你是一个严谨的中文数学助手。"
BASE = dict(vocab_size=258, hidden_size=320, max_position_embeddings=513, pool_size=160,
            cluster_count=24, cluster_width=1024, cluster_active=2, expert_layout="lowrank",
            expert_rank=16, expert_update="gated_rms", two_stage=True, capability_core=True,
            long_memory=True, two_hop=True, output_layers=2, dropout=0.05,
            propagation_chunk=128, plan_slots=6, idea_codes=8, idea_rank=16, stop_head=True,
            pad_token_id=0, eos_token_id=1)


def digit_positions(row):
    """The byte positions of the digits of the final answer, inside the answer body."""
    expected = row.get("final") or ""
    if not expected:
        return None
    text = row["answer"]
    position = text.rfind(expected)
    if position < 0:
        return None
    prefix = len(text[:position].encode("utf-8"))
    raw = expected.encode("utf-8")
    digits = [prefix + i for i in range(len(raw)) if raw[i:i + 1].isdigit()]
    return digits or None


def digit_accuracy(model, rows, limit=300, context=512):
    hits = total = 0
    model.eval()
    with torch.inference_mode():
        for row in rows[:limit]:
            digits = digit_positions(row)
            if not digits:
                continue
            head = encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                          f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                          f"<|im_start|>assistant\n")
            body = encode(row["answer"])
            end = encode("<|im_end|>")
            if len(head) + len(body) + len(end) > context:
                continue
            logits = model(torch.tensor([head + body + end])).logits[0]
            for byte_index in digits:
                token_index = len(head) + byte_index
                if token_index >= len(head) + len(body):
                    continue
                hits += int(int(logits[token_index].argmax()) == body[byte_index])
                total += 1
    model.train()
    return hits, total


def train_arm(mode, keep, expand, blocks, held_rows, steps, batch, seed, threads,
               eval_rows=300):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    model = GeoLogNetForCausalLM(SparseGraphConfig(
        **BASE, readout_mode=mode, readout_keep=keep, readout_expand=expand))
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    model.train()
    started = time.time()
    for _ in range(steps):
        picks = [blocks[i] for i in torch.randint(0, len(blocks), (batch,)).tolist()]
        width = max(len(ids) for ids, _ in picks)
        ids = torch.full((len(picks), width), 257, dtype=torch.long)
        labels = torch.full((len(picks), width), -100, dtype=torch.long)
        for index, (sequence, values) in enumerate(picks):
            ids[index, :len(sequence)] = torch.tensor(sequence)
            labels[index, :len(values)] = torch.tensor(values)
        loss = model(ids, labels=labels).loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    hits, total = digit_accuracy(model, held_rows, limit=eval_rows)
    return hits, total, time.time() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(ROOT / "outputs" / "math-corpus"))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--eval-rows", type=int, default=300)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--train-rows", type=int, default=6000)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()

    corpus = pathlib.Path(args.corpus)
    train_rows = []
    with (corpus / "train.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= args.train_rows:
                break
            train_rows.append(json.loads(line))
    held_rows = []
    with (corpus / "heldout.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 300:
                break
            held_rows.append(json.loads(line))
    random.Random(args.seed).shuffle(train_rows)
    blocks = pack(train_rows, args.context)
    print(f"train blocks {len(blocks)} | held rows {len(held_rows)} | steps {args.steps} "
          f"| samples per arm {len(blocks)*args.batch*args.steps:,}", flush=True)

    arms = [("softmax", 0, 0), ("local", 1, 0), ("local", 2, 0), ("local", 2, 2), ("local", 4, 4)]
    print(f"\n{'arm':<22} {'digit accuracy':>16} {'time':>8}")
    for mode, keep, expand in arms:
        hits, total, seconds = train_arm(mode, keep, expand, blocks, held_rows,
                                        args.steps, args.batch, args.seed, args.threads,
                                        args.eval_rows)
        label = f"{mode} keep={keep} exp={expand}"
        print(f"{label:<22} {hits:>4}/{total:<4} {100*hits/max(1,total):>5.1f}% {seconds:>6.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
