"""A/B test: does the local-activation readout carry digits better than the softmax one?

The question is whether the "coarse ranking, then activate the neighbourhood" readout actually
moves the arithmetic, or only changes the shape of the loss. The measurement is the digit
accuracy under teacher forcing on the final answer: for each reference answer, the digits of the
final number are located, and the model is asked to predict each one with the reference answer
in context. A model that has learned the computation puts its argmax on the right digit.

Both arms are trained identically — same corpus, same seed, same steps, same everything except
``readout_mode`` — because the comparison is worthless if any other setting differs.
"""

from __future__ import annotations

import json
import pathlib
import re
import os
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist-geolognet"))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

CORPUS = ROOT / "outputs" / "math-corpus"
SYSTEM = "你是一个严谨的中文数学助手。"
OFFSET = 2
CONTEXT = 512
STEPS = 30


def encode(text):
    return [OFFSET + byte for byte in text.encode("utf-8")]


def load(limit):
    train = []
    with (CORPUS / "train.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= limit:
                break
            train.append(json.loads(line))
    held = []
    with (CORPUS / "heldout.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 300:
                break
            held.append(json.loads(line))
    return train, held


def pack(rows):
    """Pack exactly like the trainer: trim an over-long instruction, cap the answer."""
    blocks = []
    for row in rows:
        head = encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                      f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                      f"<|im_start|>assistant\n")
        body = encode(row["answer"])
        end = encode("<|im_end|>")
        if len(body) < 48:
            continue
        if len(head) + len(end) + 8 >= CONTEXT:
            keep = CONTEXT - len(end) - 8 - min(len(body), 32)
            if keep < 16:
                continue
            head = head[-keep:]
        room = CONTEXT - len(head) - len(end)
        if room < 8:
            continue
        body = body[:room]
        blocks.append((head + body + end, [-100] * len(head) + body + end))
    return blocks


def digit_accuracy(model, rows, limit=40):
    """How often the model puts its argmax on the correct digit of the final answer."""
    hits = total = 0
    with torch.inference_mode():
        for row in rows[:limit]:
            expected = row.get("final") or ""
            if not expected:
                continue
            text = row["answer"]
            position = text.rfind(expected)
            if position < 0:
                continue
            prefix = len(text[:position].encode("utf-8"))
            raw = expected.encode("utf-8")
            digits = [prefix + i for i in range(len(raw)) if raw[i:i + 1].isdigit()]
            if not digits:
                continue
            head = encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                          f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                          f"<|im_start|>assistant\n")
            body = encode(text)
            end = encode("<|im_end|>")
            if len(head) + len(body) + len(end) > CONTEXT:
                continue
            ids = torch.tensor([head + body + end])
            logits = model(ids).logits[0]
            for byte_index in digits:
                token_index = len(head) + byte_index
                if token_index >= len(head) + len(body):
                    continue
                predicted = int(logits[token_index].argmax())
                hits += int(predicted == body[byte_index])
                total += 1
    return hits, total


def run(mode, keep, expand, train_blocks, held_rows, threads):
    torch.set_num_threads(threads)
    config = SparseGraphConfig(
        vocab_size=258, hidden_size=320, max_position_embeddings=CONTEXT + 1, pool_size=160,
        cluster_count=24, cluster_width=1024, cluster_active=2, expert_layout="lowrank",
        expert_rank=16, expert_update="gated_rms", two_stage=True, capability_core=True,
        long_memory=True, two_hop=True, output_layers=2, dropout=0.05,
        propagation_chunk=128, plan_slots=6, idea_codes=8, idea_rank=16, stop_head=True,
        readout_mode=mode, readout_keep=keep, readout_expand=expand,
    )
    # The seed has to be set *before* the model is built: constructing it draws the initial
    # weights, so seeding afterwards gave every arm a different initialisation and the
    # comparison measured the initialisation rather than the readout. With the seed first, the
    # arms differ only in the readout.
    torch.manual_seed(20261209)
    model = GeoLogNetForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=0.01)
    model.train()
    started = time.time()
    for step in range(STEPS):
        picks = [train_blocks[i] for i in torch.randint(0, len(train_blocks), (4,)).tolist()]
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
        if (step + 1) % 20 == 0:
            print(f"    step {step+1:3d}/{STEPS}  loss {float(loss.detach()):.4f}  "
                  f"{(time.time()-started):.0f}s", flush=True)
    model.eval()
    hits, total = digit_accuracy(model, held_rows)
    return hits, total, time.time() - started


def main():
    # The thread count is read from the process, not inherited from a previous run: after the
    # training script set it to four, a later run would silently keep four and take twice as
    # long as the machine allows.
    threads = max(1, min(8, os.cpu_count() or 4))
    torch.set_num_threads(threads)
    train_rows, held_rows = load(6000)
    train_blocks = pack(train_rows)
    print(f"train blocks {len(train_blocks)} | held-out rows {len(held_rows)} "
          f"| steps {STEPS} | threads {threads}", flush=True)
    print(f"samples seen per arm: {len(train_blocks) * 4 * STEPS:,}", flush=True)

    arms = [
        ("softmax", 0, 0),
        ("local", 1, 0),
        ("local", 2, 2),
        ("local", 4, 4),
    ]
    print(f"\n{'arm':<22} {'digit acc':>12} {'time':>8}")
    for mode, keep, expand in arms:
        hits, total, seconds = run(mode, keep, expand, train_blocks, held_rows, threads)
        name = f"{mode} keep={keep} exp={expand}"
        print(f"{name:<22} {hits:>4}/{total:<4} {100*hits/max(1,total):>5.1f}% {seconds:>6.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
