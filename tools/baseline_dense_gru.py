"""A dense GRU baseline on the same corpus, for the architecture-versus-training comparison.

The question this answers is narrow and important. The sparse-graph model reached a held-out 1.75
bits per byte but predicted the correct final digit of an answer only 1.5% of the time. Two
explanations fit that: the architecture cannot carry a digit across positions, or the run simply
did not train long enough. A dense recurrent model of the same size, on the same data, with the
same budget, separates them — if the dense model reaches a usable digit accuracy, the sparse
architecture is the limit; if it does not, the budget was.

The baseline is deliberately plain: an embedding, a stacked GRU, and a tied output head. No
attention, no experts, no hierarchy, no retrieval. Nothing that could flatter it and nothing that
could handicap it beyond the CPU budget.

It reuses the sparse library's packing, byte-level encoding and loss so that the only difference
between the two arms is the architecture.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sys
import time

import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from train_math_modelscope import encode, pack  # noqa: E402

SYSTEM = "你是一个严谨的中文数学助手。"


class DenseGRU(nn.Module):
    """Embedding, stacked GRU, tied head — the plainest recurrent language model."""

    def __init__(self, vocab_size=258, width=320, layers=2, context=512):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=0)
        self.embedding.weight.data.normal_(0, 0.02)
        self.norm = nn.LayerNorm(width)
        self.gru = nn.GRU(width, width, num_layers=layers, batch_first=True)
        self.head = nn.Linear(width, vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        self.context = context

    def forward(self, input_ids, labels=None):
        hidden = self.embedding(input_ids)
        output, _ = self.gru(self.norm(hidden))
        logits = self.head(output)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
            shift_labels = labels[:, 1:].reshape(-1)
            loss = nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)
        return logits, loss


def digit_accuracy(model, rows, limit=40, context=512):
    """How often the model puts its argmax on the correct digit of the final answer."""
    hits = total = 0
    model.eval()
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
            if len(head) + len(body) + len(end) > context:
                continue
            ids = torch.tensor([head + body + end])
            labels = torch.tensor([[-100] * len(head) + body + end])
            logits, _ = model(ids, labels)
            logits = logits[0]
            for byte_index in digits:
                token_index = len(head) + byte_index
                if token_index >= len(head) + len(body):
                    continue
                hits += int(int(logits[token_index].argmax()) == body[byte_index])
                total += 1
    model.train()
    return hits, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(ROOT / "outputs" / "math-corpus"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--out", default=str(ROOT / ".tmp" / "dense-gru"))
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    corpus = pathlib.Path(args.corpus)
    train_rows, held_rows = [], []
    with (corpus / "train.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 20000:
                break
            train_rows.append(json.loads(line))
    with (corpus / "heldout.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 300:
                break
            held_rows.append(json.loads(line))
    random.Random(args.seed).shuffle(train_rows)
    blocks = pack(train_rows, args.context)
    print(f"train blocks {len(blocks)} | held rows {len(held_rows)} | steps {args.steps}",
          flush=True)

    torch.manual_seed(args.seed)
    model = DenseGRU(width=args.width, layers=args.layers, context=args.context)
    parameters = int(sum(p.numel() for p in model.parameters()))
    print(f"parameters {parameters:,} ({parameters/1e6:.2f}M)", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    model.train()
    started = time.time()
    running = 0.0
    for step in range(args.steps):
        picks = [blocks[i] for i in torch.randint(0, len(blocks), (args.batch,)).tolist()]
        width = max(len(ids) for ids, _ in picks)
        ids = torch.full((len(picks), width), 257, dtype=torch.long)
        labels = torch.full((len(picks), width), -100, dtype=torch.long)
        for index, (sequence, values) in enumerate(picks):
            ids[index, :len(sequence)] = torch.tensor(sequence)
            labels[index, :len(values)] = torch.tensor(values)
        _, loss = model(ids, labels)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % args.eval_every == 0:
            hits, total = digit_accuracy(model, held_rows, context=args.context)
            print(f"step {step+1:5d}  {time.time()-started:6.0f}s  "
                  f"train {running/(step+1)/math.log(2):.3f} bpb  "
                  f"digit accuracy {hits}/{total} ({100*hits/max(1,total):.1f}%)", flush=True)

    hits, total = digit_accuracy(model, held_rows, context=args.context)
    print(f"\nfinal digit accuracy: {hits}/{total} ({100*hits/max(1,total):.1f}%)")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
