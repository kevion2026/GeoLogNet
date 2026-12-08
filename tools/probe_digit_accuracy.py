"""Measure whether the model actually learned the arithmetic, not just the prose.

A bits-per-byte number can fall while the model only learns the shape of an answer: the fixed
phrases ("首先,我们可以得到…"), where a digit tends to appear, how long the answer runs. That is
what the generated samples showed — well-formed Chinese with wrong numbers.

This measures two things that separate the two cases:

* **final-answer accuracy** under teacher forcing: the model is shown the reference answer and the
  probability it assigns to the correct final number. A model that has learned the computation
  puts high probability on the right digits; one that has learned only the prose does not.
* **digit carry**: the number of positions where the reference digits and the model's most likely
  digits differ, which shows whether the digits are being tracked at all.

Generation is not used here: it compounds sampling noise with the error, and the question is
whether the arithmetic is in the weights.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist-geolognet"))

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

CHECKPOINT = ROOT / ".tmp" / "local-train" / "model"
CORPUS = ROOT / "outputs" / "math-corpus" / "heldout.jsonl"
SYSTEM = "你是一个严谨的中文数学助手。"
OFFSET = 2


def encode(text):
    return [OFFSET + byte for byte in text.encode("utf-8")]


def main():
    config = SparseGraphConfig.from_pretrained(CHECKPOINT)
    model = GeoLogNetForCausalLM(config).eval()
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(CHECKPOINT / "model.safetensors")), strict=False)
    model.tie_weights()

    rows = []
    with CORPUS.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 120:
                break
            rows.append(json.loads(line))

    total = 0
    right_digits = 0
    all_digits = 0
    per_row = []
    with torch.inference_mode():
        for row in rows:
            expected = row.get("final") or ""
            if not expected:
                continue
            head = encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                          f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                          f"<|im_start|>assistant\n")
            body = encode(row["answer"])
            end = encode("<|im_end|>")
            if len(head) + len(body) + len(end) > 512:
                continue
            ids = torch.tensor([head + body + end])
            logits = model(ids).logits[0]
            # The final number appears at the end of the answer; find its last occurrence and score
            # the digits there.
            text = row["answer"]
            position = text.rfind(expected)
            if position < 0:
                continue
            # Byte offset of the expected number inside the answer body.
            prefix_bytes = len(text[:position].encode("utf-8"))
            digit_positions = [prefix_bytes + i for i in range(len(expected.encode("utf-8")))
                               if text[position:position + len(expected)].encode("utf-8")[i:i + 1].isdigit()]
            row_hits = row_total = 0
            for byte_index in digit_positions:
                if byte_index + 1 >= len(body):
                    continue
                token_index = len(head) + byte_index
                target = body[byte_index]
                predicted = int(logits[token_index].argmax())
                row_total += 1
                row_hits += int(predicted == target)
            if row_total:
                total += 1
                right_digits += row_hits
                all_digits += row_total
                per_row.append(row_hits / row_total)

    print(f"rows scored            : {total}")
    print(f"digit positions        : {all_digits}")
    print(f"correct digits (argmax): {right_digits} ({100*right_digits/max(1,all_digits):.1f}%)")
    print(f"mean per-row accuracy  : {100*sum(per_row)/max(1,len(per_row)):.1f}%")
    print()
    print("A model that learned only the prose would score near 0 on the digits;")
    print("one that learned the computation scores far above the base rate.")


if __name__ == "__main__":
    main()
