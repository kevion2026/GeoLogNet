"""Test the trained mathematics checkpoint: generate answers and check them.

The loss says how well the model predicts bytes; it does not say whether the answers are usable.
This loads the checkpoint that the local run has been writing, asks it questions it has not seen,
and checks two things that a bits-per-byte number cannot show:

* do the answers come out as readable Chinese, or as the byte soup a broken decoder produces;
* is the final numeric answer right? The corpus records a final value for 96% of its rows, and a
  model that has learned arithmetic should reproduce it for simple problems.

Generation goes through the library's own ``generate``, which is the path a user would take, so
this also exercises the decode path rather than a bespoke loop.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist-geolognet"))

from geolognet import GenerationConfig, SparseGraphConfig, generate  # noqa: E402

CHECKPOINT = ROOT / ".tmp" / "local-train" / "model"
CORPUS = ROOT / "outputs" / "math-corpus" / "heldout.jsonl"
SYSTEM = "你是一个严谨的中文数学助手。"


def byte_tokenizer():
    """The byte-level encoding the model was trained with."""
    class Tokenizer:
        def encode(self, text):
            return [2 + b for b in text.encode("utf-8")]

        def decode(self, tokens, skip_special_tokens=True):
            raw = bytearray()
            for token in tokens:
                value = int(token)
                if skip_special_tokens and value in (0, 1):
                    continue
                if 2 <= value < 258:
                    raw.append(value - 2)
            return raw.decode("utf-8", "replace").rstrip("\ufffd")

    return Tokenizer()


def prompt_for(question):
    text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    return torch.tensor([[2 + b for b in text.encode("utf-8")]])


def numbers(text):
    return re.findall(r"\d+(?:\.\d+)?", text)


def main():
    config = SparseGraphConfig.from_pretrained(CHECKPOINT)
    model = __import__("geolognet").GeoLogNetForCausalLM(config).eval()
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(CHECKPOINT / "model.safetensors")), strict=False)
    model.tie_weights()
    print(f"checkpoint: {sum(p.numel() for p in model.parameters()):,} parameters")

    rows = []
    with CORPUS.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= 400:
                break
            rows.append(json.loads(line))

    tokenizer = byte_tokenizer()
    correct = total = 0
    print("\n" + "=" * 78)
    for row in rows[:6]:
        ids = prompt_for(row["prompt"])
        output = generate(model, ids, GenerationConfig(
            max_new_tokens=220, temperature=0.0, use_idea=True,
            stop_threshold=0.5, repetition_penalty=1.05), tokenizer=tokenizer)
        text = tokenizer.decode(output.sequences[0][ids.shape[1]:].tolist())
        expected = row.get("final") or ""
        got = numbers(text)
        want = numbers(expected)
        hit = bool(want) and bool(got) and got[-1] == want[-1]
        if want:
            total += 1
            correct += int(hit)
        print(f"Q: {row['prompt'][:70]}")
        print(f"A: {text[:190]!r}")
        print(f"   expected final {expected!r} | got {got[-1] if got else None!r} "
              f"| {'MATCH' if hit else ('MISS' if want else 'no reference')}")
        print("-" * 78)

    print(f"\nfinal-answer matches: {correct}/{total}")


if __name__ == "__main__":
    main()
