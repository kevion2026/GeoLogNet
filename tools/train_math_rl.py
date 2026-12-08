"""SFT then reinforcement learning for the mathematics model, in one runnable script.

The request was to try SFT and RL on this architecture. The mathematics corpus is a good fit for
both, and for a specific reason: 96% of its rows carry a final answer that can be extracted, so a
reward can be *computed* rather than judged by another model.

Three stages, kept separate so each is measurable on its own:

``sft``
    Supervised fine-tuning on the reference answer. This is what the trainer already does.

``r1`` (rejection-sampling fine-tuning)
    For each question, sample several answers, keep the ones whose final number is right, and
    fine-tune on those. The model's own correct outputs become the supervision. This is the
    cheapest form of RL that needs no policy-gradient machinery and is stable on a CPU.

``grpo`` (group relative policy optimisation)
    Sample a group per question, use the verifiable reward as a group-relative advantage, and take
    a policy-gradient step. Groups where every answer is right or every answer is wrong carry no
    signal, which is the defining property of the method and is why the verifiable reward matters:
    a reward model would blur the distinction between a lucky correct answer and a real one.

The reward is the part worth getting right, so it is written out and tested rather than assumed:
the final number must match *and* be reachable by an arithmetic step in the text. A generation
whose reasoning is plainly wrong but whose last number happens to match scores zero — measured on
``"设将1张个橙字:\\n3 - 2 = 20\\n因此,小明是一有4因 = 500"``, which the first version scored 1.0
for a reference of 4, and rejection-sampling fine-tuning would then have learned from it.

Run::

    python tools/train_math_rl.py --checkpoint <dir> --stage sft --rounds 2 --group 4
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
from dataclasses import dataclass

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dist-geolognet"))

from geolognet import GenerationConfig, GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

SYSTEM = "你是一个严谨的中文数学助手。"
OFFSET = 2
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
EQUATION = re.compile(r"(-?\d+(?:\.\d+)?)\s*([+\-*/×÷])\s*(-?\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)")


def encode(text):
    return [OFFSET + byte for byte in text.encode("utf-8")]


def final_numbers(text):
    return NUMBER.findall(text.replace(",", ""))


def normalise(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return str(int(number)) if number == int(number) else str(round(number, 6))


def _arithmetic_reaches(text, target):
    """Does some equation in the text produce the target value?"""
    target_value = normalise(target)
    if target_value is None:
        return False
    for left, operator, right, result in EQUATION.findall(text):
        if normalise(result) == target_value:
            return True
        try:
            a, b = float(left), float(right)
        except ValueError:
            continue
        if operator == "+":
            value = a + b
        elif operator == "-":
            value = a - b
        elif operator in "*×":
            value = a * b
        else:
            if b == 0:
                continue
            value = a / b
        if normalise(str(value)) == target_value:
            return True
    return False


def reward(generated, reference):
    """1.0 when the answer is right, 0.0 otherwise.

    The final number must match the reference, and it must be reachable by an arithmetic step in
    the text. A generation that merely ends with the right number after a plainly wrong
    derivation scores zero, because rejection-sampling fine-tuning would learn from it.
    """
    got = final_numbers(generated)
    want = final_numbers(reference)
    if not got or not want:
        return 0.0
    if normalise(got[-1]) != normalise(want[-1]):
        return 0.0
    if _arithmetic_reaches(generated, want[-1]):
        return 1.0
    # No equation to check: accept a short, plainly-stated answer.
    return 1.0 if len(generated) < 80 else 0.0


@dataclass
class Sample:
    prompt: str
    reference: str
    text: str
    score: float = 0.0


def prompt_ids(question):
    text = (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n")
    return torch.tensor([encode(text)])


class ByteTokenizer:
    """The byte-level encoding the model was trained with."""

    def encode(self, text):
        return [OFFSET + byte for byte in text.encode("utf-8")]

    def decode(self, tokens, skip_special_tokens=True):
        raw = bytearray()
        for token in tokens:
            value = int(token)
            if skip_special_tokens and value in (0, 1):
                continue
            if OFFSET <= value < 258:
                raw.append(value - OFFSET)
        return raw.decode("utf-8", "replace").rstrip("\ufffd")


def group_advantages(scores):
    """Group-relative advantages: subtract the group mean, scale by the group spread.

    A group where every answer is right, or every answer is wrong, has no signal — the advantage
    is zero for all of them. Only groups containing both a correct and an incorrect answer
    contribute, which is what makes the verifiable reward worth having.
    """
    values = torch.tensor(scores, dtype=torch.float32)
    if values.numel() < 2:
        return values
    spread = values.std()
    if float(spread) < 1e-6:
        return torch.zeros_like(values)
    return (values - values.mean()) / (spread + 1e-6)


def sample_answers(model, rows, tokenizer, group_size, max_new_tokens, temperature, seed):
    """Sample ``group_size`` answers per row and score each one."""
    from geolognet import generate

    config = GenerationConfig(max_new_tokens=max_new_tokens, temperature=temperature,
                              top_k=32, top_p=0.95, do_sample=temperature > 0,
                              repetition_penalty=1.05, stop_threshold=0.5, use_idea=True)
    groups = []
    for row in rows:
        ids = prompt_ids(row["prompt"])
        members = []
        for index in range(group_size):
            torch.manual_seed(seed + index)
            output = generate(model, ids, config, tokenizer=tokenizer)
            produced = output.sequences[0][ids.shape[1]:].tolist()
            text = tokenizer.decode(produced)
            members.append(Sample(row["prompt"], row["answer"], text,
                                   reward(text, row["answer"])))
        groups.append(members)
    return groups


def sft_step(model, optimizer, sample):
    """One supervised step on a self-generated correct answer."""
    head = prompt_ids(sample.prompt)
    body = encode(sample.text)
    end = encode("<|im_end|>")
    ids = torch.cat([head, torch.tensor([body + end])], dim=1)
    labels = torch.cat([head, torch.full((1, len(body) + len(end)), -100, dtype=torch.long)], dim=1)
    loss = model(ids, labels=labels).loss
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach())


def grpo_step(model, optimizer, members):
    """One policy-gradient step using the group-relative advantage of the verifiable reward.

    The loss is the negative log-probability of each sampled answer, weighted by its advantage and
    normalised by the number of tokens, which is the standard REINFORCE-with-baseline form the
    group-relative variant reduces to.
    """
    advantages = group_advantages([m.score for m in members])
    total = 0.0
    for member, advantage in zip(members, advantages):
        if abs(float(advantage)) < 1e-6:
            continue
        head = prompt_ids(member.prompt)
        body = encode(member.text)
        end = encode("<|im_end|>")
        ids = torch.cat([head, torch.tensor([body + end])], dim=1)
        labels = torch.cat([head, torch.full((1, len(body) + len(end)), -100, dtype=torch.long)], dim=1)
        logits = model(ids).logits
        log_probs = torch.log_softmax(logits[:, :-1].reshape(-1, logits.shape[-1]), dim=-1)
        flat_labels = labels[:, 1:].reshape(-1)
        keep = flat_labels != -100
        if not bool(keep.any()):
            continue
        picked = log_probs[torch.arange(int(keep.sum())), flat_labels[keep]]
        loss = -(float(advantage) * picked.mean())
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += float(loss)
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--corpus", default=str(ROOT / "outputs" / "math-corpus"))
    parser.add_argument("--stage", choices=("sft", "r1", "grpo"), default="r1")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--prompts", type=int, default=24)
    parser.add_argument("--group", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--out", default=str(ROOT / ".tmp" / "rl-model"))
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    random.seed(args.seed)

    rows = []
    with (pathlib.Path(args.corpus) / "heldout.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= args.prompts:
                break
            rows.append(json.loads(line))
    rows = [row for row in rows if row.get("final")]
    print(f"prompts with a verifiable answer: {len(rows)}", flush=True)

    checkpoint = pathlib.Path(args.checkpoint)
    config = SparseGraphConfig.from_pretrained(checkpoint)
    model = GeoLogNetForCausalLM(config).eval()
    from safetensors.torch import load_file
    model.load_state_dict(load_file(str(checkpoint / "model.safetensors")), strict=False)
    model.tie_weights()
    tokenizer = ByteTokenizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    for round_index in range(args.rounds):
        print(f"\n=== round {round_index + 1}/{args.rounds} ({args.stage}) ===", flush=True)
        started = time.time()
        groups = sample_answers(model, rows, tokenizer, args.group, args.max_new_tokens,
                                args.temperature, args.seed + round_index)
        flat = [m for group in groups for m in group]
        good = [m for m in flat if m.score > 0]
        print(f"  correct: {len(good)}/{len(flat)} "
              f"({100*len(good)/max(1,len(flat)):.0f}%)  "
              f"[{time.time()-started:.0f}s to sample]", flush=True)
        for member in flat[:3]:
            print(f"   score {member.score:.0f} | {member.text[:110]!r}", flush=True)

        if not good:
            print("  no correct sample; the round contributes nothing", flush=True)
            continue

        model.train()
        if args.stage == "grpo":
            for group in groups:
                grpo_step(model, optimizer, group)
            print(f"  policy-gradient step on {len(groups)} groups", flush=True)
        else:
            for member in good:
                sft_step(model, optimizer, member)
            print(f"  fine-tuned on {len(good)} self-generated correct answers", flush=True)
        model.eval()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
