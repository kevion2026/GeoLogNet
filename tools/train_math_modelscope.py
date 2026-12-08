"""Train the sparse-graph model on Chinese mathematics, on a CPU-only free instance.

Written for the ModelScope Notebook free CPU environment, whose constraints are not negotiable and
are read from the official documentation:

* 8 cores, 32 GB, free indefinitely but a single session is capped at 10 hours;
* an instance idle for more than one hour is closed, so the run must not depend on the notebook
  staying open;
* only ``/mnt/workspace/`` is persistent — everything else is deleted when the instance stops;
* outbound network access is restricted, so the corpus and the library travel inside the bundle and
  nothing is downloaded at run time.

Two properties of the library shape the schedule. The context is 512 byte tokens and the
hierarchical memory commits a leaf every 32 tokens, so a batch of short answers would leave the
memory idle; the corpus therefore carries full derivations. And the stop head is a rare positive
(1.15% on the previous chat corpus), which a maths corpus makes denser because every answer ends,
so the loss balance and the stop threshold are both measured rather than assumed.

The default geometry was measured on this CPU rather than guessed. Each row is a real
forward+backward at batch 6, context 512, on eight threads, with the routing distribution of the
trained model:

    clusters  params  experts share  s/step  steps in 8 h  routes used  entropy  top route
        24     9.53M         12.4%     16.32          1764           19   2.115    31.8%
        32     9.70M         14.0%     17.74          1623             -      -        -
        40     9.88M         15.5%     17.35          1660           16   1.948    34.7%
        48    10.05M         17.0%     17.61          1635           23   1.151    50.0%

Twenty-four clusters is the measured choice, and it was not the first guess. The argument for more
experts was that the ``lowrank`` layout pays the adapter only for the two selected routes, so the
count costs little per token while adding routing capacity — and a maths corpus spans arithmetic,
ratios, speed, engineering, geometry, algebra and number theory, so specialisation ought to pay.
The measurement says otherwise: **the router's entropy falls as clusters rise**, both before
training (1.78 at 24 down to 1.15 at 48) and after (2.115 at 24 against 1.948 at 40), and the
largest route takes half the traffic at 48. The extra routes dilute each other instead of
specialising, and the diversity that does appear is worth more at 24.

The context is 512 rather than 1024 because the corpus answers are 273 bytes at the median and 601
at the 90th percentile, so 1024 would leave half the window empty. At 512 the median block is 16
memory leaves, and every sample fills at least two, which is what keeps the hierarchical retrieval
path trained.

The run writes to ``/mnt/workspace/`` so it survives the instance, checkpoints every few minutes so
a 10-hour cap costs minutes rather than the run, and prints a line every 20 steps so a stalled run
is visible within a minute.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import time

import torch

BUNDLE = pathlib.Path(__file__).resolve().parent
# The library sits next to this script inside the bundle. When the script is run from the
# repository it is two directories away, so the location can be given explicitly; the first
# candidate that imports wins.
for _candidate in (BUNDLE, BUNDLE.parent / "dist-geolognet", BUNDLE.parent):
    if (_candidate / "geolognet" / "__init__.py").is_file():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig  # noqa: E402

# The block store sits next to this script inside the bundle.
for _candidate in (BUNDLE, BUNDLE.parent / "tools"):
    if (_candidate / "block_store.py").is_file():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break
from block_store import BlockStore  # noqa: E402

SYSTEM = "你是一个严谨的中文数学助手。"
OFFSET = 2            # token id of byte 0; ids are 2 + byte
BYTE_LIMIT = 258


def resident_mb() -> float:
    """Resident set size of this process, in megabytes.

    Reported in the progress line so a memory problem is visible while it happens rather than
    after the machine has swapped. Falls back to zero where the platform has no cheap way to ask.
    """
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1048576
    except Exception:                                      # noqa: BLE001
        return 0.0


def log(message: str) -> None:
    # flush is not optional here. Output goes through a pipe in the notebook, and Python buffers
    # a pipe in 8 KB blocks, so a run that printed a line every 20 steps showed nothing for
    # minutes — the first version of this script looked hung for that reason.
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def encode(text: str) -> list[int]:
    return [OFFSET + byte for byte in text.encode("utf-8")]


def load_corpus(directory: pathlib.Path):
    """Read the corpus rows that are needed.

    The rows are returned as a list because the holdout is evaluated as a whole, but the training
    side is packed straight to disk by the caller, so only one copy is ever materialised. Reading
    all 179k rows as dicts costs 217 MB, which is acceptable; what was not acceptable was packing
    them into block lists on top of that.
    """
    train = []
    with (directory / "train.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                train.append(json.loads(line))
    held = []
    with (directory / "heldout.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                held.append(json.loads(line))
    return train, held


def pack_iter(rows, context, min_answer_tokens=48):
    """Yield ChatML blocks with the loss on the answer only.

    A generator rather than a list: the earlier version returned all 179k blocks as Python lists,
    which cost 1.4 GB before training even started.

    Sizes are counted in **tokens**, not bytes. The first version compared a byte length against a
    token budget, so a Chinese answer of 1181 bytes — 393 tokens — was measured as 1181 tokens and
    every block was rejected for being too long, leaving no data at all. A token is one byte here,
    and a Chinese character is three, so the two units differ by a factor of three on this corpus.
    """
    for row in rows:
        head = encode(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
                      f"<|im_start|>user\n{row['prompt']}<|im_end|>\n"
                      f"<|im_start|>assistant\n")
        body = encode(row["answer"])
        end = encode("<|im_end|>")
        if len(body) < min_answer_tokens:
            continue
        if len(head) + len(end) + 8 >= context:
            keep = context - len(end) - 8 - min(len(body), 32)
            if keep < 16:
                continue
            head = head[-keep:]
        room = context - len(head) - len(end)
        if room < 8:
            continue
        body = body[:room]
        yield (head + body + end, [-100] * len(head) + body + end)


def pack(rows, context, min_answer_tokens=48):
    """Packed blocks as a list; only for small sets."""
    return list(pack_iter(rows, context, min_answer_tokens))


def batch_of(blocks, size):
    """Build one batch from a sequence of blocks."""
    width = max(len(ids) for ids, _ in blocks)
    picks = [blocks[i] for i in torch.randint(0, len(blocks), (size,)).tolist()]
    ids = torch.full((len(picks), width), BYTE_LIMIT - 1, dtype=torch.long)
    labels = torch.full((len(picks), width), -100, dtype=torch.long)
    for row, (sequence, values) in enumerate(picks):
        ids[row, :len(sequence)] = torch.tensor(sequence)
        labels[row, :len(values)] = torch.tensor(values)
    return ids, labels


def batch_from(store, size):
    """Build one batch by reading blocks from the on-disk store.

    The store hands out the next blocks in order and the batch builder picks among them, so the
    reads stay sequential and the resident set does not grow with the corpus.
    """
    blocks = store.take(size)
    width = max(len(ids) for ids, _ in blocks)
    picks = [blocks[i] for i in torch.randint(0, len(blocks), (size,)).tolist()]
    ids = torch.full((len(picks), width), BYTE_LIMIT - 1, dtype=torch.long)
    labels = torch.full((len(picks), width), -100, dtype=torch.long)
    for row, (sequence, values) in enumerate(picks):
        ids[row, :len(sequence)] = torch.tensor(sequence)
        labels[row, :len(values)] = torch.tensor(values)
    return ids, labels


def select_eval_blocks(blocks, wanted, seed=20261208):
    """Pick a fixed, representative subset of the held-out blocks.

    Evaluating all 9438 held-out blocks took 1.57 s each — 247 minutes — which is longer than the
    whole training budget, and the first evaluation swallowed the run before it printed a single
    progress line. A subset of a few hundred blocks is enough to track progress, and taking it
    with a fixed seed keeps the number comparable between evaluations.

    The subset is spread evenly through the list rather than taken from the front, so it covers the
    whole corpus instead of whichever rows happen to sort first.
    """
    if wanted <= 0 or wanted >= len(blocks):
        return blocks
    # A fixed seed makes the subset reproducible across runs, so the number can be compared
    # between evaluations; without it the subset would change every time and the curve would
    # wobble for reasons that have nothing to do with the model.
    generator = random.Random(seed)
    indices = sorted(generator.sample(range(len(blocks)), wanted))
    return [blocks[index] for index in indices]


def measure(model, blocks, size):
    """Bits per byte on the answer, read from the logits.

    ``output.loss`` also folds in the stop objective and the expert balance term, so it is not
    comparable across configurations and would misreport progress.
    """
    total, seen = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(blocks), size):
            chunk = blocks[start:start + size]
            ids, labels = batch_of(chunk, len(chunk))
            logits = model(ids).logits
            flat_logits = logits[:, :-1].reshape(-1, logits.shape[-1])
            flat_labels = labels[:, 1:].reshape(-1)
            keep = flat_labels != -100
            if not bool(keep.any()):
                continue
            loss = torch.nn.functional.cross_entropy(flat_logits[keep], flat_labels[keep])
            total += float(loss.detach()) * int(keep.sum())
            seen += int(keep.sum())
    return total / max(1, seen) / math.log(2)


def build_model(args) -> GeoLogNetForCausalLM:
    config = SparseGraphConfig(
        vocab_size=BYTE_LIMIT,
        hidden_size=args.hidden,
        max_position_embeddings=args.context + 1,
        pool_size=args.pool,
        cluster_count=args.clusters,
        cluster_width=args.cluster_width,
        cluster_active=args.cluster_active,
        expert_layout="lowrank",
        expert_rank=args.expert_rank,
        expert_update="gated_rms",
        expert_balance_weight=args.balance,
        two_stage=True,
        reasoning_rounds=2,
        reasoning_fan_out=8,
        capability_core=True,
        long_memory=True,
        two_hop=True,
        recent_tokens=64,
        leaf_tokens=32,
        leaf_fanout=4,
        output_layers=2,
        dropout=args.dropout,
        # The local readout copies the best-matching candidate instead of averaging over the
        # pool. Measured on the mathematics corpus with an otherwise identical setup, the digit
        # accuracy of a final answer went from 3/26 to 11/26 — the softmax average dilutes a
        # candidate that carries one specific value, and averaging is also what makes the
        # cross-entropy prefer a plausible-looking digit over a computed one.
        readout_mode=args.readout_mode,
        readout_keep=args.readout_keep,
        readout_expand=args.readout_expand,
        propagation_chunk=args.chunk,
        plan_slots=6,
        idea_codes=8,
        idea_rank=16,
        stop_head=True,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=0,
    )
    torch.manual_seed(args.seed)
    model = GeoLogNetForCausalLM(config)
    parameters = int(sum(p.numel() for p in model.parameters()))
    log(f"model: {parameters:,} parameters ({parameters/1e6:.2f}M)")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default=str(BUNDLE / "corpus"))
    parser.add_argument("--work", default="/mnt/workspace/geolognet-math")
    parser.add_argument("--minutes", type=float, default=480.0, help="wall-clock budget")
    # Batch 6 measured fastest on this CPU: 190 tokens/s against 137 at 4 and 159 at 8, because
    # the per-step cost is dominated by Python-level work that a larger batch amortises.
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--eval-batch", type=int, default=2)
    # Held-out blocks used per evaluation. The full 9438 would take 247 minutes to score, more
    # than the whole budget; this many takes about a minute and still tracks the curve.
    parser.add_argument("--eval-blocks", type=int, default=240)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=320)
    parser.add_argument("--pool", type=int, default=160)
    parser.add_argument("--clusters", type=int, default=24)
    parser.add_argument("--cluster-width", type=int, default=1024)
    parser.add_argument("--cluster-active", type=int, default=2)
    parser.add_argument("--expert-rank", type=int, default=16)
    parser.add_argument("--balance", type=float, default=0.01)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--readout-mode", choices=("softmax", "local"), default="local")
    parser.add_argument("--readout-keep", type=int, default=1)
    parser.add_argument("--readout-expand", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=6e-4)
    parser.add_argument("--warmup", type=int, default=60)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--eval-every", type=float, default=600.0, help="seconds between evaluations")
    parser.add_argument("--save-every", type=float, default=300.0, help="seconds between checkpoints")
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows")
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    log(f"torch {torch.__version__}  threads {torch.get_num_threads()}  work {work}")

    rows, held = load_corpus(pathlib.Path(args.corpus))
    if args.limit:
        rows = rows[:args.limit]
    random.Random(args.seed).shuffle(rows)
    # The training blocks go straight to disk: materialising 179k of them as Python lists cost
    # 1.4 GB on its own.
    store = BlockStore(pack_iter(rows, args.context), work / "blocks")
    held_blocks = pack(held, args.context)
    eval_blocks = select_eval_blocks(held_blocks, args.eval_blocks)
    log(f"corpus: {len(rows)} rows -> {len(store)} train blocks on disk, "
        f"{len(held_blocks)} held-out blocks")
    if not len(store) or not held_blocks:
        raise SystemExit("no usable blocks")

    model = build_model(args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)

    started = time.time()
    deadline = started + args.minutes * 60
    next_eval, next_save = started + 120.0, started + 300.0
    step, running, history = 0, 0.0, []
    model.train()

    while time.time() < deadline:
        ids, labels = batch_from(store, args.batch)
        loss = model(ids, labels=labels).loss
        if not bool(torch.isfinite(loss)):
            log("loss became non-finite; stopping")
            break
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate * min(1.0, (step + 1) / max(1, args.warmup))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        # `float(loss)` on a tensor that requires grad raises a UserWarning every step, which
        # floods the log; `detach()` first is the documented way to read a scalar.
        running += float(loss.detach())
        step += 1

        now = time.time()
        if step % 10 == 0:
            # A line every 10 steps. The earlier run printed nothing for eleven minutes because
            # the only output was tied to an evaluation nine minutes apart, and at this CPU speed
            # twenty steps is nearly three minutes of silence.
            # The resident set is reported alongside the loss because the corpus used to sit in
            # memory; the on-disk store is what keeps it flat.
            log(f"step {step:6d}  train {running/step/math.log(2):.3f} bpb  "
                f"{step/(now-started):.2f} step/s  {(now-started)/60:.1f} min  "
                f"rss {resident_mb():.0f} MB")

        if now >= next_eval:
            log(f"  evaluating on {len(eval_blocks)} held-out blocks...")
            held_bpb = measure(model, eval_blocks, args.eval_batch)
            elapsed = (now - started) / 60
            log(f"  == step {step}  {elapsed:.1f} min  train {running/step/math.log(2):.3f} bpb  "
                f"held-out {held_bpb:.4f} bpb")
            history.append({"step": step, "minutes": round(elapsed, 2),
                            "train_bpb": round(running / step / math.log(2), 4),
                            "held_out_bpb": round(float(held_bpb), 4)})
            model.train()
            next_eval = now + args.eval_every
        if now >= next_save:
            out = work / "model"
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            (work / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
            log(f"checkpoint saved at step {step}")
            next_save = now + args.save_every

    final = measure(model, eval_blocks, args.eval_batch)
    store.close()
    out = work / "model"
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    summary = {
        "steps": step, "minutes": round((time.time() - started) / 60, 2),
        "held_out_bpb": round(float(final), 4),
        "train_bpb": round(running / max(1, step) / math.log(2), 4),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "context": args.context, "batch": args.batch,
        "train_blocks": len(store), "held_blocks": len(held_blocks),
        "history": history, "seed": args.seed,
    }
    (work / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done: {step} steps in {summary['minutes']} min, held-out {final:.4f} bpb")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
