"""Compare expert layouts on held-out bits-per-byte under matched conditions.

The question this answers is narrow and checkable: at the *same* activated compute, does a
shared trunk with per-expert low-rank adapters beat a plain shared dense layer, and does it
come close to independent experts for far fewer parameters?

Protocol, fixed across arms so the comparison is fair:

* identical tokenizer, identical tokenised corpus, identical sample order and seeds;
* identical activated width (the shared trunk is ``cluster_width`` for every arm, so the
  per-token wide-matrix multiply is the same work);
* equal training tokens and steps, equal learning rate, equal batch size;
* bits-per-byte on a held-out slice the arms never train on.

Reported per arm: total parameters, expert parameters, model size, train loss, held-out
bits-per-byte, expert usage, dead-expert share and routing concentration.

This is a small-scale screening run. Its numbers support a relative ordering among these
arms at this scale; they are not a claim about a trained model's general ability.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from tools.baseline_transformer import TransformerForCausalLM, match_parameters

HAN = re.compile(r"[\u3400-\u9fff]")
WORD = re.compile(r"[A-Za-z]+")


def load_text(paths, limit_chars=None):
    """Concatenate the given text sources into one stream.

    A source is either a plain ``.txt`` file or a JSON corpus with ``train``/``validation``
    splits whose rows carry a ``text`` field. Reading a JSON file as raw bytes would feed
    the arms markup instead of prose, so the extraction is explicit.
    """
    pieces = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = []
            for split in ("train", "validation"):
                rows.extend(payload.get(split) or [])
            pieces.extend(str(row.get("text", "")) for row in rows if row.get("text"))
        else:
            pieces.append(path.read_text(encoding="utf-8", errors="ignore"))
        if limit_chars and sum(len(piece) for piece in pieces) >= limit_chars:
            break
    text = "\n".join(pieces)
    return text[:limit_chars] if limit_chars else text


def byte_length(text):
    return len(text.encode("utf-8"))


def tokenise(text, vocabulary, length):
    """Deterministic byte-level tokenisation into an id stream.

    A byte-level map keeps every arm on identical input and makes bits-per-byte exact: the
    loss is per token, and each token covers exactly one UTF-8 byte.
    """
    data = text.encode("utf-8")
    ids = [2 + (value % max(1, vocabulary - 2)) for value in data]
    return ids[:length] if length else ids


def batches(ids, batch_size, context, count, generator):
    """Draw fixed-length windows in a reproducible order.

    A trailing partial batch is yielded at its real size rather than dropped. Previously the
    tail was skipped, so asking for fewer windows than ``batch_size`` produced no batches and
    the reported bits-per-byte silently came back as zero. Duplicating the last window to
    pad would bias the score, so the short batch is kept as it is.
    """
    if len(ids) <= context + 1:
        raise ValueError(f"corpus is too short for context {context}: {len(ids)} ids")
    count = max(1, count)
    spans = []
    for _ in range(count):
        start = int(torch.randint(0, len(ids) - context - 1, (1,), generator=generator))
        spans.append(ids[start:start + context + 1])
    for offset in range(0, count, batch_size):
        block = spans[offset:offset + batch_size]
        yield torch.tensor(block, dtype=torch.long)


def evaluate(model, ids, batch_size, context, count, seed):
    """Mean cross-entropy in bits per byte."""
    generator = torch.Generator().manual_seed(seed)
    total, seen = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for block in batches(ids, batch_size, context, count, generator):
            output = model(block, labels=block)
            tokens = block[:, 1:].numel()
            total += float(output.loss) * tokens
            seen += tokens
    model.train()
    return total / max(1, seen) / math.log(2)


def routing_stats(model):
    """Expert usage, dead share and concentration, measured on a probe batch."""
    clusters = model.clusters
    if clusters.layout == "shared" or not clusters.count:
        return {"usage": None, "dead_share": None, "concentration": None}
    probe = torch.randint(2, model.config.vocab_size - 1, (8, 64))
    counts = torch.zeros(clusters.count)
    with torch.inference_mode():
        normal = clusters.norm(model.embedding(probe))
        chosen = clusters.router(normal).softmax(-1).topk(clusters.active, dim=-1)
        for index in chosen.indices.reshape(-1).tolist():
            counts[index] += 1
    share = counts / counts.sum()
    dead = float((counts == 0).float().mean())
    # Normalised entropy: 1.0 means perfectly uniform routing, 0 means one route only.
    entropy = float(-(share.clamp_min(1e-12).log() * share).sum() / math.log(clusters.count))
    return {"usage": [round(float(v), 4) for v in share.tolist()],
            "dead_share": round(dead, 4), "concentration": round(entropy, 4)}


def train_arm(text_train, text_valid, vocabulary, config, args, seed):
    """Train one layout and report its quality and cost."""
    torch.manual_seed(seed)
    model = GeoLogNetForCausalLM(config)
    return _run_arm(model, text_train, text_valid, vocabulary, args, seed,
                    label=config.expert_layout,
                    extra={"expert_rank": config.expert_rank,
                           "hidden": config.hidden_size,
                           "inner": config.cluster_width,
                           "routing": routing_stats(model)})


def train_transformer(text_train, text_valid, vocabulary, target_params, args, seed,
                      time_budget=None):
    """Train a parameter-matched Transformer under the same protocol.

    ``time_budget`` runs until that many wall-clock seconds have elapsed instead of for a
    fixed step count, which is what makes the equal-cost comparison possible.
    """
    torch.manual_seed(seed)
    config = match_parameters(target_params, vocabulary,
                              max_position_embeddings=max(128, args.context + 1))
    model = TransformerForCausalLM(config)
    return _run_arm(model, text_train, text_valid, vocabulary, args, seed,
                    label="transformer",
                    extra={"hidden": config.hidden_size, "layers": config.layers,
                           "heads": config.heads, "routing": None},
                    time_budget=time_budget)


def _run_arm(model, text_train, text_valid, vocabulary, args, seed, *, label, extra,
             time_budget=None):
    """Shared training and evaluation loop so both families see identical data."""
    train_ids = tokenise(text_train, vocabulary, args.tokens)
    valid_ids = tokenise(text_valid, vocabulary, args.valid_tokens)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    generator = torch.Generator().manual_seed(seed)
    model.train()
    running, steps = 0.0, 0
    started = time.perf_counter()
    # Draw windows lazily so a time budget can run as many steps as it needs: the
    # generator keeps advancing, so continuing past ``batches`` sees fresh offsets rather
    # than replaying the first epoch.
    windows = batches(train_ids, args.batch_size, args.context, args.batches * 8, generator)
    while True:
        try:
            block = next(windows)
        except StopIteration:
            windows = batches(train_ids, args.batch_size, args.context, args.batches * 8,
                              generator)
            continue
        output = model(block, labels=block)
        optimizer.zero_grad(set_to_none=True)
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(output.loss)
        steps += 1
        if time_budget is None:
            if steps >= args.batches:
                break
        elif time.perf_counter() - started >= time_budget:
            break
    elapsed = time.perf_counter() - started
    # Record training and evaluation separately. Reporting only the training loop made the
    # arms look ~10x cheaper than they are, because evaluation re-runs the model over a
    # fresh window set and dominated the wall clock.
    evaluate_started = time.perf_counter()
    valid_bpb = evaluate(model, valid_ids, args.batch_size, args.context,
                         args.eval_batches, seed + 1)
    evaluate_seconds = time.perf_counter() - evaluate_started

    total = sum(p.numel() for p in model.parameters())
    result = {
        "arm": label,
        "steps": steps,
        "train_loss": round(running / max(1, steps), 4),
        "valid_bpb": round(valid_bpb, 5),
        "params": total,
        "model_mib": round(total * 4 / 1024 ** 2, 1),
        "train_seconds": round(elapsed, 2),
        "eval_seconds": round(evaluate_seconds, 2),
    }
    result.update(extra)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--valid-chars", type=int, default=60_000)
    parser.add_argument("--vocabulary", type=int, default=256)
    parser.add_argument("--tokens", type=int, default=20_000)
    parser.add_argument("--valid-tokens", type=int, default=4_000)
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=120)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--inner", type=int, default=512)
    parser.add_argument("--experts", type=int, default=8)
    parser.add_argument("--active", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--layouts", default="independent,shared,lowrank")
    # Architecture families: the GeoLogNet layouts by name, plus "transformer" for the
    # parameter-matched baseline. Sizes scale the GeoLogNet geometry; the transformer is
    # matched to each resulting parameter count rather than to the same width.
    parser.add_argument("--scales", default="1.0",
                        help="Comma separated multipliers on hidden/inner/expert count")
    parser.add_argument("--equal-time", action="store_true",
                        help="Also train the transformer for the same wall clock as each arm")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    text = load_text(args.corpus)
    if len(text) < args.train_chars + args.valid_chars:
        raise SystemExit(f"corpus too small: {len(text)} chars available")
    text_train = text[:args.train_chars]
    text_valid = text[args.train_chars:args.train_chars + args.valid_chars]
    print(f"train {len(text_train)} chars / {byte_length(text_train)} bytes, "
          f"valid {len(text_valid)} chars")

    seeds = [int(piece) for piece in args.seeds.split(",")]
    scales = [float(piece) for piece in args.scales.split(",")]
    rows = []
    for scale in scales:
        hidden = max(16, int(round(args.hidden * scale / 16) * 16))
        inner = max(32, int(round(args.inner * scale / 32) * 32))
        experts = max(2, int(round(args.experts * scale)))

        def geo_config(layout):
            return SparseGraphConfig(
                vocab_size=args.vocabulary, hidden_size=hidden, pool_size=64,
                cluster_count=experts, cluster_width=inner,
                cluster_active=min(args.active, experts),
                max_position_embeddings=max(128, args.context + 1),
                expert_layout=layout, expert_rank=args.rank,
                propagation_chunk=32, leaf_tokens=16, key_width=32, two_hop=False)

        # Match the Transformer to each GeoLogNet arm it is compared against, not to one
        # fixed target: matching a 362K arm to an 842K budget would make the comparison a
        # comparison of sizes rather than of architectures.
        targets = {layout: sum(p.numel() for p in GeoLogNetForCausalLM(geo_config(layout)).parameters())
                   for layout in args.layouts.split(",") if layout != "transformer"}

        for layout in args.layouts.split(","):
            for seed in seeds:
                if layout == "transformer":
                    for reference, target in targets.items():
                        result = train_transformer(text_train, text_valid, args.vocabulary,
                                                   target, args, seed)
                        result["matched_to"] = reference
                        result["arm"] = f"transformer~{reference}"
                        result["seed"] = seed
                        result["scale"] = scale
                        rows.append(result)
                        print(f"  x{scale:<5} {result['arm']:26s} seed {seed}  "
                              f"bpb {result['valid_bpb']:.5f}  params {result['params']:>10,}  "
                              f"{result['train_seconds']:6.1f}s")
                    continue
                result = train_arm(text_train, text_valid, args.vocabulary,
                                   geo_config(layout), args, seed)
                result["seed"] = seed
                result["scale"] = scale
                rows.append(result)
                print(f"  x{scale:<5} {layout:12s} seed {seed}  bpb {result['valid_bpb']:.5f}  "
                      f"params {result['params']:>10,}  "
                      f"train {result['train_seconds']:5.1f}s eval {result['eval_seconds']:5.1f}s",
                      flush=True)
                # Flush partial results so a long run can be inspected, or resumed, without
                # waiting for every arm to finish.
                partial = {"protocol": _protocol(args, text_train, text_valid),
                           "rows": rows, "summary": summarize(rows), "partial": True}
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(partial, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

        # Equal-wall-clock pass. GeoLogNet's sparse propagation is several times more
        # expensive per step than attention at the same parameter count, so a fixed-step
        # comparison hands it more compute. These arms give the Transformer the same wall
        # clock instead, which is the honest "same training budget" reading.
        if args.equal_time and "transformer" in args.layouts.split(","):
            for reference, target in targets.items():
                reference_rows = [row for row in rows
                                  if row["scale"] == scale and row["arm"] == reference]
                if not reference_rows:
                    continue
                budget = sum(row["train_seconds"] for row in reference_rows) / len(reference_rows)
                for seed in seeds:
                    result = train_transformer(text_train, text_valid, args.vocabulary,
                                               target, args, seed, time_budget=budget)
                    result["matched_to"] = reference
                    result["arm"] = f"transformer~{reference}@equal-time"
                    result["seed"] = seed
                    result["scale"] = scale
                    rows.append(result)
                    print(f"  x{scale:<5} {result['arm']:34s} seed {seed}  "
                          f"bpb {result['valid_bpb']:.5f}  steps {result['steps']:>4}  "
                          f"{result['train_seconds']:6.1f}s")

    summary = summarize(rows)
    report = {"protocol": _protocol(args, text_train, text_valid),
              "rows": rows, "summary": summary, "partial": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, data in summary.items():
        print(f"{key:28s} bpb {data['bpb_mean']:.5f}  params {data['params']:>10,}")


def summarize(rows):
    """Per (scale, arm) mean and spread across seeds."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scale"], row["arm"]), []).append(row)
    summary = {}
    for (scale, arm), group in grouped.items():
        bpbs = [row["valid_bpb"] for row in group]
        summary[f"{scale}x/{arm}"] = {
            "scale": scale, "arm": arm, "seeds": len(group),
            "bpb_mean": round(sum(bpbs) / len(bpbs), 5),
            "bpb_min": round(min(bpbs), 5), "bpb_max": round(max(bpbs), 5),
            "params": group[0]["params"], "model_mib": group[0]["model_mib"],
            "train_seconds_mean": round(sum(r["train_seconds"] for r in group) / len(group), 2),
            "eval_seconds_mean": round(sum(r["eval_seconds"] for r in group) / len(group), 2),
        }
    return summary


def _protocol(args, text_train, text_valid):
    """The fixed conditions, recorded with every result file."""
    return {"train_chars": len(text_train), "valid_chars": len(text_valid),
            "context": args.context, "batch_size": args.batch_size,
            "batches": args.batches, "learning_rate": args.learning_rate,
            "vocabulary": args.vocabulary,
            "seeds": [int(piece) for piece in args.seeds.split(",")],
            "scales": [float(piece) for piece in args.scales.split(",")],
            "threads": args.threads}


if __name__ == "__main__":
    main()
