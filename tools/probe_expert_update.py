"""Measure expert use with interventions and a paired, small-corpus training screen.

The local update norm is a signal-size metric, not a quality score. Report held-out
body CE, expert-disable interventions, routing permutations and costs alongside it.
The scale_only arm has the same initial update norm as gated_rms but retains the
legacy linear expert: it controls for calibrating amplitude without the nonlinear
expert or the learned token gate.
"""

import argparse
import gc
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from geolognet import GeoLogNetForCausalLM, NeuronClusters, SparseGraphConfig
from tools.compare_experts import batches, routing_stats


def scale_only(_module, inputs, output):
    """Fixed-amplitude linear control; uses the same FP32 RMS stabilisation."""
    hidden = inputs[0]
    update = (output[0] - hidden).float()
    magnitude = hidden.float().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    inverse = update.square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
    return hidden + (0.25 * magnitude * inverse * update).to(hidden.dtype), output[1], output[2]


def disabled(_module, inputs, output):
    """Intervene on the whole expert update without altering the surrounding model."""
    return inputs[0], output[1], output[2]


def body_ce(logits, ids):
    return F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                           ids[:, 1:].reshape(-1))


@torch.inference_mode()
def measure(model, blocks):
    model.eval()
    captured = []

    def observe(_module, inputs, output):
        hidden = inputs[0].float()
        ratio = (output[0].float() - hidden).norm(dim=-1) / hidden.norm(dim=-1).clamp_min(1e-8)
        captured.append(ratio.reshape(-1))

    handle = model.clusters.register_forward_hook(observe)
    try:
        reference = [model(block).logits for block in blocks]
    finally:
        handle.remove()
    samples = torch.cat(captured)
    result = {"local_update_ratio_mean": float(samples.mean()),
              "local_update_ratio_p05": float(samples.quantile(0.05)),
              "local_update_ratio_p95": float(samples.quantile(0.95))}
    count = sum(block[:, 1:].numel() for block in blocks)
    ce = sum(float(body_ce(logits, block)) * block[:, 1:].numel()
             for logits, block in zip(reference, blocks)) / count
    result["body_ce"] = ce
    result["bpb"] = ce / math.log(2)
    interventions = {"disabled": lambda: model.clusters.register_forward_hook(disabled)}
    if model.clusters.router is not None:
        interventions["permuted_routes"] = lambda: model.clusters.router.register_forward_hook(
            lambda _module, _inputs, scores: scores.roll(1, dims=-1))
    for label, create in interventions.items():
        handle = create()
        try:
            altered = [model(block).logits for block in blocks]
        finally:
            handle.remove()
        changed_ce, flips, kl, squared, elements = 0., 0, 0., 0., 0
        for original, changed, block in zip(reference, altered, blocks):
            original, changed = original[:, :-1].float(), changed[:, :-1].float()
            changed_ce += float(F.cross_entropy(changed.reshape(-1, changed.shape[-1]),
                                                block[:, 1:].reshape(-1))) * block[:, 1:].numel()
            flips += int((original.argmax(-1) != changed.argmax(-1)).sum())
            kl += float(F.kl_div(changed.log_softmax(-1), original.softmax(-1), reduction="sum"))
            squared += float((original - changed).square().sum())
            elements += original.numel()
        result[label] = {"ce_increase": changed_ce / count - ce,
                         "argmax_change_rate": flips / count,
                         "mean_token_kl": kl / count,
                         "logit_rms_change": math.sqrt(squared / elements)}
    if model.clusters.update_gate is not None:
        result["gate_bias"] = float(model.clusters.update_gate.bias)
        result["gate_weight_norm"] = float(model.clusters.update_gate.weight.norm())
    return result


@torch.inference_mode()
def decode_cost(model, ids):
    model.eval()
    elapsed = []
    for repeat in range(4):
        cached = model.prefill(ids[:, :8], idea_index=2)
        for position in range(8, 24):
            start = time.perf_counter()
            cached = model.decode_step(ids[:, position:position + 1], cached.cache)
            if repeat:
                elapsed.append((time.perf_counter() - start) * 1000)
    return {"median_ms": statistics.median(elapsed), "p95_ms": sorted(elapsed)[int(.95 * len(elapsed))]}


def corpus(path):
    raw = Path(path).read_bytes()
    payload = json.loads(raw)
    train = [row["text"] for row in payload["train"] if row.get("text")]
    valid = [row["text"] for row in payload["validation"] if row.get("text")]
    train_hashes = {hashlib.sha256(text.encode()).hexdigest() for text in train}
    valid = [text for text in valid if hashlib.sha256(text.encode()).hexdigest() not in train_hashes]
    if not train or not valid:
        raise ValueError("corpus needs nonempty document-disjoint train and validation splits")

    def encode(texts):
        return [2 + value for value in "\n\n".join(texts).encode("utf-8")]

    train_works = {row["work"] for row in payload["train"] if row.get("work")}
    valid_works = {row["work"] for row in payload["validation"] if row.get("work")}
    return encode(train), encode(valid), {"path": str(Path(path).resolve()),
            "sha256": hashlib.sha256(raw).hexdigest(), "train_documents": len(train),
            "validation_documents": len(valid), "exact_duplicate_validation_removed":
            len(payload["validation"]) - len(valid), "train_validation_work_overlap":
            len(train_works & valid_works)}


def signal_probe():
    """Reproduce the 0.74% local norm probe independently of language-model quality."""
    hidden = torch.randn(2, 32, 128, generator=torch.Generator().manual_seed(7))
    rows = []
    for mode in ("legacy", "gated_rms"):
        torch.manual_seed(0)
        config = SparseGraphConfig(hidden_size=128, cluster_width=512, expert_update=mode)
        cluster = NeuronClusters(config).eval()
        with torch.inference_mode():
            for scale in (0.1, 1., 10.):
                source = scale * hidden
                output = cluster(source)[0]
                rows.append({"mode": mode, "input_scale": scale,
                    "global_norm_ratio": float((output - source).norm() / source.norm()),
                    "active_experts": cluster.active,
                    "parameters": sum(parameter.numel() for parameter in cluster.parameters())})
    return {"hidden": 128, "inner": 512, "experts": 64, "seed": 0,
            "input_seed": 7, "definition": "norm(output-input)/norm(input)",
            "trained": False, "rows": rows}


def default_probe():
    rows = []
    common = None
    ids = torch.randint(2, 32767, (1, 24), generator=torch.Generator().manual_seed(7))
    for mode in ("legacy", "gated_rms"):
        torch.manual_seed(0)
        config = SparseGraphConfig(expert_update=mode, pool_size=64, propagation_chunk=8)
        model = GeoLogNetForCausalLM(config).eval()
        if common is None:
            common = {name: value.detach().clone() for name, value in model.state_dict().items()
                      if not name.startswith("clusters.")
                      or name.startswith(("clusters.norm.", "clusters.router."))}
        else:
            model.load_state_dict(common, strict=False)
        rows.append({"mode": mode, "parameters": model.num_parameters(),
                     "initial": measure(model, [ids]), "decode": decode_cost(model, ids)})
        del model
        gc.collect()
    return rows


def run_arm(mode, seed, train_ids, valid_blocks, args, common):
    torch.manual_seed(seed)
    config = SparseGraphConfig(vocab_size=258, hidden_size=64, cluster_count=8,
        cluster_width=256, cluster_active=2, pool_size=32, max_position_embeddings=128,
        leaf_tokens=8, key_width=8, idea_rank=8, propagation_chunk=16,
        expert_update="gated_rms" if mode == "gated_rms" else "legacy")
    model = GeoLogNetForCausalLM(config)
    # Keep every non-expert tensor and the initial routing inputs/weights identical.
    model.load_state_dict(common, strict=False)
    control = model.clusters.register_forward_hook(scale_only) if mode == "scale_only" else None
    initial = measure(model, valid_blocks[:2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    windows = list(batches(train_ids, args.batch_size, args.context,
                          args.steps * args.batch_size, torch.Generator().manual_seed(seed + 500)))
    model.train()
    start = time.perf_counter()
    total, last = 0., []
    for index, block in enumerate(windows):
        optimizer.zero_grad(set_to_none=True)
        output = model(block, labels=block)
        if not bool(torch.isfinite(output.loss)):
            raise RuntimeError(f"nonfinite loss in {mode} seed {seed} step {index}")
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        value = float(output.loss.detach())
        total += value
        last.append(value)
        if (index + 1) % 100 == 0:
            print(f"{mode} seed={seed} step={index + 1}/{args.steps} loss={value:.4f}", flush=True)
    seconds = time.perf_counter() - start
    final = measure(model, valid_blocks)
    result = {"mode": mode, "seed": seed, "steps": len(windows),
              "tokens": sum(block[:, 1:].numel() for block in windows),
              "parameters": model.num_parameters(), "train_seconds": seconds,
              "mean_train_loss": total / len(windows),
              "last_50_train_loss": statistics.mean(last[-50:]),
              "initial": initial, "final": final,
              "routing": routing_stats(model, valid_blocks[0]),
              "decode": decode_cost(model, valid_blocks[0][:1])}
    # The scale-only control is an experimental hook, not a supported checkpoint mode.
    if mode != "scale_only":
        directory = args.output.parent / "checkpoints" / f"{mode}-seed{seed}"
        model.save_pretrained(directory)
        result["checkpoint"] = str(directory.resolve())
    if control is not None:
        control.remove()
    return result


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["mode"], []).append(row)
    summary = {}
    for mode, group in grouped.items():
        summary[mode] = {"seeds": len(group),
            "mean_bpb": statistics.mean(row["final"]["bpb"] for row in group),
            "mean_update_ratio": statistics.mean(row["final"]["local_update_ratio_mean"] for row in group),
            "mean_disabled_ce_increase": statistics.mean(row["final"]["disabled"]["ce_increase"] for row in group),
            "mean_permuted_ce_increase": statistics.mean(row["final"]["permuted_routes"]["ce_increase"] for row in group),
            "mean_train_seconds": statistics.mean(row["train_seconds"] for row in group),
            "mean_decode_median_ms": statistics.mean(row["decode"]["median_ms"] for row in group)}
    paired = {}
    by_seed = {(row["mode"], row["seed"]): row for row in rows}
    for reference in ("legacy", "scale_only"):
        deltas = [row["final"]["bpb"] - by_seed[(reference, row["seed"])]["final"]["bpb"]
                  for row in rows if row["mode"] == "gated_rms"
                  and (reference, row["seed"]) in by_seed]
        if deltas:
            # t critical value for n=3; omit CI until all three paired runs exist.
            error = 4.303 * statistics.stdev(deltas) / math.sqrt(3) if len(deltas) == 3 else None
            mean = statistics.mean(deltas)
            paired[reference] = {"deltas_bpb": deltas, "mean_delta_bpb": mean,
                                 "ci95": [mean - error, mean + error] if error is not None else None}
    return {"arms": summary, "gated_minus_reference": paired}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--modes", default="legacy,scale_only,gated_rms")
    parser.add_argument("--context", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--eval-windows", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--default-probe", action="store_true")
    args = parser.parse_args()
    if args.steps < 1 or args.context < 24 or args.context >= 128:
        raise ValueError("steps must be positive and context must be in [24, 127]")
    seeds = [int(value) for value in args.seeds.split(",")]
    modes = args.modes.split(",")
    if any(mode not in {"legacy", "scale_only", "gated_rms"} for mode in modes):
        raise ValueError("unknown experiment mode")
    torch.set_num_threads(args.threads)
    train_ids, valid_ids, source = corpus(args.corpus)
    valid_blocks = list(batches(valid_ids, args.batch_size, args.context, args.eval_windows,
                               torch.Generator().manual_seed(1001)))
    report = {"protocol": {"corpus": source, "steps": args.steps,
        "context": args.context, "batch_size": args.batch_size,
        "eval_windows": args.eval_windows, "seeds": seeds, "modes": modes,
        "learning_rate": args.learning_rate, "threads": args.threads,
        "torch": torch.__version__, "cuda": torch.cuda.is_available(),
        "common_weights": "all non-expert tensors plus expert norm and router",
        "note": "Small byte-LM screen; not an open-writing quality evaluation."},
        "signal_probe": signal_probe(),
        "default_geometry": default_probe() if args.default_probe else [], "rows": [], "partial": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        torch.manual_seed(seed)
        baseline = GeoLogNetForCausalLM(SparseGraphConfig(vocab_size=258, hidden_size=64,
            cluster_count=8, cluster_width=256, pool_size=32, max_position_embeddings=128,
            leaf_tokens=8, key_width=8, idea_rank=8, propagation_chunk=16, expert_update="legacy"))
        common = {name: value.detach().clone() for name, value in baseline.state_dict().items()
                  if not name.startswith("clusters.") or name.startswith(("clusters.norm.", "clusters.router."))}
        del baseline
        for mode in modes:
            row = run_arm(mode, seed, train_ids, valid_blocks, args, common)
            report["rows"].append(row)
            report["summary"] = summarize(report["rows"])
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"DONE {mode} seed={seed} bpb={row['final']['bpb']:.5f} "
                  f"update={100 * row['final']['local_update_ratio_mean']:.2f}% "
                  f"disable_ce=+{row['final']['disabled']['ce_increase']:.5f}", flush=True)
    report["partial"] = False
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
