"""Synthetic architecture/cost probes only; never fit or update model parameters."""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from geolognet import GeoLogNetForCausalLM, SparseGraphConfig
from geolognet.capability import TokenTraceIndex


@torch.inference_mode()
def measure_model(enabled):
    torch.manual_seed(19)
    config = SparseGraphConfig(capability_core=enabled, propagation_chunk=32, pool_size=128)
    model = GeoLogNetForCausalLM(config).eval()
    ids = torch.randint(2, config.vocab_size - 1, (1, 144),
                        generator=torch.Generator().manual_seed(21))
    rows = []
    for length in (32, 128):
        prefills, tokens = [], []
        for repeat in range(4):
            start = time.perf_counter()
            output = model.prefill(ids[:, :length], idea_index=2)
            elapsed = 1000 * (time.perf_counter() - start)
            if repeat:
                prefills.append(elapsed)
            for position in range(length, length + 16):
                start = time.perf_counter()
                output = model.decode_step(ids[:, position:position + 1], output.cache)
                if repeat:
                    tokens.append(1000 * (time.perf_counter() - start))
        extra_bytes = 0
        if output.cache.workspace is not None:
            work = output.cache.workspace
            tensors = [work.evidence, work.tokens, work.mask, work.projected_keys]
            tensors += [value for value in vars(work.state).values() if torch.is_tensor(value)]
            extra_bytes = sum(value.numel() * value.element_size() for value in tensors)
        rows.append({"prompt_tokens": length, "prefill_median_ms": statistics.median(prefills),
                     "decode_median_ms": statistics.median(tokens),
                     "decode_p95_ms": sorted(tokens)[int(.95 * len(tokens))],
                     "workspace_tensor_cache_bytes": extra_bytes})
    result = {"capability_core": enabled, "parameters": model.num_parameters(),
              "workspace_parameters": sum(p.numel() for p in model.workspace.parameters())
              if model.workspace is not None else 0, "measurements": rows}
    del model
    gc.collect()
    return result


def verify_small():
    torch.manual_seed(0)
    config = SparseGraphConfig(vocab_size=128, hidden_size=32, cluster_count=4,
        cluster_width=64, pool_size=16, max_position_embeddings=64, idea_rank=8,
        leaf_tokens=4, key_width=8, slow_state_stride=3)
    model = GeoLogNetForCausalLM(config).eval()
    ids = torch.randint(2, 127, (1, 12))
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    output = model(ids, labels=ids)
    output.loss.backward()  # connectivity only; no optimizer is created
    absent = [name for name, parameter in model.named_parameters() if parameter.grad is None]
    nonfinite = [name for name, parameter in model.named_parameters()
                 if parameter.grad is not None and not torch.isfinite(parameter.grad).all()]
    unchanged = all(torch.equal(initial[name], value) for name, value in model.named_parameters())
    with torch.inference_mode():
        baseline = model(ids).logits
        future_gap, prefix_gap = 0., 0.
        for target in (1, 5, 10):
            altered = ids.clone()
            altered[:, target] = (altered[:, target] + 7) % 125 + 2
            changed = model(altered).logits
            future_gap = max(future_gap, float((baseline[:, :target] - changed[:, :target]).abs().max()))
        for length in (2, 5, 8):
            short = model(ids[:, :length]).logits
            prefix_gap = max(prefix_gap, float((short - baseline[:, :length]).abs().max()))
        cached = model.prefill(ids[:, :2], idea_index=2)
        cache_gap = 0.
        for position in range(2, ids.shape[1]):
            cached = model.decode_step(ids[:, position:position + 1], cached.cache)
            full = model(ids[:, :position + 1], prompt_length=2, idea_index=2)
            cache_gap = max(cache_gap, float((cached.logits[:, -1] - full.logits[:, -1]).abs().max()))
    index = TokenTraceIndex(config, 1)
    for position in range(64):
        index.append([37 if position == 2 else 60 + position], [position % 255], [True], position)
    addresses = index.candidates([37], [255], 64)[0]
    result = {"no_optimizer_created": True, "parameters_unchanged_by_checks": unchanged,
        "dead_parameters": absent, "nonfinite_gradients": nonfinite,
        "future_edit_max_logit_gap": future_gap, "prefix_extension_max_logit_gap": prefix_gap,
        "cached_full_max_logit_gap": cache_gap,
        "copy_distribution_max_normalisation_error": float((baseline.exp().sum(-1) - 1).abs().max()),
        "distant_repeat_position_in_candidates": 2 in addresses,
        "distant_successor_position_in_candidates": 3 in addresses,
        "candidate_budget": config.exact_read_tokens, "candidates": addresses}
    result["passed"] = (unchanged and not absent and not nonfinite
        and max(future_gap, prefix_gap, cache_gap) < 1e-4
        and 2 in addresses and 3 in addresses)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    report = {"torch": torch.__version__, "threads": args.threads,
        "training_steps": 0, "verification": verify_small(),
        "cost": [measure_model(False), measure_model(True)],
        "note": "Random inputs and untrained models; no capability/quality score is measured."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["verification"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
