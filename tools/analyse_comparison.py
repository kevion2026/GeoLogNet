"""Analyse the architecture comparison: paired tests, compute parity and Pareto front.

A raw table of bits-per-byte invites the wrong conclusion, because the arms do not spend
the same compute. This script reports, for every comparison:

* the paired per-seed difference with a 95% confidence interval, since seeds share data and
  an unpaired interval would be too wide to decide anything;
* the compute each arm actually spent, so a win that only exists because it consumed more
  CPU time is visible rather than hidden;
* which arms are on the quality-versus-cost Pareto front, so the recommendation is a
  frontier point instead of a single number.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

T_CRITICAL = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571}


def paired(rows, scale, first, second):
    """Paired difference in bpb between two arms at one scale."""
    def pick(arm):
        return {row["seed"]: row for row in rows
                if row["scale"] == scale and row["arm"] == arm}

    a, b = pick(first), pick(second)
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    diffs = [a[s]["valid_bpb"] - b[s]["valid_bpb"] for s in seeds]
    count = len(diffs)
    mean = sum(diffs) / count
    if count > 1:
        variance = sum((d - mean) ** 2 for d in diffs) / (count - 1)
        error = math.sqrt(variance / count)
        critical = T_CRITICAL.get(count, 3.182)
    else:
        error, critical = float("inf"), 0.0
    low, high = mean - critical * error, mean + critical * error
    significant = (low > 0 or high < 0) if count > 1 else False
    return {"first": first, "second": second, "seeds": count,
            "mean_diff": round(mean, 5), "ci_low": round(low, 5),
            "ci_high": round(high, 5), "significant": significant,
            # Negative means the first arm has lower bpb, i.e. it is better.
            "better": first if mean < 0 else second,
            "per_seed": [round(d, 5) for d in diffs],
            "first_seconds": round(sum(a[s]["train_seconds"] for s in seeds) / count, 2),
            "second_seconds": round(sum(b[s]["train_seconds"] for s in seeds) / count, 2)}


def pareto(rows):
    """Arms that are not dominated in (bpb, parameters) and (bpb, train seconds)."""
    grouped = {}
    for row in rows:
        key = (row["scale"], row["arm"])
        grouped.setdefault(key, []).append(row)
    points = []
    for (scale, arm), group in grouped.items():
        points.append({"scale": scale, "arm": arm,
                       "bpb": sum(r["valid_bpb"] for r in group) / len(group),
                       "params": group[0]["params"],
                       "seconds": sum(r["train_seconds"] for r in group) / len(group)})

    def front(cost_key):
        keep = []
        for point in points:
            dominated = any(
                other["bpb"] <= point["bpb"] and other[cost_key] <= point[cost_key]
                and (other["bpb"] < point["bpb"] or other[cost_key] < point[cost_key])
                for other in points)
            if not dominated:
                keep.append({**point, "bpb": round(point["bpb"], 5),
                             cost_key: round(point[cost_key], 2)})
        return sorted(keep, key=lambda item: item["bpb"])

    return {"by_parameters": front("params"), "by_seconds": front("seconds")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    payload = json.loads(args.report.read_text(encoding="utf-8"))
    rows = payload["rows"]
    scales = sorted({row["scale"] for row in rows})
    arms = sorted({row["arm"] for row in rows})

    comparisons = []
    for scale in scales:
        geo = [arm for arm in arms if not arm.startswith("transformer")]
        for first in geo:
            for second in geo:
                if first >= second:
                    continue
                result = paired(rows, scale, first, second)
                if result:
                    comparisons.append({"scale": scale, **result})
            for second in arms:
                if second.startswith("transformer"):
                    result = paired(rows, scale, first, second)
                    if result:
                        comparisons.append({"scale": scale, **result})

    report = {"scales": scales, "arms": arms, "comparisons": comparisons,
              "pareto": pareto(rows),
              "summary": payload.get("summary", {})}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'scale':>6} {'comparison':>52} {'diff':>9} {'95% CI':>22} {'sig':>4}")
    for item in comparisons:
        name = f"{item['first']} vs {item['second']}"
        interval = f"[{item['ci_low']:+.4f},{item['ci_high']:+.4f}]"
        print(f"{item['scale']:>6} {name:>52} {item['mean_diff']:>+9.4f} {interval:>22} "
              f"{'yes' if item['significant'] else 'no':>4}")
    print()
    print("Pareto front by parameters:")
    for point in report["pareto"]["by_parameters"]:
        print(f"  x{point['scale']} {point['arm']:28s} bpb {point['bpb']:.5f}  "
              f"params {point['params']:>10,}")
    print("Pareto front by training seconds:")
    for point in report["pareto"]["by_seconds"]:
        print(f"  x{point['scale']} {point['arm']:28s} bpb {point['bpb']:.5f}  "
              f"{point['seconds']:6.1f}s")


if __name__ == "__main__":
    main()
