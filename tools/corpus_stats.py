"""Quantify the dialogue corpus's contribution to the model's limited output quality.

Read-only statistics: how often answers begin with a stock phrase, how much is truncated by the
256-byte context, and how heterogeneous the content is. These are observable facts about the data,
separate from the 6.2M-parameter capacity limit.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from pathlib import Path

# The corpora are generated, not distributed. `GEOLOGNET_DATA` names the folder that holds them; the
# default is the `outputs/` directory sitting beside a checkout of this repository, which is the layout
# the measurements under `docs/measurements/` were produced in. On a plain clone, set the variable.
DATA = Path(os.environ.get("GEOLOGNET_DATA", Path(__file__).resolve().parents[2] / "outputs"))
TRAIN = DATA / "dialogue" / "full" / "train.jsonl"

OPENERS = ("当然", "以下是", "这是一个", "很高兴", "作为", "可以的", "没问题", "可以的", "首先")


def main():
    n = dangran = template = long256 = code = 0
    answer_bytes, prompt_bytes = [], []
    for line in TRAIN.open(encoding="utf-8"):
        row = json.loads(line)
        answer, prompt = row["answer"], row["prompt"]
        n += 1
        if answer.startswith("当然"):
            dangran += 1
        if answer.startswith(OPENERS):
            template += 1
        size = len(answer.encode("utf-8"))
        answer_bytes.append(size)
        if size > 256:
            long256 += 1
        if "```" in answer or "def " in answer or "import " in answer:
            code += 1
        prompt_bytes.append(len(prompt.encode("utf-8")))

    print(f"rows                 {n}")
    print(f"starts with 当然      {100 * dangran / n:.1f}%")
    print(f"stock opening        {100 * template / n:.1f}%")
    print(f"answer bytes median  {statistics.median(answer_bytes)}")
    print(f"answer > 256 bytes   {100 * long256 / n:.1f}%  (truncated by the context window)")
    print(f"contains code        {100 * code / n:.1f}%  (mixed domains)")
    print(f"prompt bytes median  {statistics.median(prompt_bytes)}")


if __name__ == "__main__":
    main()
