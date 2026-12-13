"""Measure the quality problems in the current dialogue corpus.

The existing filter checks length, hanzi count and character diversity. It does not look at the
things that make a *response* worth training on: whether the answer actually refers to the
question, whether it is boilerplate, whether it is degenerate text (repetition, single character
runs, placeholder markers), or whether it mixes unrelated domains.

This script counts those problems so the filter that follows can be justified by measurements
rather than taste. It reads only; it changes nothing.
"""

from __future__ import annotations

import json
import os
import re
import statistics
from collections import Counter
from pathlib import Path

# Generated corpora are not distributed with the repo; `GEOLOGNET_DATA` points at the folder that holds
# them, defaulting to the `outputs/` directory beside a checkout (the layout the published measurements
# were produced in). Set the variable on a plain clone.
DATA = Path(os.environ.get("GEOLOGNET_DATA", Path(__file__).resolve().parents[2] / "outputs"))
TRAIN = DATA / "dialogue" / "full" / "train.jsonl"

# Answers that carry no information for the question.
BOILERPLATE_PREFIX = ("当然", "以下是", "这是一个", "很高兴", "作为", "可以的", "没问题", "首先")
GENERIC_ANSWER = {
    "是的。", "不是。", "好的。", "不知道。", "谢谢。", "不客气。", "嗯。", "对。", "错。",
    "可以。", "我明白了。", "好的，谢谢。", "没问题。",
}
# Placeholders that survived cleaning.
PLACEHOLDER = re.compile(r"(?i)\b(todo|tbd|xxx|placeholder|lorem|ipsum|待填|占位)\b|待补充|暂无")
# A single character repeated, or the same short phrase over and over.
REPEAT_RUN = re.compile(r"(.)\1{5,}")
# Code and markup that do not belong in prose answers.
CODE_MARK = re.compile(r"```|\bdef \w+\(|\bclass \w+:|^\s{4,}\S|\bimport \w+|</?\w+>")


def main():
    total = 0
    counts = Counter()
    answer_bytes = []
    prompt_bytes = []
    question_marks = 0
    ascii_only = 0
    for line in TRAIN.open(encoding="utf-8"):
        row = json.loads(line)
        answer, prompt = row["answer"], row["prompt"]
        total += 1
        answer_bytes.append(len(answer.encode("utf-8")))
        prompt_bytes.append(len(prompt.encode("utf-8")))

        if answer.startswith(BOILERPLATE_PREFIX):
            counts["boilerplate_prefix"] += 1
        if answer.strip() in GENERIC_ANSWER:
            counts["generic_answer"] += 1
        if PLACEHOLDER.search(answer):
            counts["placeholder"] += 1
        if REPEAT_RUN.search(answer):
            counts["repeat_run"] += 1
        if CODE_MARK.search(answer):
            counts["code_markup"] += 1
        if "?" in answer or "？" in answer:
            question_marks += 1
        hanzi = sum(1 for c in answer if "\u4e00" <= c <= "\u9fff")
        if hanzi == 0:
            ascii_only += 1
        # An answer that asks its own question instead of answering.
        if answer.rstrip().endswith(("?", "？")):
            counts["ends_with_question"] += 1
        # Very short answers relative to the question carry little signal.
        if len(answer.encode("utf-8")) < 40:
            counts["very_short"] += 1

    print(f"rows                     {total}")
    for name, value in counts.most_common():
        print(f"  {name:<22} {value:6d}  {100*value/total:5.1f}%")
    print(f"  {'answers with no hanzi':<22} {ascii_only:6d}  {100*ascii_only/total:5.1f}%")
    print(f"  {'ends with a question':<22} {question_marks:6d}  {100*question_marks/total:5.1f}%")
    print(f"answer bytes median      {statistics.median(answer_bytes):.0f}")
    print(f"prompt bytes median      {statistics.median(prompt_bytes):.0f}")
    print(f"answer bytes > 256       {sum(1 for b in answer_bytes if b > 256)}"
          f"  {100*sum(1 for b in answer_bytes if b > 256)/total:.1f}%")
    print(f"prompt bytes > 256       {sum(1 for b in prompt_bytes if b > 256)}"
          f"  {100*sum(1 for b in prompt_bytes if b > 256)/total:.1f}%")


if __name__ == "__main__":
    main()
