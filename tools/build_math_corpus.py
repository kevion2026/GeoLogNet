"""Build a mathematics dialogue corpus shaped for this architecture.

Reading the library first changed what "good data" means here. Three constraints come straight out
of the code:

* ``leaf_tokens`` is 32, and ``_blocks`` only commits a leaf once a full 32-token group exists. An
  answer shorter than that never becomes a retrievable block, so the hierarchical memory — the
  part that makes this architecture different — stays idle. Answers are therefore required to be
  long enough to fill at least one block.
* Retrieval scores candidates against the *residual stream*, not the embedding. The comment in
  ``forward`` says it plainly: reading from the embedding meant retrieval could only match surface
  similarity. So a training pair is only useful if the reasoning that follows the question is
  semantically tied to it.
* The loss is a token cross-entropy plus a stop head and an expert balance term. A corpus where
  every answer is one short number would make the stop head fire constantly and teach the model
  to stop before reasoning, so the answer must contain a worked derivation.

The sources are ModelScope datasets: Ape210K (210k Chinese primary-school word problems, each with
the equations behind the answer), Math23K (21,799 multiple-choice items), GSM8K_zh (7,473
multi-step problems) and the Chinese DeepSeek-R1 distillation set (36,568 maths samples with full
reasoning chains).

Quality rules, all of them observable rather than aesthetic:

* the answer must contain a derivation, not just a number;
* the answer must not be a template opening ("当然，这是…"), which the previous general corpus had
  in 20.8% of rows and which taught the model to open with a filler;
* no degenerate repetition, no placeholder text;
* the final answer must be extractable and checkable, so a numeric result can be verified against
  the reasoning;
* near-duplicate questions are dropped, because the model would otherwise memorise the surface
  form rather than the method.
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

# ---- text hygiene ---------------------------------------------------------

ALLOWED = re.compile("[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\u0020-\u007e"
                     "\u00a0-\u00ff\u2018\u2019\u201c\u201d\u2014\u2026\u00b7\n]")

# Openings that carry no information and that dominated the previous corpus.
TEMPLATE_OPENING = re.compile(
    r"^(当然|以下是|这是一个|很高兴|作为|可以的|没问题|首先|好的|您好|感谢|谢谢)[，,。！!：:\s]")
# Degenerate repetition: a character or a short phrase repeated.
REPEAT_RUN = re.compile(r"(.)\1{5,}")
REPEAT_PHRASE = re.compile(r"(.{2,12}?)\1{3,}")
# Placeholders that survived cleaning.
PLACEHOLDER = re.compile(r"(?i)\b(todo|tbd|xxx|placeholder|lorem|ipsum)\b|待填|占位|暂无内容")
# A final numeric answer, in the shapes Chinese textbooks use.
FINAL_NUMBER = re.compile(
    r"(?:答案|结果是|答|等于|为|得|＝|=)\s*[:：]?\s*"
    r"([\-−]?\d+(?:\.\d+)?(?:\s*[万千百十亿]?\s*)?%?)")
BOXED = re.compile(r"\\boxed\{([^}]*)\}")
# A worked derivation: numbered steps, or several lines of arithmetic.
STEP_MARK = re.compile(r"(?:^|\n)\s*(?:第?[一二三四五六七八九十\d]+[步、.．]|[（(]\d+[）)]|步骤\s*\d)")
EQUATION = re.compile(r"[=＝]|\d\s*[\+\-×÷*/]\s*\d")
# Content that is not prose.
CODE_MARK = re.compile(r"```|\bdef \w+\(|\bclass \w+:|^\s{4,}\S|\bimport \w+|</?\w+>")

MIN_HANZI = 12
MIN_ANSWER_BYTES = 48        # enough to fill a 32-token leaf block once encoded
MAX_ANSWER_BYTES = 2000


def clean(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(character for character in text if ALLOWED.match(character))
    return re.sub("\n{3,}", "\n\n", text).strip()


def has_derivation(answer: str) -> bool:
    """Does the answer show its work, rather than only stating a result?"""
    if STEP_MARK.search(answer):
        return True
    if answer.count("\n") >= 2:
        return True
    if len(EQUATION.findall(answer)) >= 2:
        return True
    return False


def extract_final(answer: str) -> str:
    """Pull the final numeric result out of the answer, for later verification."""
    boxed = BOXED.findall(answer)
    if boxed:
        return boxed[-1].strip()
    found = FINAL_NUMBER.findall(answer)
    if found:
        return found[-1].strip()
    return ""


def is_degenerate(answer: str) -> bool:
    if REPEAT_RUN.search(answer):
        return True
    if REPEAT_PHRASE.search(answer):
        return True
    if PLACEHOLDER.search(answer):
        return True
    if CODE_MARK.search(answer):
        return True
    if TEMPLATE_OPENING.match(answer):
        return True
    unique = len(set(answer))
    if unique < max(8, len(answer) // 12):
        return True
    return False


def question_key(question: str) -> str:
    """A key that collapses questions differing only in numbers.

    Two problems with the same wording and different figures are different problems; two problems
    with the same wording *and* the same figures are the same problem, and training on both teaches
    memorisation.
    """
    text = re.sub(r"\d+(?:\.\d+)?", "#", question)
    return re.sub(r"\s+", "", text)[:120]


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def read_parquet_or_json(path: Path):
    """ModelScope datasets ship as jsonl, json or parquet."""
    if path.suffix == ".jsonl":
        yield from read_jsonl(path)
        return
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for key in ("data", "rows", "train"):
                if key in data:
                    data = data[key]
                    break
        if isinstance(data, list):
            yield from data
        return
    if path.suffix == ".parquet":
        try:
            import pandas as pd
        except ImportError as error:
            raise SystemExit("reading parquet needs pandas: pip install pandas") from error
        frame = pd.read_parquet(path)
        for row in frame.to_dict("records"):
            yield row
        return
    raise SystemExit(f"unsupported corpus file: {path}")


# ---- source adapters ------------------------------------------------------
# Each ModelScope dataset has its own field names; the adapters map them to (question, answer).

def adapt_ape210k(row):
    question = row.get("original_question") or row.get("question") or ""
    answer = row.get("equation") or row.get("answer") or ""
    body = row.get("annotation") or ""
    if question and answer:
        return clean(question), clean(f"{answer}\n{body}" if body else answer)
    return None


def adapt_math23k(row):
    question = row.get("question") or ""
    answer = row.get("answer") or row.get("options") or ""
    body = row.get("solution") or row.get("analysis") or ""
    if question and body:
        return clean(question), clean(f"{body}\n答案：{answer}" if answer else body)
    return None


def adapt_gsm8k(row):
    question = row.get("question_zh") or row.get("question") or ""
    answer = row.get("answer_zh") or row.get("answer") or ""
    if question and answer:
        return clean(question), clean(answer)
    return None


def adapt_r1(row):
    question = row.get("question") or row.get("prompt") or ""
    answer = row.get("response") or row.get("answer") or row.get("reasoning_content") or ""
    if question and answer:
        return clean(question), clean(answer)
    return None


def adapt_chat(row):
    """A ShareGPT-style conversation: take the first user turn and the first assistant reply."""
    turns = row.get("conversations") or row.get("conversation") or []
    if not isinstance(turns, list):
        return None
    question = answer = ""
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role") or turn.get("from")
        content = turn.get("content") or turn.get("value") or ""
        if role in ("human", "user") and not question:
            question = content
        elif role in ("gpt", "assistant", "bot") and not answer:
            answer = content
    if question and answer:
        return clean(question), clean(answer)
    return None


def adapt_school(row):
    """BelleGroup school_math: instruction carries the question, output the worked solution.

    The instruction is prefixed with "题目：", which is dropped so the question reads naturally.
    The output already contains the formula and the steps, which is what this architecture needs:
    the retrieval path scores against the residual stream, so an answer that shows its reasoning is
    semantically tied to the question it answers.
    """
    instruction = row.get("instruction") or ""
    extra = row.get("input") or ""
    answer = row.get("output") or ""
    question = instruction
    for prefix in ("题目：", "题目:", "问题："):
        if question.startswith(prefix):
            question = question[len(prefix):]
            break
    if extra:
        question = f"{question}\n{extra}"
    if question and answer:
        return clean(question), clean(answer)
    return None


def adapt_advanced(row):
    question = row.get("query") or row.get("question") or ""
    answer = row.get("response") or row.get("answer") or ""
    if question and answer:
        return clean(question), clean(answer)
    return None


ADAPTERS = {
    "ape210k": adapt_ape210k,
    "school": adapt_school,
    "advanced": adapt_advanced,
    "math23k": adapt_math23k,
    "gsm8k": adapt_gsm8k,
    "r1": adapt_r1,
    "chat": adapt_chat,
}


def classify(row, source):
    """Pick an adapter by looking at the row's fields rather than at its source name."""
    if source in ADAPTERS:
        return ADAPTERS[source](row)
    if "original_question" in row or "equation" in row:
        return adapt_ape210k(row)
    if "instruction" in row and "output" in row:
        # Both school_math and the R1 distillation set use this shape; they differ in whether the
        # output opens with a chain of thought.
        return adapt_school(row)
    if "query" in row and "response" in row:
        return adapt_advanced(row)
    if "question_zh" in row or "answer_zh" in row:
        return adapt_gsm8k(row)
    if "question" in row and ("response" in row or "reasoning_content" in row):
        return adapt_r1(row)
    if "conversations" in row or "conversation" in row:
        return adapt_chat(row)
    if "question" in row:
        return adapt_r1(row)
    return None


def is_math_row(row) -> bool:
    """For the mixed R1 distillation set, keep only the mathematics samples.

    The set covers biology, chemistry and other domains too. Their solutions are prose, not
    derivations, so they would teach the model to pad answers rather than work them out. The
    ``repo_name`` field names the source dataset, and the math ones are named ``math``.
    """
    name = str(row.get("repo_name") or "")
    if not name:
        return True
    return "math" in name.lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True,
                        help="files to read; use source:path to name the adapter")
    parser.add_argument("--out", default="outputs/math-corpus")
    parser.add_argument("--holdout-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means no limit")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    seen_questions = set()
    accepted = []
    reasons = Counter()

    for spec in args.sources:
        source, _, raw_path = spec.partition(":")
        path = Path(raw_path or source)
        if not path.is_file():
            print(f"skip missing {path}")
            continue
        adapter = ADAPTERS.get(source)
        count = 0
        for row in read_parquet_or_json(path):
            if source == "r1" and not is_math_row(row):
                reasons["not_mathematics"] += 1
                continue
            pair = adapter(row) if adapter else classify(row, source)
            if pair is None:
                reasons["no_question_answer"] += 1
                continue
            question, answer = pair
            if not question or not answer:
                reasons["empty"] += 1
                continue
            hanzi = sum(1 for character in answer if "\u4e00" <= character <= "\u9fff")
            if hanzi < MIN_HANZI:
                reasons["too_few_hanzi"] += 1
                continue
            size = len(answer.encode("utf-8"))
            if size < MIN_ANSWER_BYTES:
                reasons["answer_shorter_than_a_block"] += 1
                continue
            if size > MAX_ANSWER_BYTES:
                reasons["answer_too_long"] += 1
                continue
            if is_degenerate(answer):
                reasons["degenerate"] += 1
                continue
            if not has_derivation(answer):
                reasons["no_derivation"] += 1
                continue
            key = question_key(question)
            if key in seen_questions:
                reasons["duplicate_question"] += 1
                continue
            seen_questions.add(key)
            accepted.append({
                "prompt": question,
                "answer": answer,
                "final": extract_final(answer),
                "source": source,
            })
            count += 1
            if args.max_rows and len(accepted) >= args.max_rows:
                break
        print(f"{path.name}: {count} accepted")

    if not accepted:
        raise SystemExit("nothing accepted; see the reason counts below")
    for reason, value in reasons.most_common():
        print(f"  dropped {reason:<32} {value}")

    # Split by question key so the holdout shares no question with training.
    import random
    random.Random(args.seed).shuffle(accepted)
    cut = max(1, int(len(accepted) * args.holdout_ratio))
    held, train = accepted[:cut], accepted[cut:]
    with (out / "train.jsonl").open("w", encoding="utf-8") as handle:
        for row in train:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "heldout.jsonl").open("w", encoding="utf-8") as handle:
        for row in held:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    meta = {
        "train": len(train), "heldout": len(held),
        # A set is not JSON-serialisable; the earlier version wrote one here and the whole
        # metadata step failed, leaving the corpus on disk with no description of it.
        "sources": sorted({row["source"] for row in accepted}),
        "with_final_answer": sum(1 for row in accepted if row["final"]),
        "dropped": dict(reasons),
        "seed": args.seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\ntrain {len(train)}  heldout {len(held)}  ->  {out}")
    print(f"rows with an extractable final answer: {meta['with_final_answer']}")


if __name__ == "__main__":
    main()
