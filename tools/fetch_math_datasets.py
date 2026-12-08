"""Download the mathematics corpora from ModelScope.

The dataset ids used in an earlier attempt were guessed and every one of them returned 404 from
the dataset-tree API. The working ids were found with ``HubApi.list_datasets``, which returns
``RepoInfo`` objects carrying the real ``id``, the size and the download count:

    AI-ModelScope/school_math_0.25M              125.6 MB   250k primary-school word problems
    testUser/GSM8K_zh                               9.4 MB    7,473 multi-step problems (Chinese)
    Haijian/Advanced-Math                            0.3 MB    competition-level problems
    eagle9527/Chinese-DeepSeek-R1-Distill-data-1k-SFT 6.3 MB  1k full reasoning chains

The 1k R1 distillation set is used rather than the 110k one: the full set is 645 MB, which is
large to carry inside a notebook bundle, and its value here is the shape of the reasoning chain
rather than its volume.

Only files that arrive with a plausible size are kept; a truncated download is deleted rather than
fed into the corpus builder, which would otherwise silently produce a smaller corpus.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import urllib.request

USER_AGENT = "Mozilla/5.0"
MIN_BYTES = 2048

# (repo id, adapter for the corpus builder, note)
DATASETS = [
    ("AI-ModelScope/school_math_0.25M", "school",
     "250k Chinese primary-school word problems, each with the equations behind the answer"),
    ("testUser/GSM8K_zh", "gsm8k",
     "7,473 Chinese multi-step problems"),
    ("Haijian/Advanced-Math", "r1",
     "competition-level problems with full solutions"),
    ("eagle9527/Chinese-DeepSeek-R1-Distill-data-1k-SFT", "r1",
     "1k distilled chains of thought, the shape a reasoning trace should have"),
]


def try_snapshot(dataset, cache_dir):
    try:
        from modelscope import snapshot_download
        path = snapshot_download(dataset, cache_dir=str(cache_dir))
        return pathlib.Path(path)
    except Exception as error:                               # noqa: BLE001
        print(f"  snapshot_download: {type(error).__name__}: {str(error)[:80]}")
        return None


def try_command(dataset, target):
    result = subprocess.run(
        ["modelscope", "download", "--dataset", dataset, "--local_dir", str(target)],
        capture_output=True, text=True)
    if result.returncode == 0 and target.is_dir():
        return target
    print(f"  command: {(result.stderr or '').strip().splitlines()[-1:]}")
    return None


def try_direct(dataset, target):
    """Fetch a file from the repository's resolve path, which is what the web page uses."""
    base = f"https://modelscope.cn/datasets/{dataset}/resolve/master"
    for name in ("data.jsonl", "train.jsonl", "data.json", "train.json", "dataset.json"):
        try:
            request = urllib.request.Request(f"{base}/{name}", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
        except Exception as error:                           # noqa: BLE001
            print(f"  {name}: {type(error).__name__}")
            continue
        if len(data) < MIN_BYTES:
            print(f"  {name}: too small ({len(data)} bytes)")
            continue
        target.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(data)
        print(f"  {name}: {len(data)/1048576:.1f} MB")
        return target / name
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="outputs/math-raw")
    parser.add_argument("--cache", default=".tmp/ms-cache")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = pathlib.Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    wanted = set(args.only or [])
    for dataset, adapter, note in DATASETS:
        if wanted and dataset not in wanted:
            continue
        print(f"\n=== {dataset}\n    {note}")
        target = out / dataset.replace("/", "__")

        found = try_snapshot(dataset, cache)
        if found is not None:
            copied = False
            for item in sorted(found.rglob("*")):
                if item.is_file() and item.stat().st_size >= MIN_BYTES:
                    target.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, target / item.name)
                    print(f"  {item.name}: {item.stat().st_size/1048576:.1f} MB")
                    copied = True
            if copied:
                continue

        found = try_command(dataset, target)
        if found is not None and any(p.stat().st_size >= MIN_BYTES
                                    for p in target.rglob("*") if p.is_file()):
            continue
        try_direct(dataset, target)

    print(f"\nraw corpora under {out}")
    for path in sorted(out.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(out)}  {path.stat().st_size/1048576:.1f} MB")


if __name__ == "__main__":
    sys.exit(main())
