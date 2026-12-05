"""Measure peak working set for one forward pass, isolated in a child process.

Windows has no ``resource`` module, so the peak is read from the kernel through
``GetProcessMemoryInfo``. Running each configuration in its own child process matters:
a peak is a high-water mark, so measuring several sizes in one process would report the
largest one for every later measurement.

Usage::  python -m tools.measure_peak --length 512 [--pool 1024] [--hidden 256]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def peak_working_set() -> int:
    """Peak resident bytes for this process.

    The prototypes are declared explicitly: without argtypes, a 64-bit handle is passed as
    a 32-bit int and the call fails silently, which is why an earlier version reported 0.
    """
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.argtypes = []
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                           wintypes.DWORD]
    handle = kernel32.GetCurrentProcess()
    ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    if not ok:
        raise OSError(f"GetProcessMemoryInfo failed: {ctypes.get_last_error()}")
    if counters.PeakWorkingSetSize <= 0:
        raise OSError("peak working set came back as zero")
    return int(counters.PeakWorkingSetSize)


def run_child(length: int, pool: int, hidden: int, experts: int, inner: int, threads: int,
              mode: str) -> dict:
    """Measure one configuration in a fresh interpreter and return its report."""
    code = f"""
import json, time, torch
from geolognet import SparseGraphConfig, GeoLogNetForCausalLM
torch.set_num_threads({threads})
cfg = SparseGraphConfig(vocab_size=1024, hidden_size={hidden}, pool_size={pool},
                        cluster_count={experts}, cluster_width={inner},
                        max_position_embeddings=max({length}, 64))
model = GeoLogNetForCausalLM(cfg).eval()
ids = torch.randint(2, 1024, (1, {length}))
mode = {mode!r}
started = time.perf_counter()
with torch.inference_mode():
    if mode == 'forward':
        model(ids)
    else:
        model.prefill(ids)
elapsed = time.perf_counter() - started
import tools.measure_peak as mp
print(json.dumps({{'seconds': elapsed, 'peak': mp.peak_working_set(),
                  'params': sum(p.numel() for p in model.parameters())}}))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=str(Path(__file__).resolve().parents[1]))
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lengths", default="128,256,512")
    parser.add_argument("--pool", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--inner", type=int, default=2816)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mode", default="forward", choices=("forward", "prefill"))
    args = parser.parse_args()

    rows = []
    for length in [int(piece) for piece in args.lengths.split(",")]:
        measured = run_child(length, args.pool, args.hidden, args.experts, args.inner,
                             args.threads, args.mode)
        rows.append({"length": length, "seconds": round(measured["seconds"], 3),
                     "peak_gib": round(measured["peak"] / 1024 ** 3, 3),
                     "params": measured["params"]})
        print(f"L={length:5d}  {measured['seconds']:6.2f}s  "
              f"peak {measured['peak'] / 1024 ** 3:.3f} GiB")

    report = {"config": {"pool": args.pool, "hidden": args.hidden, "experts": args.experts,
                         "inner": args.inner, "threads": args.threads, "mode": args.mode},
              "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
