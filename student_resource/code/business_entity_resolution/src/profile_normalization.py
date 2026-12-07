#!/usr/bin/env python3
"""Compare repeated normalization with reuse of views on a bounded data sample."""

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path
from typing import Iterator, Tuple

import pandas as pd

from normalizer import normalizer


def iter_sample_records(
    data_dir: Path, limit: int, chunk_size: int
) -> Iterator[Tuple[object, object]]:
    """Read at most ``limit`` rows across S2 and S3 using bounded chunks."""
    per_source = (limit + 1) // 2
    remaining = limit
    for source_name in ("train_source2.tsv", "train_source3.tsv"):
        source_limit = min(per_source, remaining)
        if source_limit <= 0:
            break

        chunks = pd.read_csv(
            data_dir / source_name,
            sep="\t",
            usecols=["business_name", "business_address"],
            nrows=source_limit,
            chunksize=chunk_size,
        )
        for chunk in chunks:
            for name, address in chunk.itertuples(index=False, name=None):
                yield name, address
                remaining -= 1
            if remaining <= 0:
                break


def repeated_normalization(data_dir: Path, limit: int, chunk_size: int) -> int:
    """Reproduce the old index path's redundant normalization calls."""
    processed = 0
    for name, address in iter_sample_records(data_dir, limit, chunk_size):
        name_views = normalizer.normalize(name)
        address_views = normalizer.normalize(address)
        normalizer.get_rare_tokens(name, min_length=6)
        normalizer.get_rare_tokens(address, min_length=6)
        normalizer.get_sortable_tokens(name)
        processed += 1
    return processed


def reused_normalization(data_dir: Path, limit: int, chunk_size: int) -> int:
    """Normalize each field once and derive the other views from those results."""
    processed = 0
    for name, address in iter_sample_records(data_dir, limit, chunk_size):
        name_views = normalizer.normalize(name)
        address_views = normalizer.normalize(address)
        normalizer.get_rare_tokens_from_views(name_views, min_length=6)
        normalizer.get_rare_tokens_from_views(address_views, min_length=6)
        normalizer.get_sortable_tokens_from_views(name_views)
        processed += 1
    return processed


def peak_working_set_mb() -> float:
    """Return process peak RSS using only platform standard libraries."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        process = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / (1024 * 1024)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def run_profile(label: str, operation, data_dir: Path, limit: int, chunk_size: int):
    started = time.perf_counter()
    processed = operation(data_dir, limit, chunk_size)
    elapsed = time.perf_counter() - started

    print(f"\n{label}")
    print(f"  Records processed: {processed:,}")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Throughput: {processed / elapsed:.1f} records/s")
    return processed, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--chunk-size", type=int, default=5000)
    args = parser.parse_args()
    if args.limit <= 0 or args.chunk_size <= 0:
        parser.error("--limit and --chunk-size must be positive")

    project_root = Path(__file__).resolve().parents[3]
    data_dir = project_root / "dataset" / "train"
    print("Normalization profiling (training S2/S3, bounded chunk reads)")
    print(f"  Target records: {args.limit:,}")
    print(f"  Chunk size: {args.chunk_size:,}")

    old_count, old_elapsed = run_profile(
        "Repeated normalization (current pre-fix behavior)",
        repeated_normalization,
        data_dir,
        args.limit,
        args.chunk_size,
    )
    new_count, new_elapsed = run_profile(
        "View reuse (optimized behavior)",
        reused_normalization,
        data_dir,
        args.limit,
        args.chunk_size,
    )

    if old_count != new_count:
        raise RuntimeError(f"Profile passes processed different row counts: {old_count} vs {new_count}")

    print("\nComparison")
    print(f"  Repeated normalize() calls/record: 5")
    print(f"  Reused normalize() calls/record: 2")
    print(f"  Throughput speedup: {old_elapsed / new_elapsed:.2f}x")
    print(f"  Process peak working set across both passes: {peak_working_set_mb():.1f} MiB")


if __name__ == "__main__":
    main()
