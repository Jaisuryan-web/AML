"""Benchmark the disk-backed blocker on a bounded training-data sample."""

import argparse
import csv
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from disk_blocker import DiskBackedBlocker


def benchmark(base_dir: Path, source_limit: int, s1_limit: int):
    if source_limit < 1 or s1_limit < 1:
        raise ValueError("sample limits must be positive")

    train_dir = base_dir / "dataset" / "train"
    source_paths = [
        train_dir / "train_source2.tsv",
        train_dir / "train_source3.tsv",
    ]
    index_seconds_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mlc-blocker-benchmark-") as temp_dir:
        blocker = DiskBackedBlocker(Path(temp_dir) / "sample.sqlite")
        blocker.build_from_tsv(
            source_paths,
            row_limit_per_source=source_limit,
        )
        index_seconds = time.perf_counter() - index_seconds_start

        indexed_ids = {
            row[0] for row in blocker.connection.execute("SELECT entity_id FROM records")
        }
        s1_rows = []
        with open(
            train_dir / "train_source1.tsv",
            "r",
            encoding="utf-8",
            newline="",
        ) as source_file:
            for row in csv.DictReader(source_file, delimiter="\t"):
                s1_rows.append(row)
                if len(s1_rows) >= s1_limit:
                    break

        sampled_s1_ids = {row["entity_id"] for row in s1_rows}
        ground_truth = {}
        with open(
            train_dir / "train_ground_truth.tsv",
            "r",
            encoding="utf-8",
            newline="",
        ) as ground_truth_file:
            for row in csv.DictReader(ground_truth_file, delimiter="\t"):
                s1_id = row["source1_entity_id"]
                if s1_id in sampled_s1_ids:
                    ground_truth[s1_id] = (
                        set(row["matched_entity_ids"].split(","))
                        if row.get("matched_entity_ids")
                        else set()
                    )
                if len(ground_truth) == len(sampled_s1_ids):
                    break

        candidate_counts = []
        eligible_matches = 0
        recovered_matches = 0
        query_start = time.perf_counter()
        for row in s1_rows:
            candidates = blocker.retrieve_candidates(row)
            candidate_counts.append(len(candidates))
            sample_truth = ground_truth.get(row["entity_id"], set()) & indexed_ids
            eligible_matches += len(sample_truth)
            recovered_matches += len(sample_truth & set(candidates))
        query_seconds = time.perf_counter() - query_start

        database_bytes = blocker.database_path.stat().st_size
        index_hash = blocker.index_hash
        blocker.close()

    counts = sorted(candidate_counts)
    recall = recovered_matches / eligible_matches if eligible_matches else None
    return {
        "source_records_indexed": source_limit * len(source_paths),
        "source1_records_queried": len(s1_rows),
        "index_seconds": round(index_seconds, 3),
        "query_seconds": round(query_seconds, 3),
        "query_records_per_second": (
            round(len(s1_rows) / query_seconds, 2) if query_seconds else None
        ),
        "candidate_count_mean": (
            round(statistics.mean(counts), 2) if counts else 0
        ),
        "candidate_count_median": statistics.median(counts) if counts else 0,
        "candidate_count_p95": (
            counts[min(len(counts) - 1, math.ceil(0.95 * len(counts)) - 1)]
            if counts
            else 0
        ),
        "candidate_count_p99": (
            counts[min(len(counts) - 1, math.ceil(0.99 * len(counts)) - 1)]
            if counts
            else 0
        ),
        "candidate_count_max": max(counts) if counts else 0,
        "zero_candidate_records": sum(count == 0 for count in counts),
        "eligible_ground_truth_matches_in_sampled_index": eligible_matches,
        "recovered_ground_truth_matches": recovered_matches,
        "conditional_candidate_recall": (
            round(recall, 6) if recall is not None else None
        ),
        "index_size_mb": round(database_bytes / (1024 * 1024), 2),
        "index_hash": index_hash,
        "recall_note": (
            "Conditional recall counts only ground-truth target IDs present in the "
            "sampled Source-2/3 index; this is not full-dataset recall."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="student_resource directory",
    )
    parser.add_argument("--source-limit", type=int, default=10000)
    parser.add_argument("--s1-limit", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.base_dir, args.source_limit, args.s1_limit), indent=2))


if __name__ == "__main__":
    main()
