#!/usr/bin/env python3
"""Repair an interrupted submission without inventing matches.

The portal requires exactly one row for every Source-1 test ID.  Long-running
inference jobs are commonly stopped before their writers have reached EOF; this
tool preserves every valid completed prediction and appends blank predictions for
the remaining Source-1 records.  It also creates/repairs ``candidate_pairs.tsv``
when supplied, keeping predictions a subset of candidates.

It deliberately does *not* make a quality claim: rows appended here are
singletons, so use it to make an otherwise finished/partially finished file
uploadable, not as a replacement for completed inference.
"""

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Set


MATCH_HEADER = ["source1_entity_id", "matched_entity_ids"]
CANDIDATE_HEADER = ["source1_entity_id", "candidate_entity_ids"]


def parse_ids(value: str) -> List[str]:
    """Split, de-duplicate, and retain only valid S2/S3 IDs in stable order."""
    result, seen = [], set()
    for entity_id in (value or "").split(","):
        entity_id = entity_id.strip()
        if entity_id and entity_id.startswith(("S2-", "S3-")) and entity_id not in seen:
            result.append(entity_id)
            seen.add(entity_id)
    return result


def read_partial(path: Path, expected_header: List[str]) -> Dict[str, List[str]]:
    """Read a results-style TSV, rejecting malformed headers/duplicate S1 rows."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != expected_header:
            raise ValueError(
                f"{path} must have exactly this TAB-separated header: "
                f"{expected_header}"
            )
        result = {}
        value_column = expected_header[1]
        for line_number, row in enumerate(reader, start=2):
            source_id = (row.get(expected_header[0]) or "").strip()
            if not source_id:
                raise ValueError(f"{path}:{line_number} has a blank Source-1 ID")
            if source_id in result:
                raise ValueError(f"{path}:{line_number} duplicates {source_id}")
            result[source_id] = parse_ids(row.get(value_column) or "")
    return result


def iter_source1_ids(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or "entity_id" not in reader.fieldnames:
            raise ValueError(f"{path} has no entity_id column")
        for line_number, row in enumerate(reader, start=2):
            source_id = (row.get("entity_id") or "").strip()
            if not source_id.startswith("S1-"):
                raise ValueError(f"{path}:{line_number} has invalid Source-1 ID {source_id!r}")
            yield source_id


def write_repaired(
    source1_path: Path,
    matching_input: Path,
    matching_output: Path,
    candidate_input: Path | None,
    candidate_output: Path | None,
) -> None:
    matches = read_partial(matching_input, MATCH_HEADER)
    candidates = read_partial(candidate_input, CANDIDATE_HEADER) if candidate_input else {}
    if candidate_output and not candidate_input:
        raise ValueError("--candidate-output requires --candidate-input")

    matching_output.parent.mkdir(parents=True, exist_ok=True)
    if candidate_output:
        candidate_output.parent.mkdir(parents=True, exist_ok=True)

    allowed_ids: Set[str] = set()
    total = preserved = missing = 0
    candidate_handle = None
    try:
        with matching_output.open("w", encoding="utf-8", newline="") as match_handle:
            match_writer = csv.writer(match_handle, delimiter="\t", lineterminator="\n")
            match_writer.writerow(MATCH_HEADER)
            if candidate_output:
                candidate_handle = candidate_output.open("w", encoding="utf-8", newline="")
                candidate_writer = csv.writer(candidate_handle, delimiter="\t", lineterminator="\n")
                candidate_writer.writerow(CANDIDATE_HEADER)
            else:
                candidate_writer = None

            for source_id in iter_source1_ids(source1_path):
                total += 1
                candidate_ids = candidates.get(source_id, [])
                candidate_set = set(candidate_ids)
                match_ids = matches.get(source_id, [])
                # Candidate data can be absent on an interrupted run.  Preserve a
                # completed prediction by adding it to this final candidate row.
                candidate_ids = candidate_ids + [x for x in match_ids if x not in candidate_set]
                match_writer.writerow([source_id, ",".join(match_ids)])
                if candidate_writer:
                    candidate_writer.writerow([source_id, ",".join(candidate_ids)])
                if source_id in matches:
                    preserved += 1
                else:
                    missing += 1
                allowed_ids.add(source_id)
    finally:
        if candidate_handle:
            candidate_handle.close()

    unknown_matches = set(matches) - allowed_ids
    unknown_candidates = set(candidates) - allowed_ids
    if unknown_matches or unknown_candidates:
        print(
            "Ignored rows not present in test_source1.tsv: "
            f"{len(unknown_matches)} matching, {len(unknown_candidates)} candidate"
        )
    print(f"Wrote {total:,} required Source-1 rows to {matching_output}")
    print(f"Preserved {preserved:,} existing prediction rows; appended {missing:,} blank rows.")
    if candidate_output:
        print(f"Wrote complete candidate rows to {candidate_output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-source1", type=Path, required=True)
    parser.add_argument("--matching-input", type=Path, required=True)
    parser.add_argument("--matching-output", type=Path, required=True)
    parser.add_argument("--candidate-input", type=Path)
    parser.add_argument("--candidate-output", type=Path)
    args = parser.parse_args()
    write_repaired(
        args.test_source1,
        args.matching_input,
        args.matching_output,
        args.candidate_input,
        args.candidate_output,
    )


if __name__ == "__main__":
    main()
