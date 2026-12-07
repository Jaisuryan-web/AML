#!/usr/bin/env python3
"""Build and persist a reusable blocker index for one dataset split."""
import argparse
from pathlib import Path
import pandas as pd

from compact_blocker import CompactMultiPassBlocker


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--max-bucket-size", type=int, default=5000)
    args = parser.parse_args()
    data_dir = args.base / "dataset" / args.split
    index_path = args.base / "code" / "business_entity_resolution" / f"blocker_{args.split}.pkl"
    if index_path.exists():
        print(f"Reusing existing saved index: {index_path}")
        return
    print(f"Loading {args.split} Source-2 and Source-3 records...")
    s2 = pd.read_csv(data_dir / f"{args.split}_source2.tsv", sep="\t", dtype=str, keep_default_na=False)
    s3 = pd.read_csv(data_dir / f"{args.split}_source3.tsv", sep="\t", dtype=str, keep_default_na=False)
    blocker = CompactMultiPassBlocker(max_bucket_size=args.max_bucket_size)
    blocker.build_indexes(s2, s3)
    print(f"Saving completed index to {index_path}...")
    blocker.save_index(index_path)
    print("Index saved successfully. It can now be reused without renormalizing candidates.")


if __name__ == "__main__":
    main()
