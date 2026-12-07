#!/usr/bin/env python
"""
Script to generate the final output files (candidate_pairs.tsv and matching_results.tsv)
for the memory-efficient blocker implementation.

This script implements Task 13.1 (Full Test Inference) and Task 14.1 (Generate Matching Results)
from the memory-efficient-blocker spec.

Usage:
    # For full test set:
    python generate_output_files.py

    # For a small sample (testing):
    python generate_output_files.py --sample-s1 1000 --sample-sources 10000
"""

import sys
import argparse
import pandas as pd
from pathlib import Path
import time
from main_pipeline import EntityResolutionPipeline

def main():
    parser = argparse.ArgumentParser(description="Generate final output files for entity resolution")
    parser.add_argument('--sample-s1', type=int, default=None,
                       help='Sample size for S1 records (None = all)')
    parser.add_argument('--sample-sources', type=int, default=None,
                       help='Row limit per source file (None = all)')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Batch size for Ollama scoring')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    base_dir = Path(__file__).parent.parent.parent.parent
    pipeline = EntityResolutionPipeline(str(base_dir))
    
    print("="*80)
    print("GENERATING OUTPUT FILES")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  S1 sample size: {args.sample_s1 or 'ALL (1.73M)'}")
    print(f"  Source limit per file: {args.sample_sources or 'ALL (~10M)'}")
    print(f"  Batch size: {args.batch_size}")
    
    # Confirm before running full dataset
    if args.sample_s1 is None and args.sample_sources is None:
        print("\n⚠️  WARNING: You are about to process the FULL test dataset.")
        print("   This will take 2-4 hours and require ~16 GB RAM.")
        response = input("\nContinue? (yes/no): ").strip().lower()
        if response not in ['yes', 'y']:
            print("Aborted.")
            return
    
    # Run test inference
    start_time = time.time()
    
    matching_path, candidate_path = pipeline.predict_test(
        sample_size=args.sample_s1,
        source_limit=args.sample_sources,
        batch_size=args.batch_size
    )
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*80)
    print("OUTPUT FILES GENERATED SUCCESSFULLY")
    print("="*80)
    print(f"\n📁 matching_results.tsv: {matching_path}")
    print(f"📁 candidate_pairs.tsv: {candidate_path}")
    print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes ({elapsed:.0f} seconds)")
    
    # Validate output files
    print("\nValidating output files...")
    try:
        matching_df = pd.read_csv(matching_path, sep='\t')
        candidate_df = pd.read_csv(candidate_path, sep='\t')
        
        print(f"  ✅ matching_results.tsv: {len(matching_df):,} rows")
        print(f"  ✅ candidate_pairs.tsv: {len(candidate_df):,} rows")
        
        # Check format
        assert 'source1_entity_id' in matching_df.columns, "Missing source1_entity_id column"
        assert 'matched_entity_ids' in matching_df.columns, "Missing matched_entity_ids column"
        assert 'source1_entity_id' in candidate_df.columns, "Missing source1_entity_id column in candidates"
        assert 'candidate_entity_ids' in candidate_df.columns, "Missing candidate_entity_ids column"
        
        print("\n  ✅ All format checks passed!")
        
        # Summary statistics
        n_with_matches = (matching_df['matched_entity_ids'] != '').sum()
        n_with_candidates = (candidate_df['candidate_entity_ids'] != '').sum()
        
        print(f"\nSummary:")
        print(f"  S1 entities with matches: {n_with_matches:,} ({n_with_matches/len(matching_df)*100:.1f}%)")
        print(f"  S1 entities with candidates: {n_with_candidates:,} ({n_with_candidates/len(candidate_df)*100:.1f}%)")
        
    except Exception as e:
        print(f"\n  ⚠️  Validation error: {e}")
        return 1
    
    print("\n✅ Output files successfully generated and validated!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
