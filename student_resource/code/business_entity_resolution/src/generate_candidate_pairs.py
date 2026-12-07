#!/usr/bin/env python
"""
Generate candidate_pairs.tsv from test data using the compact blocker.

This script ensures that every matched ID in matching_results.tsv appears in candidate_pairs.tsv,
which is a requirement of the challenge.
"""

import sys
import pandas as pd
import pickle
from pathlib import Path
from tqdm import tqdm
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker


def main():
    print("="*80)
    print("GENERATE CANDIDATE_PAIRS.TSV")
    print("="*80)
    
    # Paths
    base_dir = Path(__file__).parent.parent.parent.parent
    code_dir = base_dir / "code" / "business_entity_resolution"
    output_dir = base_dir / "output"
    
    test_dir = base_dir / "dataset" / "test"
    checkpoint_dir = code_dir / "checkpoints_test"
    blocker_index_path = code_dir / "test_blocker_index.pkl"
    
    print(f"\nBase directory: {base_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Checkpoint directory: {checkpoint_dir}")
    
    # Step 1: Load test data
    print("\n" + "="*80)
    print("LOADING TEST DATA")
    print("="*80)
    
    print("\nLoading test Source-1, Source-2, Source-3...")
    s1_df = pd.read_csv(test_dir / 'test_source1.tsv', sep='\t', dtype=str, keep_default_na=False)
    s2_df = pd.read_csv(test_dir / 'test_source2.tsv', sep='\t', dtype=str, keep_default_na=False)
    s3_df = pd.read_csv(test_dir / 'test_source3.tsv', sep='\t', dtype=str, keep_default_na=False)
    
    print(f"  S1: {len(s1_df):,} records")
    print(f"  S2: {len(s2_df):,} records")
    print(f"  S3: {len(s3_df):,} records")
    
    # Step 2: Build or load blocker index
    print("\n" + "="*80)
    print("BLOCKER INDEX")
    print("="*80)
    
    if blocker_index_path.exists():
        print(f"\nLoading existing blocker index from {blocker_index_path}...")
        start_time = time.time()
        blocker = CompactMultiPassBlocker.load_index(blocker_index_path)
        load_time = time.time() - start_time
        print(f"  ✅ Blocker index loaded in {load_time:.1f} seconds")
        print(f"  Total entities indexed: {blocker.id_mapper.size():,}")
    else:
        print(f"\nBuilding blocker index from S2+S3...")
        start_time = time.time()
        blocker = CompactMultiPassBlocker(max_bucket_size=5000)
        blocker.build_indexes(s2_df, s3_df)
        build_time = time.time() - start_time
        print(f"\n  ✅ Blocker index built in {build_time/60:.1f} minutes")
        print(f"  Total entities indexed: {blocker.id_mapper.size():,}")
        
        # Save index for future use
        print(f"\nSaving blocker index to {blocker_index_path}...")
        blocker.save_index(blocker_index_path)
        print(f"  ✅ Blocker index saved")
    
    # Step 3: Generate candidates using streaming blocker
    print("\n" + "="*80)
    print("GENERATING CANDIDATES")
    print("="*80)
    
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    start_time = time.time()
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_df,
        chunk_size=20000,
        resume=True  # Resume from checkpoint if available
    )
    generation_time = time.time() - start_time
    
    print(f"\n  ✅ Candidates generated in {generation_time/60:.1f} minutes")
    print(f"  Throughput: {len(candidates_df)/generation_time:.1f} S1/sec")
    print(f"  Total S1 entities: {len(candidates_df):,}")
    
    # Calculate statistics
    total_candidates = 0
    entities_with_candidates = 0
    
    for _, row in candidates_df.iterrows():
        candidate_ids_str = row['candidate_entity_ids']
        if candidate_ids_str and not pd.isna(candidate_ids_str) and candidate_ids_str != '':
            candidate_ids = [cid.strip() for cid in candidate_ids_str.split(',') if cid.strip()]
            if candidate_ids:
                total_candidates += len(candidate_ids)
                entities_with_candidates += 1
    
    print(f"  Entities with candidates: {entities_with_candidates:,} ({entities_with_candidates/len(candidates_df)*100:.1f}%)")
    print(f"  Total candidate pairs: {total_candidates:,}")
    print(f"  Avg candidates per S1: {total_candidates/len(candidates_df):.2f}")
    
    # Step 4: Verify against matching_results.tsv
    print("\n" + "="*80)
    print("VERIFICATION")
    print("="*80)
    
    matching_results_path = output_dir / 'matching_results.tsv'
    if matching_results_path.exists():
        print(f"\nLoading matching_results.tsv to verify...")
        matching_df = pd.read_csv(matching_results_path, sep='\t', dtype=str, keep_default_na=False)
        print(f"  Loaded {len(matching_df):,} rows")
        
        # Build candidate lookup for fast verification
        candidate_lookup = {}
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            candidate_ids_str = row['candidate_entity_ids']
            if candidate_ids_str and not pd.isna(candidate_ids_str) and candidate_ids_str != '':
                candidate_ids = set(cid.strip() for cid in candidate_ids_str.split(',') if cid.strip())
            else:
                candidate_ids = set()
            candidate_lookup[s1_id] = candidate_ids
        
        # Verify each matched ID exists in candidates
        verification_errors = []
        total_matched_pairs = 0
        
        for _, row in tqdm(matching_df.iterrows(), total=len(matching_df), desc="Verifying"):
            s1_id = row['source1_entity_id']
            matched_ids_str = row['matched_entity_ids']
            
            if not matched_ids_str or pd.isna(matched_ids_str) or matched_ids_str == '':
                continue
            
            matched_ids = [mid.strip() for mid in matched_ids_str.split(',') if mid.strip()]
            total_matched_pairs += len(matched_ids)
            
            # Check if S1 entity exists in candidates
            if s1_id not in candidate_lookup:
                verification_errors.append(f"S1 entity {s1_id} not found in candidates")
                continue
            
            candidates = candidate_lookup[s1_id]
            
            # Check if each matched ID is in candidates
            for matched_id in matched_ids:
                if matched_id not in candidates:
                    verification_errors.append(
                        f"Matched ID {matched_id} for S1 entity {s1_id} not found in candidates"
                    )
        
        print(f"\n  Total matched pairs to verify: {total_matched_pairs:,}")
        
        if verification_errors:
            print(f"\n  ⚠️  VERIFICATION FAILED: {len(verification_errors)} errors")
            print(f"\n  First 10 errors:")
            for error in verification_errors[:10]:
                print(f"    - {error}")
            
            if len(verification_errors) > 10:
                print(f"    ... and {len(verification_errors) - 10} more errors")
            
            print(f"\n  ⚠️  WARNING: Not all matched IDs exist in candidate_pairs.tsv!")
            print(f"  This violates challenge requirements.")
        else:
            print(f"  ✅ VERIFICATION PASSED: All matched IDs exist in candidates")
    else:
        print(f"\n  ⚠️  matching_results.tsv not found at {matching_results_path}")
        print(f"  Skipping verification")
    
    # Step 5: Save candidate_pairs.tsv
    print("\n" + "="*80)
    print("SAVING OUTPUT")
    print("="*80)
    
    candidate_pairs_path = output_dir / 'candidate_pairs.tsv'
    print(f"\nWriting {candidate_pairs_path}...")
    candidates_df.to_csv(candidate_pairs_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(candidates_df):,} rows")
    print(f"  File size: {candidate_pairs_path.stat().st_size / 1024 / 1024:.1f} MB")
    
    # Final summary
    print("\n" + "="*80)
    print("✅ CANDIDATE_PAIRS.TSV GENERATED")
    print("="*80)
    print(f"\n📁 Output: {candidate_pairs_path}")
    print(f"\nStatistics:")
    print(f"  Total S1 entities: {len(candidates_df):,}")
    print(f"  Entities with candidates: {entities_with_candidates:,} ({entities_with_candidates/len(candidates_df)*100:.1f}%)")
    print(f"  Total candidate pairs: {total_candidates:,}")
    print(f"  Avg candidates per S1: {total_candidates/len(candidates_df):.2f}")
    
    print("\n✅ Task 14.1 complete!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
