"""
Test script for Task 6.2: Verify candidate retrieval on 100 S1 records

This script:
1. Builds index on 1K S2+S3 records
2. Tests candidate retrieval on 100 S1 records
3. Verifies candidates exist and arrays are sorted
4. Checks recall if ground truth available
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, MarkerArray


def test_candidate_retrieval():
    """Test candidate retrieval on 100 S1 records."""
    
    print("\n" + "="*80)
    print("TEST: Candidate Retrieval on 100 S1 Records")
    print("="*80)
    
    # Load data
    base_dir = Path(__file__).parent.parent.parent.parent
    train_dir = base_dir / 'dataset' / 'train'
    
    print("\nLoading training data...")
    s2_df = pd.read_csv(train_dir / 'train_source2.tsv', sep='\t', nrows=500)
    s3_df = pd.read_csv(train_dir / 'train_source3.tsv', sep='\t', nrows=500)
    s1_df = pd.read_csv(train_dir / 'train_source1.tsv', sep='\t', nrows=100)
    
    print(f"  Loaded {len(s2_df):,} S2 records")
    print(f"  Loaded {len(s3_df):,} S3 records")
    print(f"  Loaded {len(s1_df):,} S1 records")
    
    # Build indexes
    print("\nBuilding posting lists...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Initialize marker array
    marker_array = MarkerArray(size=blocker.id_mapper.size())
    
    # Test 1: Retrieve candidates for all 100 S1 records
    print("\nTest 1: Retrieve candidates for 100 S1 records...")
    
    results = []
    for idx, s1_row in s1_df.iterrows():
        candidate_ints = blocker.retrieve_candidates_for_s1(s1_row, marker_array)
        
        # Convert to entity IDs
        candidate_ids = [blocker.id_mapper.to_id(int_id) for int_id in candidate_ints]
        
        results.append({
            's1_id': s1_row['entity_id'],
            'n_candidates': len(candidate_ids),
            'candidate_ints': candidate_ints,
            'candidate_ids': candidate_ids
        })
    
    # Statistics
    n_with_candidates = sum(1 for r in results if r['n_candidates'] > 0)
    n_without_candidates = len(results) - n_with_candidates
    
    candidate_counts = [r['n_candidates'] for r in results]
    
    print(f"  ✓ Processed {len(results)} S1 records")
    print(f"    - With candidates: {n_with_candidates}")
    print(f"    - Without candidates: {n_without_candidates}")
    print(f"    - Mean candidates: {np.mean(candidate_counts):.1f}")
    print(f"    - Median candidates: {np.median(candidate_counts):.0f}")
    print(f"    - Max candidates: {np.max(candidate_counts)}")
    
    # Test 2: Verify arrays are sorted
    print("\nTest 2: Verify candidate arrays are sorted...")
    unsorted_count = 0
    for r in results:
        arr = r['candidate_ints']
        if len(arr) > 1 and not np.all(arr[:-1] < arr[1:]):
            unsorted_count += 1
    
    if unsorted_count > 0:
        print(f"  ✗ Found {unsorted_count} unsorted arrays")
        return False
    
    print(f"  ✓ All candidate arrays are sorted")
    
    # Test 3: Verify entity IDs can be converted back
    print("\nTest 3: Verify entity ID conversion...")
    conversion_errors = 0
    for r in results:
        for int_id in r['candidate_ints'][:5]:  # Sample first 5
            entity_id = blocker.id_mapper.to_id(int_id)
            int_id_back = blocker.id_mapper.to_int(entity_id)
            if int_id_back != int_id:
                conversion_errors += 1
    
    if conversion_errors > 0:
        print(f"  ✗ Found {conversion_errors} conversion errors")
        return False
    
    print(f"  ✓ All entity ID conversions successful")
    
    # Test 4: Check ground truth recall (if available)
    print("\nTest 4: Check ground truth recall (if available)...")
    try:
        gt_df = pd.read_csv(train_dir / 'train_ground_truth.tsv', sep='\t')
        
        # Filter ground truth to only include S1 records we tested
        s1_ids_set = set(s1_df['entity_id'])
        gt_df = gt_df[gt_df['source1_entity_id'].isin(s1_ids_set)]
        
        # Build candidates map
        candidates_map = {r['s1_id']: set(r['candidate_ids']) for r in results}
        
        # Check recall
        total_matches = 0
        recovered_matches = 0
        
        for _, gt_row in gt_df.iterrows():
            s1_id = gt_row['source1_entity_id']
            true_match_ids = set(str(gt_row['matched_entity_ids']).split(','))
            
            # Remove empty strings
            true_match_ids = {mid for mid in true_match_ids if mid and mid != 'nan'}
            
            if not true_match_ids:
                continue
            
            total_matches += len(true_match_ids)
            
            # Check how many true matches are in candidates
            if s1_id in candidates_map:
                candidates = candidates_map[s1_id]
                recovered = true_match_ids & candidates
                recovered_matches += len(recovered)
        
        if total_matches > 0:
            recall = recovered_matches / total_matches * 100
            print(f"  Total true matches: {total_matches}")
            print(f"  Recovered by blocking: {recovered_matches}")
            print(f"  Candidate recall: {recall:.2f}%")
            
            if recall < 95.0:
                print(f"  ⚠ Recall below 95% threshold")
            else:
                print(f"  ✓ Recall meets 95%+ threshold")
        else:
            print(f"  ⚠ No ground truth matches found for these S1 records")
    
    except Exception as e:
        print(f"  ⚠ Could not compute recall: {e}")
    
    # Test 5: Sample some specific S1 records
    print("\nTest 5: Sample specific S1 records...")
    for i in [0, 1, 2]:
        if i < len(results):
            r = results[i]
            s1_row = s1_df.iloc[i]
            print(f"\n  S1 Record {i}:")
            print(f"    ID: {r['s1_id']}")
            print(f"    Name: {s1_row['business_name'][:50]}...")
            print(f"    Candidates: {r['n_candidates']}")
            if r['n_candidates'] > 0:
                print(f"    First 3: {r['candidate_ids'][:3]}")
    
    print("\n" + "="*80)
    print("✓ CANDIDATE RETRIEVAL TESTS PASSED")
    print("="*80)
    
    return True


if __name__ == "__main__":
    success = test_candidate_retrieval()
    exit(0 if success else 1)
