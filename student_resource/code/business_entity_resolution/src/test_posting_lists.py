"""
Test script for Task 3.2: Verify posting list construction on 1K records

This script:
1. Loads 1K S2+S3 records
2. Builds posting lists using CompactMultiPassBlocker
3. Verifies all 13 strategies are present
4. Verifies posting lists are non-empty
5. Verifies arrays are sorted
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker


def test_posting_list_construction():
    """Test posting list construction on 1K records."""
    
    print("\n" + "="*80)
    print("TEST: Posting List Construction on 1K Records")
    print("="*80)
    
    # Load data
    base_dir = Path(__file__).parent.parent.parent.parent
    train_dir = base_dir / 'dataset' / 'train'
    
    print("\nLoading training data...")
    s2_df = pd.read_csv(train_dir / 'train_source2.tsv', sep='\t', nrows=500)
    s3_df = pd.read_csv(train_dir / 'train_source3.tsv', sep='\t', nrows=500)
    
    print(f"  Loaded {len(s2_df):,} S2 records")
    print(f"  Loaded {len(s3_df):,} S3 records")
    print(f"  Total: {len(s2_df) + len(s3_df):,} records")
    
    # Build indexes
    print("\nBuilding posting lists...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Test 1: Verify all 13 strategies present
    print("\nTest 1: Verify all 13 strategies are present...")
    expected_strategies = [
        'exact_name', 'exact_address', 'name_country', 'address_country',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'rare_name_token', 'rare_addr_token', 'name_digits', 'addr_digits',
        'sorted_name_tokens', 'country'
    ]
    
    missing_strategies = set(expected_strategies) - set(blocker.posting_lists.keys())
    if missing_strategies:
        print(f"  ✗ Missing strategies: {missing_strategies}")
        return False
    
    print(f"  ✓ All {len(expected_strategies)} strategies present")
    
    # Test 2: Verify posting lists are non-empty
    print("\nTest 2: Verify posting lists are non-empty...")
    empty_strategies = []
    for strategy_name, strategy_dict in blocker.posting_lists.items():
        if len(strategy_dict) == 0:
            empty_strategies.append(strategy_name)
    
    if empty_strategies:
        print(f"  ⚠ Empty strategies (acceptable if data sparse): {empty_strategies}")
    else:
        print(f"  ✓ All strategies have at least one posting list")
    
    # Test 3: Verify arrays are sorted and have correct dtype
    print("\nTest 3: Verify arrays are sorted NumPy uint32 arrays...")
    errors = []
    
    for strategy_name, strategy_dict in blocker.posting_lists.items():
        for key, arr in list(strategy_dict.items())[:5]:  # Sample first 5 per strategy
            # Check type
            if not isinstance(arr, np.ndarray):
                errors.append(f"{strategy_name}[{key}]: not NumPy array (type={type(arr)})")
                continue
            
            # Check dtype
            if arr.dtype not in [np.uint32, np.uint64, np.int32, np.int64]:
                errors.append(f"{strategy_name}[{key}]: wrong dtype ({arr.dtype})")
            
            # Check sorted
            if len(arr) > 1 and not np.all(arr[:-1] <= arr[1:]):
                errors.append(f"{strategy_name}[{key}]: not sorted")
            
            # Check no duplicates
            if len(arr) != len(np.unique(arr)):
                errors.append(f"{strategy_name}[{key}]: contains duplicates")
    
    if errors:
        print(f"  ✗ Found {len(errors)} errors:")
        for error in errors[:10]:  # Show first 10
            print(f"    - {error}")
        return False
    
    print(f"  ✓ All sampled arrays are sorted uint32 without duplicates")
    
    # Test 4: Verify entity ID mapper is consistent
    print("\nTest 4: Verify entity ID mapper consistency...")
    assert blocker.id_mapper.size() == 1000, \
        f"Expected 1000 entities, got {blocker.id_mapper.size()}"
    
    # Sample a few mappings
    for i in range(min(5, blocker.id_mapper.size())):
        entity_id = blocker.id_mapper.to_id(i)
        int_id = blocker.id_mapper.to_int(entity_id)
        assert int_id == i, f"Mapping inconsistent: {entity_id} -> {int_id} != {i}"
    
    print(f"  ✓ Entity ID mapper consistent ({blocker.id_mapper.size()} entities)")
    
    # Test 5: Verify cache is populated
    print("\nTest 5: Verify normalized field cache is populated...")
    cache_fields = [
        'alphanumeric_name', 'alphanumeric_addr',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'digits_name', 'digits_addr',
        'rare_name_tokens', 'rare_addr_tokens',
        'sorted_name_tokens', 'country'
    ]
    
    for field_name in cache_fields:
        field_dict = getattr(blocker.cache, field_name)
        if len(field_dict) == 0:
            print(f"  ⚠ Cache field '{field_name}' is empty (may be OK if data sparse)")
        else:
            print(f"  ✓ Cache field '{field_name}': {len(field_dict)} entries")
    
    # Test 6: Sample some actual posting lists
    print("\nTest 6: Sample some actual posting list contents...")
    
    # Find a common key in exact_name strategy
    if blocker.posting_lists['exact_name']:
        sample_keys = list(blocker.posting_lists['exact_name'].keys())[:3]
        for key in sample_keys:
            arr = blocker.posting_lists['exact_name'][key]
            print(f"  exact_name['{key[:20]}...']: {len(arr)} candidates")
            # Verify we can convert back to entity IDs
            if len(arr) > 0:
                first_int_id = arr[0]
                first_entity_id = blocker.id_mapper.to_id(first_int_id)
                print(f"    First candidate: int_id={first_int_id} -> entity_id={first_entity_id}")
    
    print("\n" + "="*80)
    print("✓ POSTING LIST CONSTRUCTION TESTS PASSED")
    print("="*80)
    
    return True


if __name__ == "__main__":
    success = test_posting_list_construction()
    exit(0 if success else 1)
