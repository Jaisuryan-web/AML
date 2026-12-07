#!/usr/bin/env python3
"""
Test script for Task 3.1: Verify standalone build_posting_lists function
This test demonstrates that build_posting_lists can be called independently
outside of the CompactMultiPassBlocker class.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from compact_blocker import build_posting_lists, EntityIDMapper, CachedNormalizationStore

def test_standalone_build_posting_lists():
    """Test that build_posting_lists function works as a standalone function."""
    print("\n" + "="*80)
    print("TESTING STANDALONE build_posting_lists FUNCTION")
    print("="*80)
    
    # Create sample S2 and S3 data
    s2_data = {
        'entity_id': ['S2-00001', 'S2-00002', 'S2-00003', 'S2-00004'],
        'business_name': ['ACME Corp 123', 'Zenith LLC', 'ACME Corporation 123', 'Global Tech'],
        'business_address': ['123 Main Street', '456 Oak Avenue', '123 Main St', '789 Pine Road'],
        'country': ['US', 'US', 'US', 'UK']
    }
    
    s3_data = {
        'entity_id': ['S3-00001', 'S3-00002', 'S3-00003'],
        'business_name': ['Global Industries', 'ACME Corp 123', 'TechCorp Limited'],
        'business_address': ['789 Pine Road', '123 Main Street', '111 Elm Street'],
        'country': ['UK', 'US', 'CA']
    }
    
    # Combine S2+S3 (simulating what build_indexes does)
    s2_df = pd.DataFrame(s2_data)
    s3_df = pd.DataFrame(s3_data)
    combined_df = pd.concat([s2_df, s3_df], ignore_index=True)
    
    print(f"\nTest data:")
    print(f"  S2 records: {len(s2_df)}")
    print(f"  S3 records: {len(s3_df)}")
    print(f"  Combined: {len(combined_df)}")
    
    # Create empty ID mapper and cache
    id_mapper = EntityIDMapper()
    cache = CachedNormalizationStore()
    
    print(f"\nCalling standalone build_posting_lists() function...")
    
    # Call the standalone function
    posting_lists = build_posting_lists(combined_df, id_mapper, cache)
    
    # Verify results
    print(f"\n✓ Function returned successfully")
    print(f"  Type: {type(posting_lists)}")
    print(f"  Strategies: {len(posting_lists)}")
    
    # Verify all 13 strategies exist
    expected_strategies = [
        'exact_name', 'exact_address', 'name_country', 'address_country',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'rare_name_token', 'rare_addr_token', 'name_digits', 'addr_digits',
        'sorted_name_tokens', 'country'
    ]
    
    print(f"\n✓ Verifying all 13 blocking strategies...")
    for strategy in expected_strategies:
        assert strategy in posting_lists, f"Strategy '{strategy}' not found!"
        print(f"  ✓ {strategy}: {len(posting_lists[strategy])} unique keys")
    
    # Verify ID mapper was populated
    print(f"\n✓ Verifying EntityIDMapper was populated...")
    assert id_mapper.size() == 7, f"Expected 7 entities, got {id_mapper.size()}"
    print(f"  ✓ ID mapper has {id_mapper.size()} entities")
    
    # Verify cache was populated
    print(f"\n✓ Verifying CachedNormalizationStore was populated...")
    assert len(cache.alphanumeric_name) == 7, "Cache not fully populated"
    assert len(cache.alphanumeric_addr) == 7, "Cache not fully populated"
    assert len(cache.country) == 7, "Cache not fully populated"
    print(f"  ✓ Cache populated with {len(cache.alphanumeric_name)} entities")
    
    # Verify posting lists are NumPy arrays
    print(f"\n✓ Verifying posting lists are sorted NumPy uint32 arrays...")
    total_posting_lists = 0
    for strategy_name, strategy_dict in posting_lists.items():
        for key, arr in strategy_dict.items():
            total_posting_lists += 1
            assert isinstance(arr, np.ndarray), f"Not a numpy array: {type(arr)}"
            assert arr.dtype == np.uint32, f"Wrong dtype: {arr.dtype}"
            # Verify sorted
            if len(arr) > 1:
                assert np.all(arr[:-1] <= arr[1:]), f"Array not sorted in {strategy_name}[{key}]"
            # Verify no duplicates
            assert len(arr) == len(np.unique(arr)), f"Duplicates found in {strategy_name}[{key}]"
    print(f"  ✓ Verified {total_posting_lists} posting lists (all sorted, no duplicates)")
    
    # Test specific blocking strategies
    print(f"\n✓ Testing specific blocking strategies...")
    
    # Test exact_name: ACME Corp 123 appears 3 times
    from normalizer import normalizer
    acme_views = normalizer.normalize('ACME Corp 123')
    acme_key = acme_views['alphanumeric']
    
    if acme_key in posting_lists['exact_name']:
        acme_list = posting_lists['exact_name'][acme_key]
        print(f"  ✓ exact_name['{acme_key}']: {len(acme_list)} entities")
        assert len(acme_list) >= 2, "Expected at least 2 ACME entities"
        
        # Verify we can convert back to entity IDs
        entity_ids = [id_mapper.to_id(int_id) for int_id in acme_list]
        print(f"    Entity IDs: {entity_ids}")
    
    # Test country strategy
    if 'US' in posting_lists['country']:
        us_list = posting_lists['country']['US']
        print(f"  ✓ country['US']: {len(us_list)} entities")
        assert len(us_list) >= 3, "Expected at least 3 US entities"
    
    if 'UK' in posting_lists['country']:
        uk_list = posting_lists['country']['UK']
        print(f"  ✓ country['UK']: {len(uk_list)} entities")
        assert len(uk_list) >= 1, "Expected at least 1 UK entity"
    
    # Test that cache contains correct data
    print(f"\n✓ Verifying cache contains normalized data...")
    for int_id in range(id_mapper.size()):
        entity_id = id_mapper.to_id(int_id)
        
        # Verify cache has data for this entity
        assert int_id in cache.alphanumeric_name, f"Missing name for {entity_id}"
        assert int_id in cache.alphanumeric_addr, f"Missing address for {entity_id}"
        assert int_id in cache.country, f"Missing country for {entity_id}"
        
        # Sample output for first entity
        if int_id == 0:
            print(f"  Sample (entity {entity_id}):")
            print(f"    Name: {cache.alphanumeric_name[int_id]}")
            print(f"    Address: {cache.alphanumeric_addr[int_id]}")
            print(f"    Country: {cache.country[int_id]}")
    
    print("\n" + "="*80)
    print("✓ ALL STANDALONE FUNCTION TESTS PASSED")
    print("="*80)
    print("\nConclusion: The build_posting_lists() function works correctly")
    print("as a standalone function that can be called independently of the")
    print("CompactMultiPassBlocker class. It properly populates the ID mapper,")
    print("cache, and returns all 13 blocking strategy posting lists as")
    print("sorted NumPy uint32 arrays without duplicates.")
    print("="*80)
    
    return True

if __name__ == "__main__":
    try:
        success = test_standalone_build_posting_lists()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
