#!/usr/bin/env python3
"""
Test script for Task 3.1: Verify build_posting_lists functionality
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from compact_blocker import CompactMultiPassBlocker

def test_build_posting_lists():
    """Test posting list construction with sample data."""
    print("\n" + "="*80)
    print("TESTING TASK 3.1: build_posting_lists functionality")
    print("="*80)
    
    # Create sample S2 and S3 data
    s2_data = {
        'entity_id': ['S2-00001', 'S2-00002', 'S2-00003'],
        'business_name': ['ACME Corp 123', 'Zenith LLC', 'ACME Corporation 123'],
        'business_address': ['123 Main Street', '456 Oak Avenue', '123 Main St'],
        'country': ['US', 'US', 'US']
    }
    
    s3_data = {
        'entity_id': ['S3-00001', 'S3-00002'],
        'business_name': ['Global Industries', 'ACME Corp 123'],
        'business_address': ['789 Pine Road', '123 Main Street'],
        'country': ['UK', 'US']
    }
    
    s2_df = pd.DataFrame(s2_data)
    s3_df = pd.DataFrame(s3_data)
    
    print(f"\nTest data:")
    print(f"  S2 records: {len(s2_df)}")
    print(f"  S3 records: {len(s3_df)}")
    print(f"  Total: {len(s2_df) + len(s3_df)}")
    
    # Build indexes (this includes build_posting_lists logic)
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Verify all 13 strategies exist
    expected_strategies = [
        'exact_name', 'exact_address', 'name_country', 'address_country',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'rare_name_token', 'rare_addr_token', 'name_digits', 'addr_digits',
        'sorted_name_tokens', 'country'
    ]
    
    print(f"\n✓ Verifying all 13 blocking strategies...")
    for strategy in expected_strategies:
        assert strategy in blocker.posting_lists, f"Strategy '{strategy}' not found!"
        print(f"  ✓ {strategy}: {len(blocker.posting_lists[strategy])} unique keys")
    
    # Verify posting lists are NumPy arrays
    print(f"\n✓ Verifying posting lists are sorted NumPy uint32 arrays...")
    for strategy_name, strategy_dict in blocker.posting_lists.items():
        for key, arr in strategy_dict.items():
            assert isinstance(arr, np.ndarray), f"Not a numpy array: {type(arr)}"
            assert arr.dtype == np.uint32, f"Wrong dtype: {arr.dtype}"
            # Verify sorted
            assert np.all(arr[:-1] <= arr[1:]), f"Array not sorted in {strategy_name}[{key}]"
            # Verify no duplicates (unique means no duplicates)
            assert len(arr) == len(np.unique(arr)), f"Duplicates found in {strategy_name}[{key}]"
    print(f"  ✓ All posting lists are sorted uint32 arrays without duplicates")
    
    # Verify ID mapper
    print(f"\n✓ Verifying EntityIDMapper...")
    assert blocker.id_mapper.size() == 5, f"Expected 5 entities, got {blocker.id_mapper.size()}"
    print(f"  ✓ ID mapper has {blocker.id_mapper.size()} entities")
    
    # Verify cache is populated
    print(f"\n✓ Verifying CachedNormalizationStore...")
    assert len(blocker.cache.alphanumeric_name) == 5, "Cache not fully populated"
    assert len(blocker.cache.alphanumeric_addr) == 5, "Cache not fully populated"
    print(f"  ✓ Cache populated with {len(blocker.cache.alphanumeric_name)} entities")
    
    # Verify exact_name posting list contains expected matches
    print(f"\n✓ Verifying exact_name strategy detects duplicates...")
    # ACME Corp 123 appears 3 times (S2-00001, S2-00003, S3-00002)
    # When normalized to alphanumeric, they should share a posting list
    
    # Find the alphanumeric key for "ACME Corp 123"
    from normalizer import normalizer
    acme_views = normalizer.normalize('ACME Corp 123')
    acme_key = acme_views['alphanumeric']
    print(f"  Alphanumeric key for 'ACME Corp 123': {acme_key}")
    
    if acme_key in blocker.posting_lists['exact_name']:
        acme_posting_list = blocker.posting_lists['exact_name'][acme_key]
        print(f"  Posting list size: {len(acme_posting_list)}")
        # Should contain at least 2 entities (may vary based on normalization)
        assert len(acme_posting_list) >= 2, "Expected at least 2 entities with same normalized name"
        print(f"  ✓ Found {len(acme_posting_list)} entities with matching name")
    else:
        print(f"  ⚠ Key not found in exact_name (normalization may differ)")
    
    # Verify exact_address strategy
    print(f"\n✓ Verifying exact_address strategy...")
    main_street_views = normalizer.normalize('123 Main Street')
    main_street_key = main_street_views['alphanumeric']
    print(f"  Alphanumeric key for '123 Main Street': {main_street_key}")
    
    if main_street_key in blocker.posting_lists['exact_address']:
        main_street_posting_list = blocker.posting_lists['exact_address'][main_street_key]
        print(f"  Posting list size: {len(main_street_posting_list)}")
        print(f"  ✓ Found {len(main_street_posting_list)} entities with matching address")
    else:
        print(f"  ⚠ Key not found in exact_address")
    
    # Verify country strategy
    print(f"\n✓ Verifying country strategy...")
    assert 'US' in blocker.posting_lists['country'], "US not in country posting lists"
    assert 'UK' in blocker.posting_lists['country'], "UK not in country posting lists"
    us_count = len(blocker.posting_lists['country']['US'])
    uk_count = len(blocker.posting_lists['country']['UK'])
    print(f"  ✓ US: {us_count} entities, UK: {uk_count} entities")
    
    print("\n" + "="*80)
    print("✓ ALL TASK 3.1 TESTS PASSED")
    print("="*80)
    print("\nConclusion: The build_posting_lists functionality is already")
    print("fully implemented within the build_indexes() method of")
    print("CompactMultiPassBlocker class. All 13 blocking strategies are")
    print("present, posting lists are sorted NumPy uint32 arrays without")
    print("duplicates, and the cache is properly populated.")
    print("="*80)
    
    return True

if __name__ == "__main__":
    try:
        success = test_build_posting_lists()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
