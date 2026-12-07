#!/usr/bin/env python3
"""
Test script for retrieve_candidates_for_s1 function
"""

import sys
sys.path.insert(0, 'code/business_entity_resolution/src')

import pandas as pd
import numpy as np
from compact_blocker import CompactMultiPassBlocker, MarkerArray

def test_retrieve_candidates_basic():
    """Test retrieve_candidates_for_s1 with a simple dataset."""
    print("\n" + "="*80)
    print("TEST: retrieve_candidates_for_s1 basic functionality")
    print("="*80)
    
    # Create simple S2+S3 dataset
    s2_df = pd.DataFrame({
        'entity_id': ['S2-001', 'S2-002', 'S2-003'],
        'business_name': ['ACME Corporation', 'ACME Corp', 'Beta Industries'],
        'business_address': ['123 Main Street', '123 Main St', '456 Oak Avenue'],
        'country': ['US', 'US', 'UK']
    })
    
    s3_df = pd.DataFrame({
        'entity_id': ['S3-001', 'S3-002'],
        'business_name': ['Gamma Systems', 'ACME Corporation Ltd'],
        'business_address': ['789 Pine Road', '123 Main Street'],
        'country': ['CA', 'US']
    })
    
    # Build indexes
    print("\nBuilding indexes...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Create marker array
    marker_array = MarkerArray(size=blocker.id_mapper.size())
    
    # Test S1 record that should match ACME entities
    s1_row = pd.Series({
        'entity_id': 'S1-001',
        'business_name': 'ACME Corporation',
        'business_address': '123 Main Street',
        'country': 'US'
    })
    
    print("\nRetrieving candidates for S1 record:")
    print(f"  Name: {s1_row['business_name']}")
    print(f"  Address: {s1_row['business_address']}")
    print(f"  Country: {s1_row['country']}")
    
    # Retrieve candidates
    candidate_ints = blocker.retrieve_candidates_for_s1(s1_row, marker_array)
    
    print(f"\nFound {len(candidate_ints)} candidates:")
    for int_id in candidate_ints:
        entity_id = blocker.id_mapper.to_id(int_id)
        print(f"  - {entity_id}")
    
    # Verify candidates
    candidate_ids = [blocker.id_mapper.to_id(int_id) for int_id in candidate_ints]
    
    # Expected: should match S2-001 (exact name+address), S2-002 (prefix), and S3-002 (address)
    print("\nExpected candidates:")
    print("  - S2-001 (exact match on name and address)")
    print("  - S2-002 (similar name - ACME, address prefix 123)")
    print("  - S3-002 (exact address match)")
    
    assert len(candidate_ints) > 0, "Should find at least one candidate"
    assert 'S2-001' in candidate_ids, "Should find S2-001 (exact match)"
    
    print("\n✓ retrieve_candidates_for_s1 basic test PASSED")
    return True


def test_retrieve_candidates_missing_fields():
    """Test retrieve_candidates_for_s1 with missing fields."""
    print("\n" + "="*80)
    print("TEST: retrieve_candidates_for_s1 with missing/NaN fields")
    print("="*80)
    
    # Create dataset with some missing fields
    s2_df = pd.DataFrame({
        'entity_id': ['S2-001', 'S2-002'],
        'business_name': ['ACME Corporation', 'Beta Industries'],
        'business_address': ['123 Main Street', None],  # S2-002 has no address
        'country': ['US', 'UK']
    })
    
    s3_df = pd.DataFrame({
        'entity_id': ['S3-001'],
        'business_name': ['Gamma Systems'],
        'business_address': ['789 Pine Road'],
        'country': ['CA']
    })
    
    # Build indexes
    print("\nBuilding indexes...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Create marker array
    marker_array = MarkerArray(size=blocker.id_mapper.size())
    
    # Test S1 record with missing address
    s1_row = pd.Series({
        'entity_id': 'S1-001',
        'business_name': 'ACME Corporation',
        'business_address': None,  # Missing address
        'country': 'US'
    })
    
    print("\nRetrieving candidates for S1 record with missing address:")
    print(f"  Name: {s1_row['business_name']}")
    print(f"  Address: {s1_row.get('business_address', 'None')}")
    print(f"  Country: {s1_row['country']}")
    
    # This should NOT crash despite missing address
    candidate_ints = blocker.retrieve_candidates_for_s1(s1_row, marker_array)
    
    print(f"\nFound {len(candidate_ints)} candidates (should match on name only)")
    
    # Should still find S2-001 via exact name match
    candidate_ids = [blocker.id_mapper.to_id(int_id) for int_id in candidate_ints]
    assert 'S2-001' in candidate_ids, "Should find S2-001 via name match"
    
    print("\n✓ Missing fields handled correctly")
    return True


def test_retrieve_candidates_max_bucket_size():
    """Test that blocks exceeding max_bucket_size are skipped."""
    print("\n" + "="*80)
    print("TEST: retrieve_candidates_for_s1 respects max_bucket_size")
    print("="*80)
    
    # Create dataset where country block will exceed max_bucket_size
    # Use max_bucket_size=2 for testing
    s2_df = pd.DataFrame({
        'entity_id': [f'S2-{i:03d}' for i in range(5)],
        'business_name': [f'Company {i}' for i in range(5)],
        'business_address': [f'Street {i}' for i in range(5)],
        'country': ['US'] * 5  # All US - will create large country block
    })
    
    s3_df = pd.DataFrame({
        'entity_id': [],
        'business_name': [],
        'business_address': [],
        'country': []
    })
    
    # Build indexes with small max_bucket_size
    print("\nBuilding indexes with max_bucket_size=2...")
    blocker = CompactMultiPassBlocker(max_bucket_size=2)
    blocker.build_indexes(s2_df, s3_df)
    
    # Create marker array
    marker_array = MarkerArray(size=blocker.id_mapper.size())
    
    # Test S1 record that only matches via country (no name/address matches)
    s1_row = pd.Series({
        'entity_id': 'S1-001',
        'business_name': 'Unique Company XYZ',
        'business_address': 'Unique Address 999',
        'country': 'US'
    })
    
    print("\nRetrieving candidates (country block has 5 entities, max=2):")
    print(f"  Name: {s1_row['business_name']}")
    print(f"  Country: {s1_row['country']}")
    
    # Retrieve candidates
    candidate_ints = blocker.retrieve_candidates_for_s1(s1_row, marker_array)
    
    print(f"\nFound {len(candidate_ints)} candidates")
    
    # Should find 0 candidates because:
    # - No exact name/address matches
    # - Country block (5 entities) exceeds max_bucket_size (2)
    # - Country is only used as fallback when no candidates found, but it still checks size
    assert len(candidate_ints) == 0, f"Should skip country block (5 > 2), but got {len(candidate_ints)} candidates"
    
    print("\n✓ max_bucket_size constraint respected")
    return True


def test_retrieve_candidates_sorted_output():
    """Test that output is sorted."""
    print("\n" + "="*80)
    print("TEST: retrieve_candidates_for_s1 returns sorted output")
    print("="*80)
    
    # Create dataset
    s2_df = pd.DataFrame({
        'entity_id': ['S2-003', 'S2-001', 'S2-002'],  # Intentionally unsorted
        'business_name': ['ACME Corp', 'ACME Corporation', 'ACME Ltd'],
        'business_address': ['123 Main', '123 Main', '123 Main'],
        'country': ['US', 'US', 'US']
    })
    
    s3_df = pd.DataFrame({
        'entity_id': [],
        'business_name': [],
        'business_address': [],
        'country': []
    })
    
    # Build indexes
    print("\nBuilding indexes...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Create marker array
    marker_array = MarkerArray(size=blocker.id_mapper.size())
    
    # Test S1 record
    s1_row = pd.Series({
        'entity_id': 'S1-001',
        'business_name': 'ACME Corporation',
        'business_address': '123 Main',
        'country': 'US'
    })
    
    print("\nRetrieving candidates...")
    candidate_ints = blocker.retrieve_candidates_for_s1(s1_row, marker_array)
    
    print(f"Candidates (int IDs): {list(candidate_ints)}")
    
    # Verify sorted
    assert np.array_equal(candidate_ints, np.sort(candidate_ints)), "Output should be sorted"
    assert candidate_ints.dtype == np.uint32, f"Output dtype should be uint32, got {candidate_ints.dtype}"
    
    print("\n✓ Output is sorted and has correct dtype")
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "="*80)
    print("RUNNING ALL retrieve_candidates_for_s1 TESTS")
    print("="*80)
    
    try:
        test_retrieve_candidates_basic()
        test_retrieve_candidates_missing_fields()
        test_retrieve_candidates_max_bucket_size()
        test_retrieve_candidates_sorted_output()
        
        print("\n" + "="*80)
        print("ALL TESTS PASSED ✓")
        print("="*80)
        return True
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
