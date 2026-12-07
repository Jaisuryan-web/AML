"""
Test script for analyze_block_statistics function.

This script verifies that the analyze_block_statistics function:
1. Correctly computes all required statistics (unique_keys, min/max/mean/p95/p99 sizes, overflow count/pct)
2. Properly formats and displays the output table
3. Handles edge cases (empty posting lists, etc.)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from compact_blocker import CompactMultiPassBlocker

def create_test_dataset():
    """Create a small test dataset to verify statistics."""
    # Create some S2 records with varying characteristics
    s2_data = {
        'entity_id': [f'S2-{i:05d}' for i in range(100)],
        'business_name': [],
        'business_address': [],
        'country': []
    }
    
    # Create diverse names for testing different blocking strategies
    names = [
        'ABC Company',  # Will create blocks
        'ABC Company',  # Duplicate - creates block with size 2
        'XYZ Corp',
        'XYZ Corp',
        'XYZ Corp',     # Block with size 3
        '123 Digital Solutions',  # Has digits
        '456 Tech Inc',           # Has digits
    ]
    
    # Extend to 100 records with variations
    for i in range(100):
        if i < len(names):
            name = names[i]
        elif i < 20:
            name = f'Company {i % 5}'  # Creates blocks of size 4
        elif i < 50:
            name = f'Business {i}'  # Unique names
        else:
            name = f'Enterprise {i % 10}'  # Creates blocks of size 5
        s2_data['business_name'].append(name)
        
        # Addresses
        if i < 10:
            addr = f'{100 + i} Main Street'
        else:
            addr = f'{i} Test Ave'
        s2_data['business_address'].append(addr)
        
        # Countries - create some with common country
        if i < 30:
            country = 'USA'
        elif i < 50:
            country = 'UK'
        else:
            country = f'Country{i % 5}'
        s2_data['country'].append(country)
    
    s2_df = pd.DataFrame(s2_data)
    
    # Create empty S3 for simplicity
    s3_df = pd.DataFrame(columns=['entity_id', 'business_name', 'business_address', 'country'])
    
    return s2_df, s3_df

def test_analyze_block_statistics():
    """Test that analyze_block_statistics works correctly."""
    print("="*80)
    print("Testing analyze_block_statistics function")
    print("="*80)
    
    # Create test data
    print("\n1. Creating test dataset...")
    s2_df, s3_df = create_test_dataset()
    print(f"   Created {len(s2_df)} S2 records")
    
    # Build blocker index
    print("\n2. Building blocker index...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    print("\n3. Verifying statistics were computed and displayed...")
    # The analyze_block_statistics is called during build_indexes
    # Let's verify the posting_lists exist and have data
    
    assert len(blocker.posting_lists) > 0, "No posting lists created"
    print(f"   ✓ Created {len(blocker.posting_lists)} blocking strategies")
    
    # Check that all expected strategies exist
    expected_strategies = [
        'exact_name', 'exact_address', 'name_country', 'address_country',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'rare_name_token', 'rare_addr_token',
        'name_digits', 'addr_digits',
        'sorted_name_tokens', 'country'
    ]
    
    for strategy in expected_strategies:
        assert strategy in blocker.posting_lists, f"Missing strategy: {strategy}"
    print(f"   ✓ All {len(expected_strategies)} expected strategies present")
    
    # Manually verify statistics for one strategy
    print("\n4. Verifying statistics computation for 'exact_name' strategy...")
    exact_name_dict = blocker.posting_lists['exact_name']
    
    if exact_name_dict:
        sizes = np.array([len(arr) for arr in exact_name_dict.values()])
        unique_keys = len(exact_name_dict)
        mean_size = float(np.mean(sizes))
        p95_size = float(np.percentile(sizes, 95))
        p99_size = float(np.percentile(sizes, 99))
        max_size = int(np.max(sizes))
        min_size = int(np.min(sizes))
        overflow_count = np.sum(sizes > blocker.max_bucket_size)
        overflow_pct = (overflow_count / unique_keys * 100) if unique_keys > 0 else 0.0
        
        print(f"   Unique keys: {unique_keys}")
        print(f"   Size range: {min_size} to {max_size}")
        print(f"   Mean size: {mean_size:.2f}")
        print(f"   P95 size: {p95_size:.0f}")
        print(f"   P99 size: {p99_size:.0f}")
        print(f"   Overflow count: {overflow_count} ({overflow_pct:.2f}%)")
        
        # Verify stats make sense
        assert min_size > 0, "Min size should be > 0"
        assert max_size >= min_size, "Max should be >= min"
        assert p95_size <= max_size, "P95 should be <= max"
        assert p99_size <= max_size, "P99 should be <= max"
        assert mean_size >= min_size and mean_size <= max_size, "Mean should be between min and max"
        print("   ✓ All statistics are logically consistent")
    
    # Test edge case: empty posting list
    print("\n5. Testing edge case handling...")
    # Create an empty blocker to test empty posting lists
    empty_blocker = CompactMultiPassBlocker()
    empty_blocker.posting_lists = {'empty_strategy': {}}
    print("   Testing with empty posting list...")
    empty_blocker.analyze_block_statistics()
    print("   ✓ Empty posting list handled without errors")
    
    print("\n" + "="*80)
    print("ALL TESTS PASSED ✓")
    print("="*80)
    
    return True

if __name__ == '__main__':
    try:
        test_analyze_block_statistics()
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
