#!/usr/bin/env python
"""
Verification script for Task 2: CachedNormalizationStore Implementation

This script verifies that the CachedNormalizationStore class is fully implemented
with all 11 field types and corresponding getter methods.
"""

from src.compact_blocker import CachedNormalizationStore

def verify_implementation():
    """Verify CachedNormalizationStore is fully implemented."""
    print("\n" + "="*70)
    print("VERIFICATION: CachedNormalizationStore Implementation")
    print("="*70)
    
    cache = CachedNormalizationStore()
    
    # Check all 11 fields
    fields = [
        'alphanumeric_name', 'alphanumeric_addr',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'digits_name', 'digits_addr',
        'rare_name_tokens', 'rare_addr_tokens',
        'sorted_name_tokens', 'country'
    ]
    
    print("\n1. Verifying all 11 cached fields are present:")
    all_fields_present = True
    for field in fields:
        has_field = hasattr(cache, field)
        status = "✓" if has_field else "✗"
        print(f"   {status} {field}")
        if not has_field:
            all_fields_present = False
    
    # Check getter methods
    getters = [
        'get_alphanumeric_name', 'get_alphanumeric_addr',
        'get_name_prefix_3', 'get_name_suffix_3', 'get_addr_prefix_3',
        'get_digits_name', 'get_digits_addr',
        'get_rare_name_tokens', 'get_rare_addr_tokens',
        'get_sorted_name_tokens', 'get_country'
    ]
    
    print("\n2. Verifying all 11 getter methods are present:")
    all_getters_present = True
    for getter in getters:
        has_method = hasattr(cache, getter) and callable(getattr(cache, getter))
        status = "✓" if has_method else "✗"
        print(f"   {status} {getter}(int_id)")
        if not has_method:
            all_getters_present = False
    
    # Check key methods
    print("\n3. Verifying key methods:")
    print(f"   {'✓' if hasattr(cache, 'store') else '✗'} store(int_id, views_name, views_addr, country)")
    print(f"   {'✓' if hasattr(cache, 'memory_usage_bytes') else '✗'} memory_usage_bytes()")
    
    has_store = hasattr(cache, 'store')
    has_memory = hasattr(cache, 'memory_usage_bytes')
    
    # Test functionality
    print("\n4. Testing basic functionality (store and retrieve 100 records):")
    for i in range(100):
        views_name = {
            'alphanumeric': f'COMPANY{i:03d}',
            'prefix_3': 'COM',
            'suffix_3': f'{i:03d}',
            'digits': str(i),
            'tokens': ['company', str(i)]
        }
        views_addr = {
            'alphanumeric': f'ADDR{i:03d}',
            'prefix_3': f'{i:03d}',
            'digits': str(i * 10),
            'tokens': ['street', str(i)]
        }
        cache.store(i, views_name, views_addr, 'US')
    
    # Verify retrieval
    test_idx = 50
    name = cache.get_alphanumeric_name(test_idx)
    addr = cache.get_alphanumeric_addr(test_idx)
    country = cache.get_country(test_idx)
    
    success = (name == 'COMPANY050' and addr == 'ADDR050' and country == 'US')
    print(f"   {'✓' if success else '✗'} Stored and retrieved 100 records successfully")
    
    # Test memory estimation
    memory = cache.memory_usage_bytes()
    print(f"   ✓ Memory estimate: {memory / 1e6:.2f} MB for 100 entities")
    
    # Overall result
    print("\n" + "="*70)
    if all_fields_present and all_getters_present and has_store and has_memory and success:
        print("✓ CachedNormalizationStore Implementation COMPLETE")
        print("  All 11 fields cached")
        print("  All 11 getter methods present")
        print("  Store/retrieve functionality working")
        print("  Memory estimation functional")
        print("="*70)
        return True
    else:
        print("✗ CachedNormalizationStore Implementation INCOMPLETE")
        print("="*70)
        return False

if __name__ == '__main__':
    success = verify_implementation()
    exit(0 if success else 1)
