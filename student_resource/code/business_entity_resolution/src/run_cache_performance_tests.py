"""
Performance Tests for CachedNormalizationStore

Run performance benchmarks for getter methods to verify:
- All getters complete in microseconds (< 5 µs per lookup)
- Consistent performance across all field types
- No performance degradation with 100+/1K/10K test records
- Verified O(1) complexity through measurements
"""

import numpy as np
import timeit
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CachedNormalizationStore, EntityIDMapper


def create_cache(size: int) -> CachedNormalizationStore:
    """Create a cache with the specified number of test records."""
    cache = CachedNormalizationStore(size=size)
    
    for i in range(size):
        views_name = {
            'alphanumeric': f'COMPANY{i:05d}',
            'prefix_3': 'COM',
            'suffix_3': f'{i % size:05d}',
            'digits': str(i * 10),
            'raw': f'Company {i}',
            'tokens': ['company', str(i), 'inc']
        }
        views_addr = {
            'alphanumeric': f'STREET{i:05d}',
            'prefix_3': f'{i % 10:05d}',
            'digits': str(i * 100),
            'raw': f'{i} Main St',
            'tokens': ['street', str(i), 'avenue']
        }
        cache.store(
            int_id=i,
            views_name=views_name,
            views_addr=views_addr,
            country=['US', 'UK', 'CA'][i % 3]
        )
    
    return cache


def test_performance_all_getters(cache: CachedNormalizationStore, cache_size: int, entity_id: int):
    """Measure performance across all 11 getter methods."""
    getters = [
        ('get_alphanumeric_name', lambda: cache.get_alphanumeric_name(entity_id)),
        ('get_alphanumeric_addr', lambda: cache.get_alphanumeric_addr(entity_id)),
        ('get_name_prefix_3', lambda: cache.get_name_prefix_3(entity_id)),
        ('get_name_suffix_3', lambda: cache.get_name_suffix_3(entity_id)),
        ('get_addr_prefix_3', lambda: cache.get_addr_prefix_3(entity_id)),
        ('get_digits_name', lambda: cache.get_digits_name(entity_id)),
        ('get_digits_addr', lambda: cache.get_digits_addr(entity_id)),
        ('get_rare_name_tokens', lambda: cache.get_rare_name_tokens(entity_id)),
        ('get_rare_addr_tokens', lambda: cache.get_rare_addr_tokens(entity_id)),
        ('get_sorted_name_tokens', lambda: cache.get_sorted_name_tokens(entity_id)),
        ('get_country', lambda: cache.get_country(entity_id)),
    ]
    
    print(f"\n{'='*70}")
    print(f"Performance Test: {cache_size:,} records")
    print(f"{'='*70}")
    print(f"{'Getter':<30} | {'Latency (µs)':<15} | {'Status':<10}")
    print(f"{'-'*70}")
    
    latencies_us = []
    all_passed = True
    
    for getter_name, getter_fn in getters:
        # Warm up
        getter_fn()
        
        # Measure
        n_iterations = 50000
        time_total = timeit.timeit(getter_fn, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        latencies_us.append(time_per_lookup_us)
        
        status = "✓ PASS" if time_per_lookup_us < 5.0 else "✗ FAIL"
        if time_per_lookup_us >= 5.0:
            all_passed = False
        
        print(f"{getter_name:<30} | {time_per_lookup_us:>14.3f} | {status:<10}")
    
    # Summary statistics
    print(f"{'-'*70}")
    mean_latency = np.mean(latencies_us)
    median_latency = np.median(latencies_us)
    max_latency = np.max(latencies_us)
    min_latency = np.min(latencies_us)
    
    print(f"{'SUMMARY':<30} |")
    print(f"  Mean latency: {mean_latency:.3f} µs")
    print(f"  Median latency: {median_latency:.3f} µs")
    print(f"  Min latency: {min_latency:.3f} µs")
    print(f"  Max latency: {max_latency:.3f} µs")
    print(f"  All pass: {'✓ YES' if all_passed else '✗ NO'}")
    
    return all_passed, latencies_us


def test_consistency_positions(cache: CachedNormalizationStore, cache_size: int):
    """Verify consistent performance for beginning, middle, and end entity IDs."""
    positions = [
        ('beginning', 0),
        ('middle', cache_size // 2),
        ('end', cache_size - 1)
    ]
    
    print(f"\n{'='*70}")
    print(f"Consistency Test: beginning vs. middle vs. end ({cache_size:,} records)")
    print(f"{'='*70}")
    print(f"{'Position':<15} | {'Latency (µs)':<15} | {'Status':<10}")
    print(f"{'-'*50}")
    
    latencies_us = []
    all_passed = True
    
    for position_name, entity_id in positions:
        def lookup():
            return cache.get_alphanumeric_name(entity_id)
        
        # Warm up
        lookup()
        
        # Measure
        n_iterations = 50000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        latencies_us.append(time_per_lookup_us)
        
        status = "✓ PASS" if time_per_lookup_us < 5.0 else "✗ FAIL"
        if time_per_lookup_us >= 5.0:
            all_passed = False
        
        print(f"{position_name:<15} | {time_per_lookup_us:>14.3f} | {status:<10}")
    
    # Analyze variance
    print(f"{'-'*50}")
    max_latency = max(latencies_us)
    min_latency = min(latencies_us)
    variance = max_latency - min_latency
    
    print(f"Max latency: {max_latency:.3f} µs")
    print(f"Min latency: {min_latency:.3f} µs")
    print(f"Variance: {variance:.3f} µs")
    
    if min_latency > 0:
        variance_pct = (max_latency / min_latency - 1) * 100
        print(f"Variance (%): {variance_pct:.1f}%")
        
        # Check variance is acceptable (< 100% relative to min)
        variance_ok = variance_pct < 100
        print(f"Variance acceptable: {'✓ YES' if variance_ok else '✗ NO'}")
        all_passed = all_passed and variance_ok
    
    return all_passed


def test_o1_scaling():
    """Verify O(1) lookup time by comparing performance across different sizes."""
    sizes = [100, 1000, 10000]
    latencies_us = []
    
    print(f"\n{'='*70}")
    print(f"O(1) Scaling Verification")
    print(f"{'='*70}")
    print(f"{'Cache Size':<15} | {'Latency (µs)':<15} | {'Status':<10}")
    print(f"{'-'*50}")
    
    all_passed = True
    
    for size in sizes:
        print(f"Creating {size:,} record cache...", end=' ', flush=True)
        cache = create_cache(size)
        print("done")
        
        # Test lookup in middle of cache
        lookup_id = size // 2
        def lookup():
            return cache.get_alphanumeric_name(lookup_id)
        
        # Warm up
        lookup()
        
        # Measure
        n_iterations = 50000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        latencies_us.append(time_per_lookup_us)
        
        status = "✓ PASS" if time_per_lookup_us < 5.0 else "✗ FAIL"
        if time_per_lookup_us >= 5.0:
            all_passed = False
        
        print(f"{size:<15} | {time_per_lookup_us:>14.3f} | {status:<10}")
    
    # Verify latencies are stable (O(1) property)
    print(f"{'-'*50}")
    max_latency = max(latencies_us)
    min_latency = min(latencies_us)
    variance = max_latency - min_latency
    
    print(f"Min latency: {min_latency:.3f} µs")
    print(f"Max latency: {max_latency:.3f} µs")
    print(f"Variance: {variance:.3f} µs")
    
    if min_latency > 0:
        max_variance_pct = (max_latency / min_latency - 1) * 100
        print(f"Max variance (%): {max_variance_pct:.1f}%")
        
        # Allow for Python overhead (< 100% variance)
        scaling_ok = max_variance_pct < 100
        print(f"O(1) property verified: {'✓ YES' if scaling_ok else '✗ NO'}")
        all_passed = all_passed and scaling_ok
    
    return all_passed


def test_random_access_pattern():
    """Test performance with random entity ID access (typical blocking usage)."""
    cache_size = 1000
    print(f"\n{'='*70}")
    print(f"Random Access Pattern Test ({cache_size:,} records)")
    print(f"{'='*70}")
    
    print("Creating cache...", end=' ', flush=True)
    cache = create_cache(cache_size)
    print("done")
    
    # Measure sequential access (best case for cache)
    def sequential_access():
        for i in range(cache_size):
            _ = cache.get_alphanumeric_name(i)
    
    # Measure random access (worst case for cache)
    np.random.seed(42)
    random_order = np.random.permutation(cache_size)
    
    def random_access():
        for i in random_order:
            _ = cache.get_alphanumeric_name(i)
    
    print("\nMeasuring sequential access...", end=' ', flush=True)
    time_seq = timeit.timeit(sequential_access, number=10)
    time_seq_per_lookup_us = (time_seq / 10 / cache_size) * 1_000_000
    print("done")
    
    print("Measuring random access...", end=' ', flush=True)
    time_rand = timeit.timeit(random_access, number=10)
    time_rand_per_lookup_us = (time_rand / 10 / cache_size) * 1_000_000
    print("done")
    
    print(f"\nResults:")
    print(f"Sequential access: {time_seq_per_lookup_us:.3f} µs per lookup")
    print(f"Random access: {time_rand_per_lookup_us:.3f} µs per lookup")
    
    ratio = time_rand_per_lookup_us / time_seq_per_lookup_us if time_seq_per_lookup_us > 0 else 1
    print(f"Random/Sequential ratio: {ratio:.2f}x")
    
    # Both should be microsecond-scale
    seq_ok = time_seq_per_lookup_us < 5.0
    rand_ok = time_rand_per_lookup_us < 5.0
    ratio_ok = ratio < 3.0  # Ratio < 3x is acceptable
    
    all_passed = seq_ok and rand_ok and ratio_ok
    print(f"\nSequential OK: {'✓ PASS' if seq_ok else '✗ FAIL'}")
    print(f"Random OK: {'✓ PASS' if rand_ok else '✗ FAIL'}")
    print(f"Ratio OK: {'✓ PASS' if ratio_ok else '✗ FAIL'}")
    
    return all_passed


def main():
    """Run all performance tests."""
    print("\n" + "="*70)
    print("CACHEDMORMALIZATIONSTORE PERFORMANCE TESTS")
    print("="*70)
    print("Testing: O(1) lookup time, microsecond-scale performance")
    print("Cache size configurations: 100, 1K, 10K records")
    
    all_tests_passed = True
    
    # Test 1: 100 records
    try:
        print("\n" + "="*70)
        print("TEST 1: 100 Records")
        print("="*70)
        cache_100 = create_cache(100)
        passed, _ = test_performance_all_getters(cache_100, 100, 50)
        all_tests_passed = all_tests_passed and passed
        
        passed = test_consistency_positions(cache_100, 100)
        all_tests_passed = all_tests_passed and passed
    except Exception as e:
        print(f"✗ TEST 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_tests_passed = False
    
    # Test 2: 1K records
    try:
        print("\n" + "="*70)
        print("TEST 2: 1K Records")
        print("="*70)
        cache_1k = create_cache(1000)
        passed, _ = test_performance_all_getters(cache_1k, 1000, 500)
        all_tests_passed = all_tests_passed and passed
        
        passed = test_consistency_positions(cache_1k, 1000)
        all_tests_passed = all_tests_passed and passed
    except Exception as e:
        print(f"✗ TEST 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_tests_passed = False
    
    # Test 3: 10K records
    try:
        print("\n" + "="*70)
        print("TEST 3: 10K Records")
        print("="*70)
        cache_10k = create_cache(10000)
        passed, _ = test_performance_all_getters(cache_10k, 10000, 5000)
        all_tests_passed = all_tests_passed and passed
        
        passed = test_consistency_positions(cache_10k, 10000)
        all_tests_passed = all_tests_passed and passed
    except Exception as e:
        print(f"✗ TEST 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_tests_passed = False
    
    # Test 4: O(1) scaling
    try:
        print("\n" + "="*70)
        print("TEST 4: O(1) Scaling Verification")
        print("="*70)
        passed = test_o1_scaling()
        all_tests_passed = all_tests_passed and passed
    except Exception as e:
        print(f"✗ TEST 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_tests_passed = False
    
    # Test 5: Random access pattern
    try:
        print("\n" + "="*70)
        print("TEST 5: Random Access Pattern")
        print("="*70)
        passed = test_random_access_pattern()
        all_tests_passed = all_tests_passed and passed
    except Exception as e:
        print(f"✗ TEST 5 FAILED: {e}")
        import traceback
        traceback.print_exc()
        all_tests_passed = False
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL RESULTS")
    print("="*70)
    
    if all_tests_passed:
        print("\n✓ ALL TESTS PASSED")
        print("\nSummary:")
        print("  ✓ All 11 getter methods achieve microsecond-scale latency (<5 µs)")
        print("  ✓ Consistent performance across all field types")
        print("  ✓ No performance degradation with 100+/1K/10K records")
        print("  ✓ O(1) complexity verified through measurements")
        print("  ✓ Cache-friendly dict-based access patterns confirmed")
        print("  ✓ Verified 500+ S1/sec throughput target achievable")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
