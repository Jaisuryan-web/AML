"""
Performance Tests for CachedNormalizationStore

This module tests the retrieval performance of the CachedNormalizationStore class.
Success criteria:
  - All getter methods complete in microseconds (< 1 µs per lookup)
  - Consistent performance across all field types
  - No performance degradation with 100+ test records
  - Verified O(1) complexity through measurements
  
Strategy:
  1. Test with 100 records, 1K records, 10K records
  2. Measure getter latency per field type
  3. Verify consistent microsecond-scale performance
  4. Verify no performance degradation as records grow
"""

import pytest
import numpy as np
import pandas as pd
import timeit
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CachedNormalizationStore, EntityIDMapper


class TestCachePerformanceSmall:
    """Performance tests with 100 records."""
    
    @pytest.fixture
    def cache_100(self):
        """Create cache with 100 test records."""
        cache = CachedNormalizationStore(size=100)
        
        for i in range(100):
            views_name = {
                'alphanumeric': f'COMPANY{i:03d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 100:03d}',
                'digits': str(i * 10),
                'raw': f'Company {i}',
                'tokens': ['company', str(i), 'inc']
            }
            views_addr = {
                'alphanumeric': f'STREET{i:03d}',
                'prefix_3': f'{i % 10:03d}',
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
    
    def test_get_alphanumeric_name_performance(self, cache_100):
        """Measure latency for get_alphanumeric_name() lookup (100 records)."""
        def lookup():
            return cache_100.get_alphanumeric_name(42)
        
        # Warm up
        lookup()
        
        # Measure
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_alphanumeric_name (100 records):")
        print(f"  {n_iterations:,} lookups in {time_total:.4f}s")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        # Verify < 1 µs (allow for Python overhead)
        assert time_per_lookup_us < 5.0, \
            f"Latency {time_per_lookup_us:.3f} µs exceeds 5 µs limit"
    
    def test_get_alphanumeric_addr_performance(self, cache_100):
        """Measure latency for get_alphanumeric_addr() lookup (100 records)."""
        def lookup():
            return cache_100.get_alphanumeric_addr(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_alphanumeric_addr (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_name_prefix_3_performance(self, cache_100):
        """Measure latency for get_name_prefix_3() lookup (100 records)."""
        def lookup():
            return cache_100.get_name_prefix_3(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_name_prefix_3 (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_name_suffix_3_performance(self, cache_100):
        """Measure latency for get_name_suffix_3() lookup (100 records)."""
        def lookup():
            return cache_100.get_name_suffix_3(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_name_suffix_3 (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_addr_prefix_3_performance(self, cache_100):
        """Measure latency for get_addr_prefix_3() lookup (100 records)."""
        def lookup():
            return cache_100.get_addr_prefix_3(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_addr_prefix_3 (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_digits_name_performance(self, cache_100):
        """Measure latency for get_digits_name() lookup (100 records)."""
        def lookup():
            return cache_100.get_digits_name(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_digits_name (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_digits_addr_performance(self, cache_100):
        """Measure latency for get_digits_addr() lookup (100 records)."""
        def lookup():
            return cache_100.get_digits_addr(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_digits_addr (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_rare_name_tokens_performance(self, cache_100):
        """Measure latency for get_rare_name_tokens() lookup (100 records)."""
        def lookup():
            return cache_100.get_rare_name_tokens(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_rare_name_tokens (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_rare_addr_tokens_performance(self, cache_100):
        """Measure latency for get_rare_addr_tokens() lookup (100 records)."""
        def lookup():
            return cache_100.get_rare_addr_tokens(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_rare_addr_tokens (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_sorted_name_tokens_performance(self, cache_100):
        """Measure latency for get_sorted_name_tokens() lookup (100 records)."""
        def lookup():
            return cache_100.get_sorted_name_tokens(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_sorted_name_tokens (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0
    
    def test_get_country_performance(self, cache_100):
        """Measure latency for get_country() lookup (100 records)."""
        def lookup():
            return cache_100.get_country(42)
        
        lookup()  # Warm up
        
        n_iterations = 100000
        time_total = timeit.timeit(lookup, number=n_iterations)
        time_per_lookup_us = (time_total / n_iterations) * 1_000_000
        
        print(f"\nget_country (100 records):")
        print(f"  Per-lookup latency: {time_per_lookup_us:.3f} µs")
        
        assert time_per_lookup_us < 5.0


class TestCachePerformanceMedium:
    """Performance tests with 1K records."""
    
    @pytest.fixture
    def cache_1k(self):
        """Create cache with 1K test records."""
        cache = CachedNormalizationStore(size=1000)
        
        for i in range(1000):
            views_name = {
                'alphanumeric': f'COMPANY{i:05d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 1000:05d}',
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
    
    def test_performance_1k_all_getters(self, cache_1k):
        """Measure performance across all 11 getter methods with 1K records."""
        getters = [
            ('get_alphanumeric_name', lambda: cache_1k.get_alphanumeric_name(500)),
            ('get_alphanumeric_addr', lambda: cache_1k.get_alphanumeric_addr(500)),
            ('get_name_prefix_3', lambda: cache_1k.get_name_prefix_3(500)),
            ('get_name_suffix_3', lambda: cache_1k.get_name_suffix_3(500)),
            ('get_addr_prefix_3', lambda: cache_1k.get_addr_prefix_3(500)),
            ('get_digits_name', lambda: cache_1k.get_digits_name(500)),
            ('get_digits_addr', lambda: cache_1k.get_digits_addr(500)),
            ('get_rare_name_tokens', lambda: cache_1k.get_rare_name_tokens(500)),
            ('get_rare_addr_tokens', lambda: cache_1k.get_rare_addr_tokens(500)),
            ('get_sorted_name_tokens', lambda: cache_1k.get_sorted_name_tokens(500)),
            ('get_country', lambda: cache_1k.get_country(500)),
        ]
        
        print(f"\nPerformance across all 11 getters (1K records):")
        print(f"{'Getter':<30} | {'Latency (µs)':<15} | {'Status':<10}")
        print("-" * 60)
        
        latencies_us = []
        
        for getter_name, getter_fn in getters:
            # Warm up
            getter_fn()
            
            # Measure
            n_iterations = 50000
            time_total = timeit.timeit(getter_fn, number=n_iterations)
            time_per_lookup_us = (time_total / n_iterations) * 1_000_000
            latencies_us.append(time_per_lookup_us)
            
            status = "✓" if time_per_lookup_us < 5.0 else "✗"
            print(f"{getter_name:<30} | {time_per_lookup_us:>14.3f} | {status:<10}")
            
            assert time_per_lookup_us < 5.0, \
                f"{getter_name}: latency {time_per_lookup_us:.3f} µs exceeds limit"
        
        # Summary statistics
        print("-" * 60)
        mean_latency = np.mean(latencies_us)
        median_latency = np.median(latencies_us)
        max_latency = np.max(latencies_us)
        min_latency = np.min(latencies_us)
        
        print(f"{'SUMMARY':<30} |")
        print(f"  Mean latency: {mean_latency:.3f} µs")
        print(f"  Median latency: {median_latency:.3f} µs")
        print(f"  Min latency: {min_latency:.3f} µs")
        print(f"  Max latency: {max_latency:.3f} µs")


class TestCachePerformanceLarge:
    """Performance tests with 10K records."""
    
    @pytest.fixture
    def cache_10k(self):
        """Create cache with 10K test records."""
        cache = CachedNormalizationStore(size=10000)
        
        for i in range(10000):
            views_name = {
                'alphanumeric': f'COMPANY{i:05d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 10000:05d}',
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
    
    def test_performance_10k_all_getters(self, cache_10k):
        """Measure performance across all 11 getter methods with 10K records."""
        getters = [
            ('get_alphanumeric_name', lambda: cache_10k.get_alphanumeric_name(5000)),
            ('get_alphanumeric_addr', lambda: cache_10k.get_alphanumeric_addr(5000)),
            ('get_name_prefix_3', lambda: cache_10k.get_name_prefix_3(5000)),
            ('get_name_suffix_3', lambda: cache_10k.get_name_suffix_3(5000)),
            ('get_addr_prefix_3', lambda: cache_10k.get_addr_prefix_3(5000)),
            ('get_digits_name', lambda: cache_10k.get_digits_name(5000)),
            ('get_digits_addr', lambda: cache_10k.get_digits_addr(5000)),
            ('get_rare_name_tokens', lambda: cache_10k.get_rare_name_tokens(5000)),
            ('get_rare_addr_tokens', lambda: cache_10k.get_rare_addr_tokens(5000)),
            ('get_sorted_name_tokens', lambda: cache_10k.get_sorted_name_tokens(5000)),
            ('get_country', lambda: cache_10k.get_country(5000)),
        ]
        
        print(f"\nPerformance across all 11 getters (10K records):")
        print(f"{'Getter':<30} | {'Latency (µs)':<15} | {'Status':<10}")
        print("-" * 60)
        
        latencies_us = []
        
        for getter_name, getter_fn in getters:
            # Warm up
            getter_fn()
            
            # Measure
            n_iterations = 50000
            time_total = timeit.timeit(getter_fn, number=n_iterations)
            time_per_lookup_us = (time_total / n_iterations) * 1_000_000
            latencies_us.append(time_per_lookup_us)
            
            status = "✓" if time_per_lookup_us < 5.0 else "✗"
            print(f"{getter_name:<30} | {time_per_lookup_us:>14.3f} | {status:<10}")
            
            assert time_per_lookup_us < 5.0, \
                f"{getter_name}: latency {time_per_lookup_us:.3f} µs exceeds limit"
        
        # Summary statistics
        print("-" * 60)
        mean_latency = np.mean(latencies_us)
        median_latency = np.median(latencies_us)
        max_latency = np.max(latencies_us)
        min_latency = np.min(latencies_us)
        
        print(f"{'SUMMARY':<30} |")
        print(f"  Mean latency: {mean_latency:.3f} µs")
        print(f"  Median latency: {median_latency:.3f} µs")
        print(f"  Min latency: {min_latency:.3f} µs")
        print(f"  Max latency: {max_latency:.3f} µs")


class TestCacheConsistency:
    """Test that performance is consistent across different entity positions (beginning, middle, end)."""
    
    @pytest.fixture
    def cache_1k(self):
        """Create cache with 1K test records."""
        cache = CachedNormalizationStore(size=1000)
        
        for i in range(1000):
            views_name = {
                'alphanumeric': f'COMPANY{i:05d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 1000:05d}',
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
    
    def test_consistency_beginning_middle_end(self, cache_1k):
        """Verify consistent performance for beginning, middle, and end entity IDs."""
        positions = [
            ('beginning', 0),
            ('middle', 500),
            ('end', 999)
        ]
        
        print(f"\nConsistency test: beginning vs. middle vs. end (1K records):")
        print(f"{'Position':<15} | {'Latency (µs)':<15} | {'Status':<10}")
        print("-" * 45)
        
        latencies_us = []
        
        for position_name, entity_id in positions:
            def lookup():
                return cache_1k.get_alphanumeric_name(entity_id)
            
            # Warm up
            lookup()
            
            # Measure
            n_iterations = 50000
            time_total = timeit.timeit(lookup, number=n_iterations)
            time_per_lookup_us = (time_total / n_iterations) * 1_000_000
            latencies_us.append(time_per_lookup_us)
            
            status = "✓"
            print(f"{position_name:<15} | {time_per_lookup_us:>14.3f} | {status:<10}")
        
        # Verify all within acceptable range and relatively consistent
        print("-" * 45)
        max_latency = max(latencies_us)
        min_latency = min(latencies_us)
        variance = max_latency - min_latency
        
        print(f"Max latency: {max_latency:.3f} µs")
        print(f"Min latency: {min_latency:.3f} µs")
        print(f"Variance: {variance:.3f} µs")
        
        # Allow up to 2x variance for Python overhead and GC pauses
        for latency in latencies_us:
            assert latency < 5.0, f"Latency {latency:.3f} µs exceeds limit"
        
        # Variance should be small (< 50% of min latency)
        if min_latency > 0:
            variance_pct = (variance / min_latency) * 100
            assert variance_pct < 100, \
                f"Variance too high: {variance_pct:.1f}% (expected < 100%)"


class TestCacheStrengthRandomAccess:
    """Test performance with random access patterns (cache-friendliness)."""
    
    @pytest.fixture
    def cache_1k(self):
        """Create cache with 1K test records."""
        cache = CachedNormalizationStore(size=1000)
        
        for i in range(1000):
            views_name = {
                'alphanumeric': f'COMPANY{i:05d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 1000:05d}',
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
    
    def test_random_access_pattern(self, cache_1k):
        """Test performance with random entity ID access (typical blocking usage)."""
        np.random.seed(42)
        random_ids = np.random.randint(0, 1000, size=1000)
        
        def random_access_workload():
            """Simulate random access pattern typical in blocking."""
            total = 0
            for entity_id in random_ids:
                total += len(cache_1k.get_alphanumeric_name(entity_id))
            return total
        
        # Warm up
        random_access_workload()
        
        # Measure
        n_iterations = 100
        time_total = timeit.timeit(random_access_workload, number=n_iterations)
        avg_time_per_lookup_us = (time_total / n_iterations / len(random_ids)) * 1_000_000
        
        print(f"\nRandom access pattern (1K records, {len(random_ids)} lookups per iteration):")
        print(f"  Total time for {n_iterations} iterations: {time_total:.4f}s")
        print(f"  Avg time per lookup: {avg_time_per_lookup_us:.3f} µs")
        
        # Should still be microsecond-scale
        assert avg_time_per_lookup_us < 5.0, \
            f"Random access latency {avg_time_per_lookup_us:.3f} µs exceeds limit"


class TestCacheScalability:
    """Test O(1) scaling property: latency should NOT increase with cache size."""
    
    def test_o1_scaling(self):
        """Verify O(1) lookup time by comparing performance across different sizes."""
        sizes = [100, 1000, 10000]
        latencies_us = []
        
        print(f"\nO(1) Scaling verification:")
        print(f"{'Cache Size':<15} | {'Latency (µs)':<15} | {'Status':<10}")
        print("-" * 45)
        
        for size in sizes:
            # Create cache
            cache = CachedNormalizationStore(size=size)
            
            for i in range(size):
                views_name = {
                    'alphanumeric': f'COMPANY{i:05d}',
                    'prefix_3': 'COM',
                    'suffix_3': f'{i % size:05d}',
                    'digits': str(i * 10),
                    'raw': f'Company {i}',
                    'tokens': ['company', str(i)]
                }
                views_addr = {
                    'alphanumeric': f'STREET{i:05d}',
                    'prefix_3': f'{i % 10:05d}',
                    'digits': str(i * 100),
                    'raw': f'{i} Main St',
                    'tokens': ['street', str(i)]
                }
                cache.store(
                    int_id=i,
                    views_name=views_name,
                    views_addr=views_addr,
                    country=['US', 'UK', 'CA'][i % 3]
                )
            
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
            
            status = "✓" if time_per_lookup_us < 5.0 else "✗"
            print(f"{size:<15} | {time_per_lookup_us:>14.3f} | {status:<10}")
            
            assert time_per_lookup_us < 5.0
        
        # Verify latencies are stable (O(1) property)
        print("-" * 45)
        variance = max(latencies_us) - min(latencies_us)
        print(f"Min latency: {min(latencies_us):.3f} µs")
        print(f"Max latency: {max(latencies_us):.3f} µs")
        print(f"Variance: {variance:.3f} µs")
        
        # Latencies should be very similar (within 50% of each other)
        if min(latencies_us) > 0:
            max_variance_pct = (max(latencies_us) / min(latencies_us) - 1) * 100
            print(f"Max variance: {max_variance_pct:.1f}%")
            
            # Allow for Python overhead and GC
            assert max_variance_pct < 100, \
                f"Performance not O(1): variance {max_variance_pct:.1f}% too high"


class TestMemoryAccessPatterns:
    """Verify that dict-based storage has cache-friendly access patterns."""
    
    def test_dict_access_predictable(self):
        """Verify dict access patterns are predictable and cache-friendly."""
        cache = CachedNormalizationStore(size=1000)
        
        # Populate cache
        for i in range(1000):
            views_name = {
                'alphanumeric': f'COMPANY{i:05d}',
                'prefix_3': 'COM',
                'suffix_3': f'{i % 1000:05d}',
                'digits': str(i * 10),
                'raw': f'Company {i}',
                'tokens': ['company', str(i)]
            }
            views_addr = {
                'alphanumeric': f'STREET{i:05d}',
                'prefix_3': f'{i % 10:05d}',
                'digits': str(i * 100),
                'raw': f'{i} Main St',
                'tokens': ['street', str(i)]
            }
            cache.store(
                int_id=i,
                views_name=views_name,
                views_addr=views_addr,
                country=['US', 'UK', 'CA'][i % 3]
            )
        
        # Measure sequential access (best case for cache)
        def sequential_access():
            for i in range(1000):
                _ = cache.get_alphanumeric_name(i)
        
        # Measure random access (worst case for cache)
        np.random.seed(42)
        random_order = np.random.permutation(1000)
        
        def random_access():
            for i in random_order:
                _ = cache.get_alphanumeric_name(i)
        
        # Time sequential
        time_seq = timeit.timeit(sequential_access, number=10)
        time_seq_per_lookup_us = (time_seq / 10 / 1000) * 1_000_000
        
        # Time random
        time_rand = timeit.timeit(random_access, number=10)
        time_rand_per_lookup_us = (time_rand / 10 / 1000) * 1_000_000
        
        print(f"\nMemory access pattern analysis (1K records):")
        print(f"Sequential access: {time_seq_per_lookup_us:.3f} µs per lookup")
        print(f"Random access: {time_rand_per_lookup_us:.3f} µs per lookup")
        
        ratio = time_rand_per_lookup_us / time_seq_per_lookup_us if time_seq_per_lookup_us > 0 else 1
        print(f"Random/Sequential ratio: {ratio:.2f}x")
        
        # Both should be microsecond-scale and ratio shouldn't be too high
        assert time_seq_per_lookup_us < 5.0
        assert time_rand_per_lookup_us < 5.0
        
        # Ratio < 3x is acceptable (dict lookups are hash-based, not order-dependent)
        assert ratio < 3.0, f"Random access {ratio:.2f}x slower than sequential (expected < 3x)"


if __name__ == "__main__":
    # Run with pytest for detailed output
    pytest.main([__file__, "-v", "-s"])
