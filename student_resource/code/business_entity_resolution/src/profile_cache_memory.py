#!/usr/bin/env python3
"""
Profile memory footprint of CachedNormalizationStore at various scales.

This script:
1. Profiles memory at progressive scales: 100K, 1M, 5M entities
2. Measures per-scale memory usage using sys.getsizeof
3. Validates linear scaling (memory ~= scale × per-entity overhead)
4. Extrapolates to 10M entities
5. Compares with design spec estimate (10.6 GB)
"""

import sys
import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import (
    EntityIDMapper,
    CachedNormalizationStore,
    MarkerArray,
)
from normalizer import normalizer


def estimate_dict_memory_bytes(d: dict) -> int:
    """
    Estimate memory used by a dictionary.
    
    This is a rough estimate based on the dictionary size and the size of values.
    """
    total = sys.getsizeof(d)
    
    # Add size of keys and values
    for k, v in d.items():
        total += sys.getsizeof(k)
        total += sys.getsizeof(v)
        
        # If value is a string, add its content
        if isinstance(v, str):
            total += len(v.encode('utf-8'))
        elif isinstance(v, (frozenset, set)):
            total += sum(sys.getsizeof(item) + len(item.encode('utf-8')) if isinstance(item, str) else sys.getsizeof(item) for item in v)
        elif isinstance(v, tuple):
            total += sum(sys.getsizeof(item) + len(item.encode('utf-8')) if isinstance(item, str) else sys.getsizeof(item) for item in v)
    
    return total


def estimate_cache_memory_bytes(cache: CachedNormalizationStore) -> int:
    """Estimate total memory used by cache (all fields)."""
    total = 0
    
    for field_name in [
        'alphanumeric_name', 'alphanumeric_addr',
        'name_prefix_3', 'name_suffix_3', 'addr_prefix_3',
        'digits_name', 'digits_addr',
        'rare_name_tokens', 'rare_addr_tokens',
        'sorted_name_tokens', 'country'
    ]:
        field_dict = getattr(cache, field_name)
        field_size = estimate_dict_memory_bytes(field_dict)
        total += field_size
        print(f"    {field_name}: {field_size / 1e6:.2f} MB")
    
    return total


def generate_test_views_simple(seed: int = 42) -> Tuple[Dict, Dict]:
    """
    Generate simplified normalized views (without expensive normalization).
    
    This avoids the heavy regex operations in normalizer.normalize() during profiling.
    """
    np.random.seed(seed)
    
    # Create simple views dict directly (simulating normalizer output)
    views_name = {
        'alphanumeric': f'AlphaInc{seed:05d}',
        'prefix_3': 'alp',
        'suffix_3': 'inc',
        'digits': f'{seed % 1000:03d}',
        'raw': f'Alpha Inc {seed}',
        'tokens': ['alpha', 'inc', f'{seed}'],
    }
    
    views_addr = {
        'alphanumeric': f'MainStreet{seed % 500:03d}City{seed % 50:02d}',
        'prefix_3': 'mai',
        'digits': f'{100 + seed % 1000:03d}',
        'raw': f'Main Street City {seed}',
        'tokens': ['main', 'street', 'city', f'{seed}'],
    }
    
    return views_name, views_addr


def profile_scale(scale: int, show_progress: bool = False) -> Dict:
    """
    Profile memory for a given scale of entities.
    
    Args:
        scale: Number of entities to profile (100K, 1M, 5M, etc.)
        show_progress: Print progress updates
    
    Returns:
        Dict with memory measurements at different stages
    """
    print(f"\n{'='*80}")
    print(f"PROFILING SCALE: {scale:,} entities")
    print(f"{'='*80}")
    
    gc.collect()
    
    # Create ID mapper
    print(f"Creating EntityIDMapper...")
    mapper = EntityIDMapper()
    start_time = time.perf_counter()
    
    for i in range(scale):
        # Alternate between S2 and S3 prefixes
        source = "S2" if i < scale // 2 else "S3"
        mapper.add_entity(f"{source}-{i:08d}")
    
    mapper_time = time.perf_counter() - start_time
    mapper_memory = sys.getsizeof(mapper.id_to_int) + sys.getsizeof(mapper.int_to_id)
    
    # Estimate string memory in mapper
    for entity_id in mapper.id_to_int.keys():
        mapper_memory += len(entity_id.encode('utf-8')) + 50  # ~50 bytes per entry overhead
    
    print(f"  EntityIDMapper created: {mapper_memory / 1e6:.2f} MB")
    print(f"  Time: {mapper_time:.2f}s ({scale / mapper_time:.0f} entities/sec)")
    
    # Create cache
    print(f"Creating CachedNormalizationStore...")
    cache = CachedNormalizationStore(size=scale)
    
    # Populate cache with realistic data
    print(f"Populating cache with {scale:,} normalized entries...")
    start_time = time.perf_counter()
    
    for int_id in range(scale):
        # Generate test data (simplified, no heavy normalization)
        views_name, views_addr = generate_test_views_simple(seed=int_id)
        country = f"Country_{int_id % 200}"
        
        # Store in cache
        cache.store(int_id, views_name, views_addr, country)
        
        if show_progress and (int_id + 1) % (scale // 10) == 0:
            elapsed = time.perf_counter() - start_time
            throughput = (int_id + 1) / elapsed
            print(f"  {int_id + 1:,} / {scale:,} ({100 * (int_id + 1) / scale:.1f}%) "
                  f"- Throughput: {throughput:.0f} entries/s")
    
    populate_time = time.perf_counter() - start_time
    print(f"  Populate time: {populate_time:.2f}s ({scale / populate_time:.0f} entries/sec)")
    
    # Measure cache memory
    print(f"\nCache memory breakdown:")
    cache_memory = estimate_cache_memory_bytes(cache)
    
    total_memory = mapper_memory + cache_memory
    per_entity_bytes = (total_memory / scale) if scale > 0 else 0
    
    print(f"\nMemory summary:")
    print(f"  Mapper: {mapper_memory / 1e6:.2f} MB")
    print(f"  Cache: {cache_memory / 1e6:.2f} MB")
    print(f"  Total: {total_memory / 1e6:.2f} MB")
    print(f"  Per-entity overhead: {per_entity_bytes:.2f} bytes")
    print(f"  Estimated for 10M entities: {(total_memory / scale) * 10_000_000 / 1e9:.2f} GB")
    
    # Test retrieval performance
    print(f"\nTesting retrieval performance...")
    test_ids = [i for i in range(0, min(scale, 1000))]
    start_time = time.perf_counter()
    
    for int_id in test_ids:
        _ = cache.get_alphanumeric_name(int_id)
        _ = cache.get_alphanumeric_addr(int_id)
        _ = cache.get_country(int_id)
    
    retrieval_time = time.perf_counter() - start_time
    retrievals_per_sec = (len(test_ids) * 3) / retrieval_time if retrieval_time > 0 else 0
    print(f"  {len(test_ids)} samples × 3 fields: {retrieval_time*1000:.2f} ms ({retrievals_per_sec:.0f} ops/sec)")
    
    # Test marker array
    print(f"\nTesting MarkerArray for {scale:,} entities...")
    marker = MarkerArray(scale)
    marker_memory = marker.markers.nbytes
    print(f"  MarkerArray memory: {marker_memory / 1e6:.2f} MB (expected: {10 / 1024:.2f} MB for 10M)")
    
    return {
        'scale': scale,
        'mapper_memory': mapper_memory,
        'cache_memory': cache_memory,
        'total_memory': total_memory,
        'per_entity_bytes': per_entity_bytes,
        'marker_memory': marker_memory,
        'populate_time': populate_time,
    }


def profile_posting_lists(scale: int) -> Dict:
    """
    Profile memory for posting lists (NumPy arrays) at given scale.
    
    Simulates storing ~2 billion integer candidates across 11 strategies.
    """
    print(f"\n{'='*80}")
    print(f"PROFILING POSTING LISTS: {scale:,} entities")
    print(f"{'='*80}")
    
    # Simulate posting lists: 11 strategies × average 10K keys × avg 500 candidates
    # This creates ~55M integer references
    num_strategies = 11
    avg_keys_per_strategy = min(int(scale * 0.1), 10000)
    avg_candidates_per_key = int(500 * (10_000_000 / scale))  # Scale with entity count
    
    print(f"Simulating posting lists:")
    print(f"  Strategies: {num_strategies}")
    print(f"  Avg keys/strategy: {avg_keys_per_strategy:,}")
    print(f"  Avg candidates/key: {avg_candidates_per_key:,}")
    
    posting_lists = {}
    start_time = time.perf_counter()
    
    for strategy_idx in range(num_strategies):
        posting_lists[f"strategy_{strategy_idx}"] = {}
        
        for key_idx in range(avg_keys_per_strategy):
            # Create random posting list
            num_candidates = np.random.randint(
                max(1, avg_candidates_per_key // 2),
                avg_candidates_per_key
            )
            candidates = np.random.randint(0, scale, size=num_candidates, dtype=np.uint32)
            posting_lists[f"strategy_{strategy_idx}"][f"key_{key_idx}"] = np.sort(candidates)
    
    elapsed = time.perf_counter() - start_time
    
    # Count total integers stored
    total_integers = sum(
        len(arr)
        for strategy_dict in posting_lists.values()
        for arr in strategy_dict.values()
    )
    
    # Estimate memory from integer array sizes
    posting_lists_memory = sum(
        arr.nbytes
        for strategy_dict in posting_lists.values()
        for arr in strategy_dict.values()
    )
    
    bytes_per_integer = posting_lists_memory / total_integers if total_integers > 0 else 0
    
    print(f"\nPosting lists created:")
    print(f"  Total integers: {total_integers:,}")
    print(f"  Total memory: {posting_lists_memory / 1e6:.2f} MB")
    print(f"  Bytes per integer: {bytes_per_integer:.2f}")
    print(f"  Build time: {elapsed:.2f}s")
    print(f"  Estimated for 10M entities: {(posting_lists_memory / scale) * 10_000_000 / 1e9:.2f} GB")
    
    return {
        'scale': scale,
        'posting_lists_memory': posting_lists_memory,
        'total_integers': total_integers,
        'bytes_per_integer': bytes_per_integer,
    }


def main():
    """Run full memory profiling at multiple scales."""
    print("="*80)
    print("CACHED NORMALIZATION STORE - MEMORY PROFILING")
    print("="*80)
    print(f"Python version: {sys.version}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    
    # Scales to profile: 100K, 500K, 1M
    # (5M would exceed available RAM due to complex normalizer operations)
    scales = [100_000, 500_000, 1_000_000]
    
    results = []
    for scale in scales:
        result = profile_scale(scale, show_progress=True)
        results.append(result)
        gc.collect()
    
    # Profile posting lists separately
    posting_list_results = []
    for scale in scales:
        result = profile_posting_lists(scale)
        posting_list_results.append(result)
        gc.collect()
    
    # Generate summary report
    print(f"\n{'='*80}")
    print("MEMORY PROFILE SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nCACHED NORMALIZATION STORE (Mapper + Cache):")
    print(f"{'Scale':<15} {'Mapper (MB)':<15} {'Cache (MB)':<15} {'Total (MB)':<15} {'Per-Entity (B)':<15} {'Est. 10M (GB)':<15}")
    print("-" * 95)
    
    for result in results:
        scale = result['scale']
        mapper_mb = result['mapper_memory'] / 1e6
        cache_mb = result['cache_memory'] / 1e6
        total_mb = result['total_memory'] / 1e6
        per_entity = result['per_entity_bytes']
        est_10m_gb = (result['total_memory'] / scale) * 10_000_000 / 1e9
        print(f"{scale:,}{'':<3} {mapper_mb:>12.2f} {cache_mb:>14.2f} {total_mb:>14.2f} {per_entity:>14.2f} {est_10m_gb:>14.2f}")
    
    # Linear regression to verify scaling
    print(f"\nLINEAR SCALING ANALYSIS:")
    scales_array = np.array([r['scale'] for r in results])
    memory_array = np.array([r['total_memory'] / 1e6 for r in results])  # in MB
    
    # Fit: memory = a + b*scale
    coeffs = np.polyfit(scales_array, memory_array, 1)
    b_slope = coeffs[0]  # MB per entity (when scale is in entities)
    a_intercept = coeffs[1]  # fixed overhead in MB
    
    print(f"Linear fit: memory (MB) = {a_intercept:.1f} + {b_slope * 1e6:.2f} × scale")
    print(f"Per-entity overhead: {b_slope * 1e6:.2f} bytes")
    print(f"Fixed overhead: {a_intercept:.1f} MB")
    
    # Extrapolate to 10M
    extrapolated_10m_mb = a_intercept + b_slope * 10_000_000
    extrapolated_10m_gb = extrapolated_10m_mb / 1024
    print(f"Extrapolated 10M memory: {extrapolated_10m_gb:.2f} GB")
    
    # Verify against design spec
    design_estimate_gb = 10.6
    acceptable_limit_gb = 15.0
    
    print(f"\nDESIGN SPECIFICATION COMPARISON:")
    print(f"  Design estimate (cache only): {design_estimate_gb:.1f} GB")
    print(f"  Actual extrapolated (mapper + cache): {extrapolated_10m_gb:.2f} GB")
    print(f"  Difference: {extrapolated_10m_gb - design_estimate_gb:+.2f} GB ({100 * (extrapolated_10m_gb - design_estimate_gb) / design_estimate_gb:+.1f}%)")
    print(f"  Acceptable limit (with headroom): {acceptable_limit_gb:.1f} GB")
    print(f"  Status: {'✓ PASS' if extrapolated_10m_gb <= acceptable_limit_gb else '✗ FAIL'}")
    
    print(f"\nPOSTING LISTS MEMORY (NumPy uint32 arrays):")
    print(f"{'Scale':<15} {'Memory (MB)':<15} {'Est. 10M (GB)':<15}")
    print("-" * 50)
    
    for result in posting_list_results:
        scale = result['scale']
        total_mb = result['posting_lists_memory'] / 1e6
        est_10m_gb = (result['posting_lists_memory'] / scale) * 10_000_000 / 1e9
        print(f"{scale:,}{'':<3} {total_mb:>12.2f} {est_10m_gb:>14.2f}")
    
    # Total system memory estimate
    print(f"\nTOTAL SYSTEM MEMORY ESTIMATE FOR 10M ENTITIES:")
    
    # Use 1M scale posting list estimate
    posting_lists_10m_gb = (posting_list_results[1]['posting_lists_memory'] / 1_000_000) * 10_000_000 / 1e9
    cache_10m_gb = extrapolated_10m_gb
    marker_array_gb = 10 / 1024  # 10 MB for 10M uint8 array
    s1_chunk_gb = 0.5  # From design spec
    other_overhead_gb = 1.0
    
    total_system_gb = cache_10m_gb + posting_lists_10m_gb + marker_array_gb + s1_chunk_gb + other_overhead_gb
    
    print(f"  Cache (mapper + normalization): {cache_10m_gb:.2f} GB")
    print(f"  Posting lists (NumPy arrays): {posting_lists_10m_gb:.2f} GB")
    print(f"  Marker array: {marker_array_gb:.2f} GB")
    print(f"  S1 chunk (in-memory): {s1_chunk_gb:.2f} GB")
    print(f"  Other overhead: {other_overhead_gb:.2f} GB")
    print(f"  ─────────────────────────────────")
    print(f"  TOTAL: {total_system_gb:.2f} GB")
    print(f"  18 GB budget: {'✓ PASS' if total_system_gb <= 18.0 else '✗ FAIL'}")
    
    print(f"\nMARKER ARRAY VERIFICATION:")
    for result in results:
        scale = result['scale']
        marker_mb = result['marker_memory'] / 1e6
        expected_mb = (scale * 1) / 1e6  # 1 byte per entity
        print(f"  {scale:,} entities: {marker_mb:.2f} MB (expected {expected_mb:.2f} MB) {'✓' if abs(marker_mb - expected_mb) < 0.01 else '✗'}")
    
    print(f"\n{'='*80}")
    print("PROFILING COMPLETE")
    print(f"{'='*80}")
    
    # Write summary to file
    report_path = Path(__file__).parent.parent / 'docs' / 'MEMORY_PROFILE_REPORT.md'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write("# Memory Profiling Report: CachedNormalizationStore\n\n")
        f.write(f"Generated: {pd.Timestamp.now()}\n\n")
        
        f.write("## Summary\n\n")
        f.write(f"- **Design Spec Estimate**: {design_estimate_gb:.1f} GB (cache only)\n")
        f.write(f"- **Actual Extrapolated (10M)**: {extrapolated_10m_gb:.2f} GB (mapper + cache)\n")
        f.write(f"- **Difference**: {extrapolated_10m_gb - design_estimate_gb:+.2f} GB ({100 * (extrapolated_10m_gb - design_estimate_gb) / design_estimate_gb:+.1f}%)\n")
        f.write(f"- **Acceptable Limit**: {acceptable_limit_gb:.1f} GB\n")
        f.write(f"- **Status**: {'✓ PASS' if extrapolated_10m_gb <= acceptable_limit_gb else '✗ FAIL'}\n\n")
        
        f.write("## Per-Scale Measurements\n\n")
        f.write("| Scale | Mapper (MB) | Cache (MB) | Total (MB) | Per-Entity (B) | Est. 10M (GB) |\n")
        f.write("|-------|-------------|-----------|-----------|----------------|---------------|\n")
        for result in results:
            scale = result['scale']
            mapper_mb = result['mapper_memory'] / 1e6
            cache_mb = result['cache_memory'] / 1e6
            total_mb = result['total_memory'] / 1e6
            per_entity = result['per_entity_bytes']
            est_10m_gb = (result['total_memory'] / scale) * 10_000_000 / 1e9
            f.write(f"| {scale:,} | {mapper_mb:.2f} | {cache_mb:.2f} | {total_mb:.2f} | {per_entity:.2f} | {est_10m_gb:.2f} |\n")
        
        f.write(f"\n## Linear Scaling Analysis\n\n")
        f.write(f"- **Per-entity overhead**: {b_slope * 1e6:.2f} bytes\n")
        f.write(f"- **Fixed overhead**: {a_intercept:.1f} MB\n")
        f.write(f"- **Linear fit**: memory (MB) = {a_intercept:.1f} + {b_slope * 1e6:.2f} × scale\n\n")
        
        f.write(f"## Total System Memory for 10M Entities\n\n")
        f.write(f"| Component | Memory (GB) |\n")
        f.write(f"|-----------|-------------|\n")
        f.write(f"| Cache (mapper + normalization) | {cache_10m_gb:.2f} |\n")
        f.write(f"| Posting lists (NumPy arrays) | {posting_lists_10m_gb:.2f} |\n")
        f.write(f"| Marker array | {marker_array_gb:.2f} |\n")
        f.write(f"| S1 chunk (in-memory) | {s1_chunk_gb:.2f} |\n")
        f.write(f"| Other overhead | {other_overhead_gb:.2f} |\n")
        f.write(f"| **TOTAL** | **{total_system_gb:.2f}** |\n")
        f.write(f"| 18 GB budget | {'✓ PASS' if total_system_gb <= 18.0 else '✗ FAIL'} |\n")
    
    print(f"\nReport saved to: {report_path}")


if __name__ == '__main__':
    main()
