#!/usr/bin/env python3
"""Quick test of fast normalizer performance."""

import time
from fast_normalizer import fast_normalizer

# Create sample data
sample_texts = [
    "ABC Corporation Limited",
    "XYZ Inc.",
    "Main Street Shop",
    "Road 123 Address",
] * 25000  # 100K samples

print(f"Testing fast normalizer on {len(sample_texts):,} texts...")

start = time.time()
results = fast_normalizer.normalize_batch(sample_texts)
elapsed = time.time() - start

print(f"Results: {len(results):,} normalized views")
print(f"Time: {elapsed:.2f}s")
print(f"Speed: {len(sample_texts)/elapsed:.1f} records/sec")

# Show sample
print(f"\nSample result:")
for key, value in results[0].items():
    print(f"  {key}: {value}")
