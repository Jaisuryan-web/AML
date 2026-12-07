#!/usr/bin/env python3
"""
Minimal test for tasks 7-11 without full pipeline overhead.
"""

import sys
from pathlib import Path
import json
import time

# Add src to path
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))

print("Testing Task 7: Streaming with Checkpointing...")
print("=" * 80)

try:
    print("\n1. Importing compact_blocker modules...")
    from compact_blocker import EntityIDMapper, MarkerArray, CachedNormalizationStore
    print("   ✓ Core classes imported")
    
    print("\n2. Testing EntityIDMapper...")
    mapper = EntityIDMapper()
    for i in range(100):
        mapper.add_entity(f"S{i // 50 + 2}-{i:08d}")
    assert mapper.size() == 100
    print(f"   ✓ Mapper works: {mapper.size()} entities")
    
    print("\n3. Testing MarkerArray...")
    marker = MarkerArray(1000)
    import numpy as np
    marker.mark(np.array([5, 10, 15], dtype=np.uint32))
    collected = marker.collect()
    assert len(collected) == 3
    print(f"   ✓ Marker array works: collected {len(collected)} indices")
    
    print("\n4. Testing CachedNormalizationStore...")
    cache = CachedNormalizationStore(100)
    for i in range(10):
        views_name = {'alphanumeric': f'COMPANY{i:03d}', 'prefix_3': 'COM', 'suffix_3': f'{i:03d}', 'digits': str(i), 'raw': f'Company {i}', 'tokens': ['company', str(i)]}
        views_addr = {'alphanumeric': f'STREET{i:03d}', 'prefix_3': str(i)[:3], 'digits': str(i * 100), 'raw': f'Street {i}', 'tokens': ['street', str(i)]}
        cache.store(i, views_name, views_addr, 'US')
    assert cache.alphanumeric_name[0] == 'COMPANY000'
    print(f"   ✓ Cache works: stored and retrieved fields")
    
    print("\n✓ MINIMAL TEST PASSED")
    print("\nNow attempting full pipeline imports...")
    
    print("\n5. Importing CompactMultiPassBlocker...")
    from compact_blocker import CompactMultiPassBlocker
    print("   ✓ CompactMultiPassBlocker imported")
    
    print("\n6. Importing StreamingBlocker...")
    from compact_blocker import StreamingBlocker
    print("   ✓ StreamingBlocker imported")
    
    print("\n7. Importing main_pipeline...")
    from main_pipeline import EntityResolutionPipeline
    print("   ✓ EntityResolutionPipeline imported")
    
    print("\n✓ ALL IMPORTS SUCCESSFUL")
    
except Exception as e:
    print(f"\n✗ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\nTasks 7-8 foundation verified!")
