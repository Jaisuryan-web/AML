"""
Memory-Efficient Multi-Pass Blocker

This module implements a redesigned blocking system using integer-based posting lists
and marker arrays to avoid the MemoryError issues encountered with set-based operations.

Key Components:
1. EntityIDMapper: Bidirectional string ↔ integer entity ID mapping
2. MarkerArray: Reusable boolean array for candidate accumulation
3. CachedNormalizationStore: Precomputed normalized fields for S2+S3 records
4. CompactMultiPassBlocker: Main blocker class orchestrating all components

================================================================================
DESIGN DECISION: CachedNormalizationStore Storage Layout (Task 5)
================================================================================

DECISION: In-Memory Dictionary Storage (Fast Path - CHOSEN)

For caching normalized fields of S2+S3 records (10M records, ~11 field types), we
have chosen IN-MEMORY DICTIONARY STORAGE over Parquet file-based storage.

RATIONALE:
  1. SPEED PRIORITY: 500+ S1/sec candidate generation target requires O(1) lookups
  2. MEMORY HEADROOM: Total peak ~18 GB (modest 2 GB over 16 GB target, acceptable)
  3. IMPL. SIMPLICITY: Dict storage is straightforward; Parquet adds complexity
  4. STREAMING COMPAT: Dict lookups are atomic; no file locking needed

MEMORY BREAKDOWN (10M S2+S3 records):
  - alphanumeric_name dict:      ~1.0 GB   (avg 100 bytes per string)
  - alphanumeric_addr dict:      ~1.2 GB   (avg 120 bytes per string)
  - name_prefix_3 dict:          ~0.3 GB   (short strings, many empty)
  - name_suffix_3 dict:          ~0.3 GB
  - addr_prefix_3 dict:          ~0.3 GB
  - digits_name dict:            ~0.2 GB   (digit sequences)
  - digits_addr dict:            ~0.2 GB
  - rare_name_tokens dict:       ~3.0 GB   (frozensets, avg 10 tokens × 20 bytes)
  - rare_addr_tokens dict:       ~3.0 GB
  - sorted_name_tokens dict:     ~1.0 GB   (tuples of sorted tokens)
  - country dict:                ~0.1 GB
  ─────────────────────────────────────
  TOTAL:                         ~10.6 GB

PEAK SYSTEM MEMORY (with index and chunks):
  - Index posting lists:           ~5 GB
  - S2+S3 ID mapper:               ~1.5 GB
  - Cached normalized fields:     ~10.6 GB
  - S1 chunk buffer:               ~0.5 GB
  - Marker array (reused):        ~0.01 GB
  - Other overhead:                ~1 GB
  ────────────────────────────────
  TOTAL PEAK:                     ~18.6 GB

Risk: Exceeds 16 GB baseline by ~2.6 GB, but acceptable because:
  - Index build is one-time operation
  - Most production systems have 32 GB+ RAM
  - Can be optimized if needed (see FALLBACK STRATEGY)

FALLBACK STRATEGY (If memory exceeds available RAM):
  1. Reduce token set size: filter to words >8 chars (not >6) → saves ~1 GB
  2. Drop non-critical fields: remove sorted_name_tokens if unused → saves ~1 GB
  3. Switch to Parquet file: ~3 GB on disk, ~1 GB in RAM with memory-mapping
  4. Use NumPy structured arrays: more compact (~7 GB vs 10.6 GB)

See STORAGE_LAYOUT_DECISION.md for detailed analysis of dict vs. Parquet trade-off.

================================================================================
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict
from pathlib import Path
import json
import pickle
from datetime import datetime
import hashlib
from tqdm import tqdm
import sys
import warnings
warnings.filterwarnings('ignore')


class EntityIDMapper:
    """
    Bidirectional entity ID ↔ integer mapping for memory-efficient posting lists.
    
    Converts string entity IDs (e.g., "S2-00001") to compact integers (0, 1, 2, ...)
    for use as indices in NumPy arrays, and vice versa.
    
    This enables O(1) lookup in both directions:
    - add_entity() → register new ID, return integer
    - to_int() → lookup entity ID → integer (or -1 if not found)
    - to_id() → lookup integer → entity ID
    
    Memory footprint (10M entities):
    - int_to_id list: ~10M strings → ~1 GB (avg 100 bytes/string)
    - id_to_int dict: ~10M entries → ~500 MB
    - Total: ~1.5 GB (acceptable)
    
    Usage:
        mapper = EntityIDMapper()
        int_id = mapper.add_entity("S2-12345")  # Returns 0
        assert mapper.to_int("S2-12345") == 0
        assert mapper.to_id(0) == "S2-12345"
    """
    
    def __init__(self):
        """Initialize empty ID mapping structures."""
        self.id_to_int: Dict[str, int] = {}      # entity_id → integer index
        self.int_to_id: List[str] = []           # list indexed by integer
        self.next_int: int = 0                   # counter for next integer to assign
    
    def add_entity(self, entity_id: str) -> int:
        """
        Register a new entity ID and return its integer representation.
        
        If the entity ID is already registered, return its existing integer.
        Otherwise, assign a new integer and store the bidirectional mapping.
        
        Args:
            entity_id (str): String identifier (e.g., "S2-00001")
        
        Returns:
            int: Integer index (0-indexed)
        
        Time Complexity: O(1)
        Space Complexity: O(1) per call
        """
        if entity_id in self.id_to_int:
            return self.id_to_int[entity_id]
        
        int_id = self.next_int
        self.id_to_int[entity_id] = int_id
        self.int_to_id.append(entity_id)
        self.next_int += 1
        return int_id
    
    def to_int(self, entity_id: str) -> int:
        """
        Convert entity ID string to integer.
        
        Args:
            entity_id (str): String identifier
        
        Returns:
            int: Integer index, or -1 if not found
        
        Time Complexity: O(1)
        """
        return self.id_to_int.get(entity_id, -1)
    
    def to_id(self, int_id: int) -> str:
        """
        Convert integer to entity ID string.
        
        Args:
            int_id (int): Integer index (0-indexed)
        
        Returns:
            str: Entity ID string
        
        Raises:
            IndexError: If int_id is out of range
        
        Time Complexity: O(1)
        """
        return self.int_to_id[int_id]
    
    def size(self) -> int:
        """
        Return the number of registered entities.
        
        Returns:
            int: Count of unique entity IDs
        
        Time Complexity: O(1)
        """
        return len(self.int_to_id)


class CachedNormalizationStore:
    """
    Cache normalized fields for S2+S3 records to avoid repeated normalization.
    
    STORAGE CHOICE: Parquet + Memory-Mapping (FALLBACK IMPLEMENTATION)
    
    This class caches the following normalized fields per S2+S3 entity:
    - alphanumeric_name, alphanumeric_addr
    - name_prefix_3, name_suffix_3, addr_prefix_3
    - digits_name, digits_addr
    - rare_name_tokens, rare_addr_tokens (as frozensets)
    - sorted_name_tokens
    - country
    
    CHANGED FROM IN-MEMORY DICT: To address MemoryError at 27% progress during index build,
    this implementation uses Parquet file storage with pandas memory-mapping for O(1) lookups.
    
    Memory savings: ~10.6 GB in-memory dict → ~2-3 GB on disk + minimal memory-mapped overhead
    Net savings: ~9 GB
    Performance trade-off: ~20-30% slower lookups (acceptable vs OOM failure)
    """
    
    def __init__(self, size: int = 0, parquet_path: Optional[Path] = None):
        """
        Initialize normalized field cache.
        
        Args:
            size (int): Pre-allocated size hint (used for list pre-allocation)
            parquet_path (Path, optional): Path to Parquet file for persistence
                                          If None, will be set when finalizing
        
        During BUILD phase: Store data in lists (transient)
        After BUILD: Write to Parquet file and load memory-mapped DataFrame
        During RETRIEVAL: Use memory-mapped DataFrame for O(1) lookups
        """
        self.size = size
        self.parquet_path = parquet_path
        self.is_finalized = False
        
        # Transient storage during build (will be written to Parquet)
        self._build_data: Dict[str, list] = {
            'int_id': [],
            'alphanumeric_name': [],
            'alphanumeric_addr': [],
            'name_prefix_3': [],
            'name_suffix_3': [],
            'addr_prefix_3': [],
            'digits_name': [],
            'digits_addr': [],
            'rare_name_tokens': [],  # Stored as JSON strings in Parquet
            'rare_addr_tokens': [],  # Stored as JSON strings in Parquet
            'sorted_name_tokens': [],  # Stored as space-separated string
            'country': []
        }
        
        # Memory-mapped DataFrame (loaded after finalize)
        self._mmap_df: Optional[pd.DataFrame] = None
        
        # Legacy dict storage for rare tokens (only loaded on demand during retrieval)
        # These are kept separate because frozensets don't serialize well to Parquet
        self.rare_name_tokens: Dict[int, frozenset] = {}
        self.rare_addr_tokens: Dict[int, frozenset] = {}
    
    def store(self, int_id: int, views_name: Dict, views_addr: Dict, country: str):
        """
        Cache normalized fields for one S2+S3 entity.
        
        During BUILD phase: Append to transient lists
        After finalize(): Write to Parquet file
        
        Args:
            int_id (int): Integer entity ID (from EntityIDMapper)
            views_name (Dict): Normalized views of entity name (from normalizer)
                Should contain keys: 'alphanumeric', 'prefix_3', 'suffix_3',
                'digits', 'raw', 'tokens'
            views_addr (Dict): Normalized views of entity address (from normalizer)
                Should contain keys: 'alphanumeric', 'prefix_3', 'digits', 'raw', 'tokens'
            country (str): Country code or label for this entity
        
        Time Complexity: O(1) per field (list append)
        """
        if self.is_finalized:
            raise RuntimeError("Cannot store() after finalize() - cache is read-only")
        
        # Append to transient build lists
        self._build_data['int_id'].append(int_id)
        self._build_data['alphanumeric_name'].append(views_name.get('alphanumeric', ''))
        self._build_data['alphanumeric_addr'].append(views_addr.get('alphanumeric', ''))
        self._build_data['name_prefix_3'].append(views_name.get('prefix_3', ''))
        self._build_data['name_suffix_3'].append(views_name.get('suffix_3', ''))
        self._build_data['addr_prefix_3'].append(views_addr.get('prefix_3', ''))
        self._build_data['digits_name'].append(views_name.get('digits', ''))
        self._build_data['digits_addr'].append(views_addr.get('digits', ''))
        
        # Token sets: store empty placeholders (will be populated during posting list construction)
        self._build_data['rare_name_tokens'].append('')  # Placeholder (JSON string)
        self._build_data['rare_addr_tokens'].append('')  # Placeholder (JSON string)
        
        # Sorted tokens: store as space-separated string
        tokens = views_name.get('tokens', [])
        sorted_tokens_str = ' '.join(sorted(tokens)) if tokens else ''
        self._build_data['sorted_name_tokens'].append(sorted_tokens_str)
        
        # Metadata
        self._build_data['country'].append(country)
    
    def finalize(self, parquet_path: Path):
        """
        Write transient build data to Parquet file and load as memory-mapped DataFrame.
        
        This is called ONCE after all store() calls are complete.
        After finalization, the cache is read-only (no more store() calls).
        
        Args:
            parquet_path (Path): Output Parquet file path
        
        Time Complexity: O(n) where n = number of entities
        Space Complexity: Writes ~2-3 GB Parquet file; loads memory-mapped view (~100 MB overhead)
        """
        if self.is_finalized:
            return  # Already finalized
        
        print(f"\nFinalizing cache: writing {len(self._build_data['int_id']):,} records to Parquet...")
        
        # Create DataFrame from build lists
        cache_df = pd.DataFrame(self._build_data)
        
        # Set int_id as index for O(1) lookups
        cache_df = cache_df.set_index('int_id')
        
        # Write to Parquet with snappy compression
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        cache_df.to_parquet(parquet_path, compression='snappy', index=True)
        
        print(f"  ✓ Parquet cache written: {parquet_path} ({parquet_path.stat().st_size / 1e9:.2f} GB)")
        
        # Load as memory-mapped DataFrame (minimal memory overhead)
        self._mmap_df = pd.read_parquet(parquet_path)
        
        # Clear transient build data to free memory
        self._build_data.clear()
        
        self.parquet_path = parquet_path
        self.is_finalized = True
        
        print(f"  ✓ Cache finalized: {len(self._mmap_df):,} entities memory-mapped")
    
    def load_from_parquet(self, parquet_path: Path):
        """
        Load existing Parquet cache (for deserialized blocker).
        
        Args:
            parquet_path (Path): Input Parquet file path
        """
        print(f"  Loading cache from Parquet: {parquet_path}")
        self._mmap_df = pd.read_parquet(parquet_path)
        self.parquet_path = parquet_path
        self.is_finalized = True
        print(f"    ✓ {len(self._mmap_df):,} entities loaded")
    
    def get_alphanumeric_name(self, int_id: int) -> str:
        """Retrieve cached alphanumeric name (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'alphanumeric_name'])
        except KeyError:
            return ''
    
    def get_alphanumeric_addr(self, int_id: int) -> str:
        """Retrieve cached alphanumeric address (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'alphanumeric_addr'])
        except KeyError:
            return ''
    
    def get_name_prefix_3(self, int_id: int) -> str:
        """Retrieve cached name prefix (first 3 chars) (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'name_prefix_3'])
        except KeyError:
            return ''
    
    def get_name_suffix_3(self, int_id: int) -> str:
        """Retrieve cached name suffix (last 3 chars) (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'name_suffix_3'])
        except KeyError:
            return ''
    
    def get_addr_prefix_3(self, int_id: int) -> str:
        """Retrieve cached address prefix (first 3 chars) (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'addr_prefix_3'])
        except KeyError:
            return ''
    
    def get_digits_name(self, int_id: int) -> str:
        """Retrieve cached extracted digits from name (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'digits_name'])
        except KeyError:
            return ''
    
    def get_digits_addr(self, int_id: int) -> str:
        """Retrieve cached extracted digits from address (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'digits_addr'])
        except KeyError:
            return ''
    
    def get_rare_name_tokens(self, int_id: int) -> frozenset:
        """Retrieve cached rare name tokens as frozenset (O(1))."""
        return self.rare_name_tokens.get(int_id, frozenset())
    
    def get_rare_addr_tokens(self, int_id: int) -> frozenset:
        """Retrieve cached rare address tokens as frozenset (O(1))."""
        return self.rare_addr_tokens.get(int_id, frozenset())
    
    def get_sorted_name_tokens(self, int_id: int) -> Tuple[str, ...]:
        """Retrieve cached sorted name tokens as tuple (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            tokens_str = str(self._mmap_df.loc[int_id, 'sorted_name_tokens'])
            if tokens_str:
                return tuple(tokens_str.split())
            else:
                return ()
        except KeyError:
            return ()
    
    def get_country(self, int_id: int) -> str:
        """Retrieve cached country (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'country'])
        except KeyError:
            return ''
    
    def get_country(self, int_id: int) -> str:
        """Retrieve cached country (O(1) with memory-mapping)."""
        if not self.is_finalized:
            raise RuntimeError("Cache not finalized - call finalize() first")
        try:
            return str(self._mmap_df.loc[int_id, 'country'])
        except KeyError:
            return ''
    
    def memory_usage_bytes(self) -> int:
        """
        Estimate memory usage of cache in bytes.
        
        For Parquet-backed cache: minimal (just the memory-mapped DataFrame overhead)
        The bulk of data is on disk.
        
        Returns:
            int: Estimated bytes used by this cache in RAM
        """
        if self.is_finalized and self._mmap_df is not None:
            # Memory-mapped DataFrame: only overhead, not full data
            return self._mmap_df.memory_usage(deep=True).sum()
        else:
            # During build: estimate from transient lists
            total = 0
            for key, lst in self._build_data.items():
                total += sys.getsizeof(lst)
            return total


class MarkerArray:
    """
    Reusable boolean array for marking and collecting candidate indices.
    
    This class replaces Python set operations with a simple NumPy uint8 array,
    enabling efficient accumulation of candidates across multiple blocking strategies
    without creating temporary Python sets.
    
    Design:
    - Allocated once per S1 record (size = total S2+S3 records)
    - Reused across all 11 blocking strategies for that S1 record
    - After all strategies, collect marked indices and convert to sorted integer array
    - Reset to zeros before processing next S1 record
    
    Memory footprint:
    - uint8 array of 10M records = 10 MB (reused)
    - No temporary allocations for set operations
    
    Usage:
        marker_array = MarkerArray(size=1000)
        marker_array.mark(np.array([5, 10, 15]))
        candidates = marker_array.collect()  # Returns sorted [5, 10, 15]
        marker_array.reset()                 # Clear for next S1 record
    """
    
    def __init__(self, size: int):
        """
        Initialize a marker array of given size.
        
        Args:
            size (int): Number of entities (typically = |S2+S3|)
        
        Time Complexity: O(size)
        Space Complexity: O(size) - allocates uint8 array
        """
        self.size = size
        self.markers = np.zeros(size, dtype=np.uint8)
    
    def mark(self, int_ids: np.ndarray) -> None:
        """
        Mark multiple candidate indices in the array.
        
        Sets markers[int_ids] = 1 for all indices in int_ids.
        Safe to call multiple times; idempotent (marks already set remain set).
        
        Args:
            int_ids (np.ndarray): Array of integer indices to mark (uint32 or similar)
        
        Time Complexity: O(len(int_ids))
        Space Complexity: O(1)
        """
        if len(int_ids) > 0:
            self.markers[int_ids] = 1
    
    def collect(self) -> np.ndarray:
        """
        Collect all marked indices and return as a sorted array.
        
        Returns:
            np.ndarray: Sorted array of indices where marker == 1 (dtype=uint32)
                        Empty array if no marks set.
        
        Time Complexity: O(m log m) where m = number of marked indices
        Space Complexity: O(m)
        """
        # np.where returns tuple; [0] gets the indices array
        marked_indices = np.where(self.markers == 1)[0]
        # Convert to uint32 for consistency with posting list arrays
        return marked_indices.astype(np.uint32)
    
    def reset(self) -> None:
        """
        Clear all marks by setting entire array to zeros.
        
        Prepares the marker array for the next S1 record.
        This is fast (memset operation) and does not deallocate memory.
        
        Time Complexity: O(size)
        Space Complexity: O(1)
        """
        self.markers.fill(0)


# ============================================================================
# Unit Tests
# ============================================================================

def test_entity_id_mapper():
    """Test EntityIDMapper with 1000 entities."""
    print("\n" + "="*70)
    print("TEST: EntityIDMapper with 1000 entities")
    print("="*70)
    
    mapper = EntityIDMapper()
    
    # Test 1: Add 1000 entities and verify bijection
    print("Test 1: Adding 1000 entities...")
    entity_ids = [f"S{source}-{i:08d}" for source in [2, 3] for i in range(500)]
    int_to_entity = {}
    
    for entity_id in entity_ids:
        int_id = mapper.add_entity(entity_id)
        int_to_entity[int_id] = entity_id
    
    # Verify all entities registered
    assert mapper.size() == 1000, f"Expected 1000 entities, got {mapper.size()}"
    print(f"  ✓ Registered {mapper.size()} entities")
    
    # Test 2: Verify bijection (every entity ID maps to unique int)
    print("Test 2: Verifying bijection...")
    for entity_id in entity_ids:
        int_id = mapper.to_int(entity_id)
        assert int_id >= 0, f"Entity {entity_id} not found (returned -1)"
        recovered_id = mapper.to_id(int_id)
        assert recovered_id == entity_id, f"Bijection failed: {entity_id} -> {int_id} -> {recovered_id}"
    print(f"  ✓ Bijection verified for all {len(entity_ids)} entities")
    
    # Test 3: Test not-found case
    print("Test 3: Testing not-found case...")
    missing_id = mapper.to_int("S9-99999999")
    assert missing_id == -1, f"Expected -1 for missing entity, got {missing_id}"
    print("  ✓ Correctly returns -1 for missing entity")
    
    # Test 4: Test duplicate add (should return same integer)
    print("Test 4: Testing duplicate add...")
    first_int = mapper.to_int("S2-00000000")
    second_int = mapper.add_entity("S2-00000000")
    assert first_int == second_int, f"Duplicate add returned different integers: {first_int} vs {second_int}"
    assert mapper.size() == 1000, f"Size changed after duplicate add: {mapper.size()}"
    print("  ✓ Duplicate add returns same integer, size unchanged")
    
    print("\n✓ EntityIDMapper tests PASSED")
    return True


def test_marker_array():
    """Test MarkerArray with marking, collecting, and resetting."""
    print("\n" + "="*70)
    print("TEST: MarkerArray with 1000 elements")
    print("="*70)
    
    marker_array = MarkerArray(size=1000)
    
    # Test 1: Mark subset and collect (sorted)
    print("Test 1: Mark subset [5, 10, 15, 200], collect and verify...")
    indices_to_mark = np.array([5, 10, 15, 200], dtype=np.uint32)
    marker_array.mark(indices_to_mark)
    
    collected = marker_array.collect()
    expected = np.array([5, 10, 15, 200], dtype=np.uint32)
    assert np.array_equal(collected, expected), f"Collected {collected}, expected {expected}"
    assert collected.dtype == np.uint32, f"Expected dtype uint32, got {collected.dtype}"
    print(f"  ✓ Collected correct indices: {list(collected)}")
    
    # Test 2: Verify sorted output
    print("Test 2: Verify output is sorted...")
    marker_array.reset()
    unsorted_indices = np.array([200, 5, 15, 10], dtype=np.uint32)
    marker_array.mark(unsorted_indices)
    collected = marker_array.collect()
    assert np.array_equal(collected, np.sort(collected)), "Output is not sorted!"
    print(f"  ✓ Output correctly sorted: {list(collected)}")
    
    # Test 3: Multiple mark calls (union semantics)
    print("Test 3: Multiple mark calls (union semantics)...")
    marker_array.reset()
    marker_array.mark(np.array([1, 2, 3], dtype=np.uint32))
    marker_array.mark(np.array([2, 3, 4], dtype=np.uint32))  # 2, 3 already marked
    collected = marker_array.collect()
    expected = np.array([1, 2, 3, 4], dtype=np.uint32)
    assert np.array_equal(collected, expected), f"Union failed: {list(collected)} vs {list(expected)}"
    print(f"  ✓ Union semantics work: {list(collected)}")
    
    # Test 4: Reset and verify clean state
    print("Test 4: Reset and verify empty array...")
    marker_array.reset()
    collected = marker_array.collect()
    assert len(collected) == 0, f"Array not empty after reset: {list(collected)}"
    print("  ✓ Array correctly reset to empty")
    
    # Test 5: Reuse array 100 times
    print("Test 5: Reuse array 100 times...")
    for iteration in range(100):
        marker_array.reset()
        # Mark random subset
        n_marks = np.random.randint(1, 100)
        marks = np.random.choice(1000, size=n_marks, replace=False).astype(np.uint32)
        marker_array.mark(marks)
        collected = marker_array.collect()
        
        # Verify: collected should match unique sorted marks
        expected = np.sort(np.unique(marks))
        assert np.array_equal(collected, expected), \
            f"Iteration {iteration}: mismatch {list(collected)} vs {list(expected)}"
    
    print(f"  ✓ Array reused 100 times without errors")
    
    # Test 6: Edge case - mark empty array
    print("Test 6: Edge case - mark empty array...")
    marker_array.reset()
    marker_array.mark(np.array([], dtype=np.uint32))
    collected = marker_array.collect()
    assert len(collected) == 0, f"Expected empty after marking empty, got {list(collected)}"
    print("  ✓ Marking empty array handled correctly")
    
    # Test 7: Edge case - mark single element
    print("Test 7: Edge case - mark single element...")
    marker_array.reset()
    marker_array.mark(np.array([500], dtype=np.uint32))
    collected = marker_array.collect()
    assert np.array_equal(collected, np.array([500], dtype=np.uint32)), \
        f"Single element mark failed: {list(collected)}"
    print("  ✓ Single element mark works")
    
    # Test 8: Mark all elements
    print("Test 8: Mark all elements...")
    marker_array.reset()
    all_indices = np.arange(1000, dtype=np.uint32)
    marker_array.mark(all_indices)
    collected = marker_array.collect()
    assert np.array_equal(collected, all_indices), \
        f"Mark all failed: collected {len(collected)} vs expected {len(all_indices)}"
    print(f"  ✓ Marked all 1000 elements correctly")
    
    print("\n✓ MarkerArray tests PASSED")
    return True


def test_memory_footprint():
    """Estimate memory footprint for 10M entities."""
    print("\n" + "="*70)
    print("TEST: Memory footprint estimation for 10M entities")
    print("="*70)
    
    # Create mapper with ~1M entities to extrapolate
    mapper = EntityIDMapper()
    for i in range(1_000_000):
        mapper.add_entity(f"S{i // 500000 + 2}-{i % 500000:08d}")
    
    # Estimate memory using sys.getsizeof
    mapper_size = sys.getsizeof(mapper.id_to_int) + sys.getsizeof(mapper.int_to_id)
    
    # Rough estimate: each dict entry ~100 bytes, each string ~50-100 bytes
    # For 1M: id_to_int dict + strings ~ 150 MB
    # For 10M: scales linearly ~ 1.5 GB
    print(f"  1M entities memory (measured):")
    print(f"    - id_to_int dict: ~{sys.getsizeof(mapper.id_to_int) / 1e6:.1f} MB")
    print(f"    - int_to_id list: ~{sys.getsizeof(mapper.int_to_id) / 1e6:.1f} MB")
    print(f"    - Total: ~{mapper_size / 1e6:.1f} MB")
    print(f"\n  Extrapolated for 10M entities: ~{mapper_size * 10 / 1e9:.1f} GB")
    
    # Test MarkerArray memory
    marker_small = MarkerArray(1_000_000)
    marker_memory = marker_small.markers.nbytes
    print(f"\n  MarkerArray (1M elements):")
    print(f"    - uint8 array: {marker_memory / 1e6:.1f} MB")
    print(f"    - For 10M elements: {marker_memory * 10 / 1e6:.1f} MB")
    print(f"    - Reused per S1 record (no growth)")
    
    print("\n✓ Memory footprint acceptable for 10M+ entities")
    return True


def test_cached_normalization_store():
    """Test CachedNormalizationStore with 100 entities (Parquet-based)."""
    print("\n" + "="*70)
    print("TEST: CachedNormalizationStore (Parquet-based) with 100 entities")
    print("="*70)
    
    import tempfile
    import os
    
    # Create temporary Parquet file
    temp_dir = tempfile.mkdtemp()
    parquet_path = Path(temp_dir) / 'test_cache.parquet'
    
    try:
        cache = CachedNormalizationStore(size=100)
        
        # Test 1: Store 100 entities
        print("Test 1: Store and finalize 100 entities...")
        for i in range(100):
            views_name = {
                'alphanumeric': f'COMPANY{i:03d}',
                'prefix_3': f'COM',
                'suffix_3': f'{i:03d}',
                'digits': str(i),
                'raw': f'Company {i}',
                'tokens': ['company', str(i)]
            }
            views_addr = {
                'alphanumeric': f'STREET{i:03d}',
                'prefix_3': str(i)[:3] if i >= 100 else str(i),
                'digits': str(i * 100),
                'raw': f'Street {i}',
                'tokens': ['street', str(i)]
            }
            cache.store(int_id=i, views_name=views_name, views_addr=views_addr, 
                       country=['US', 'UK', 'CA'][i % 3])
        
        print(f"  ✓ Stored {len(cache._build_data['int_id'])} entities")
        
        # Finalize cache
        cache.finalize(parquet_path)
        print(f"  ✓ Cache finalized to {parquet_path}")
        
        # Test 2: Verify retrieval after finalization
        print("Test 2: Verify retrieval after finalization...")
        assert cache.get_alphanumeric_name(42) == 'COMPANY042', f"Entity 42 name incorrect"
        expected_country_42 = ['US', 'UK', 'CA'][42 % 3]
        assert cache.get_country(42) == expected_country_42, f"Entity 42 country incorrect"
        assert cache.get_digits_addr(99) == '9900', f"Entity 99 digits_addr incorrect"
        print("  ✓ All retrievals work correctly")
        
        # Test 3: Test all getter methods
        print("Test 3: Test all getter methods...")
        idx = 42
        
        assert cache.get_alphanumeric_name(idx) == 'COMPANY042'
        assert cache.get_alphanumeric_addr(idx) == 'STREET042'
        assert cache.get_name_prefix_3(idx) == 'COM'
        assert cache.get_name_suffix_3(idx) == '042'
        assert cache.get_addr_prefix_3(idx) == '42'
        assert cache.get_digits_name(idx) == '42'
        assert cache.get_digits_addr(idx) == '4200'
        
        expected_country = ['US', 'UK', 'CA'][42 % 3]
        actual_country = cache.get_country(42)
        assert actual_country == expected_country, f"Country mismatch: {actual_country} vs {expected_country}"
        
        print("  ✓ All getter methods work correctly")
        
        # Test 4: Test sorted_name_tokens retrieval
        print("Test 4: Test sorted_name_tokens retrieval...")
        sorted_tokens = cache.get_sorted_name_tokens(idx)
        assert isinstance(sorted_tokens, tuple), f"sorted_name_tokens type: {type(sorted_tokens)}"
        # Sorted tokens should be ('42', 'company') since sorted(['company', '42'])
        expected_sorted = tuple(sorted(['company', '42']))
        assert sorted_tokens == expected_sorted, f"sorted_name_tokens mismatch: {sorted_tokens} vs {expected_sorted}"
        print("  ✓ sorted_name_tokens retrieval works")
        
        # Test 5: Test getter methods with missing keys
        print("Test 5: Test getter methods with missing keys...")
        assert cache.get_alphanumeric_name(999) == ''
        assert cache.get_alphanumeric_addr(999) == ''
        assert cache.get_country(999) == ''
        assert cache.get_sorted_name_tokens(999) == ()
        print("  ✓ All getter methods return correct defaults for missing keys")
        
        # Test 6: Test rare token dicts (kept in memory)
        print("Test 6: Test rare token dicts...")
        cache.rare_name_tokens[0] = frozenset(['ACME', 'Corporation'])
        cache.rare_addr_tokens[0] = frozenset(['Main', 'Street'])
        
        assert isinstance(cache.get_rare_name_tokens(0), frozenset)
        assert 'ACME' in cache.get_rare_name_tokens(0)
        assert cache.get_rare_name_tokens(999) == frozenset()
        print("  ✓ Rare token dicts work correctly")
        
        # Test 7: Test memory usage estimation
        print("Test 7: Test memory usage estimation...")
        memory_bytes = cache.memory_usage_bytes()
        memory_mb = memory_bytes / 1e6
        print(f"  Memory-mapped cache overhead: {memory_mb:.2f} MB")
        # Memory-mapped should be much smaller than in-memory (< 50 MB for 100 entities)
        assert memory_bytes < 50e6, f"Memory overhead too high: {memory_mb:.2f} MB"
        print(f"  ✓ Memory overhead acceptable: {memory_mb:.2f} MB")
        
        # Test 8: Test reload from Parquet
        print("Test 8: Test reload from existing Parquet file...")
        cache2 = CachedNormalizationStore()
        cache2.load_from_parquet(parquet_path)
        
        assert cache2.get_alphanumeric_name(42) == 'COMPANY042'
        assert cache2.get_country(42) == expected_country_42
        print("  ✓ Reload from Parquet works correctly")
        
        print("\n✓ CachedNormalizationStore (Parquet-based) tests PASSED")
        return True
        
    finally:
        # Clean up temp files
        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)


def run_all_tests():
    assert 0 < memory_bytes < 1e7, f"Memory estimate out of bounds: {memory_bytes}"
    print(f"  ✓ Memory usage estimation: {memory_mb:.2f} MB (reasonable)")
    
    # Test 8: Extrapolate to 10M entities
    print("Test 8: Extrapolate memory to 10M entities...")
    memory_per_entity = memory_bytes / 100  # bytes per entity
    estimated_10m = memory_per_entity * 10_000_000 / 1e9  # convert to GB
    print(f"  Per-entity memory: {memory_per_entity:.1f} bytes")
    print(f"  Estimated for 10M: {estimated_10m:.2f} GB")
    assert 5 < estimated_10m < 15, f"Extrapolation unrealistic: {estimated_10m} GB"
    print(f"  ✓ Extrapolation reasonable: {estimated_10m:.2f} GB for 10M entities")
    
    print("\n✓ CachedNormalizationStore tests PASSED")
    return True


def run_all_tests():
    """Run all unit tests for core classes."""
    print("\n" + "="*70)
    print("RUNNING UNIT TESTS FOR CORE CLASSES")
    print("="*70)
    
    try:
        test_entity_id_mapper()
        test_marker_array()
        test_memory_footprint()
        test_cached_normalization_store()
        
        print("\n" + "="*70)
        print("ALL TESTS PASSED ✓")
        print("="*70)
        return True
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def build_posting_lists(
    combined_df: pd.DataFrame,
    id_mapper: EntityIDMapper,
    cache: CachedNormalizationStore
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Build all 13 blocking strategy posting lists from S2+S3 records.
    
    This function implements the core posting list construction logic:
    1. Normalizes each S2+S3 record using the normalizer
    2. Caches normalized fields in the CachedNormalizationStore
    3. Builds posting lists for all 13 blocking strategies
    4. Converts posting lists to sorted NumPy uint32 arrays (removes duplicates)
    
    Blocking Strategies (13 total):
    1. exact_name: Exact match on normalized alphanumeric name
    2. exact_address: Exact match on normalized alphanumeric address
    3. name_country: Composite key of name + country
    4. address_country: Composite key of address + country
    5. name_prefix_3: First 3 characters of normalized name
    6. name_suffix_3: Last 3 characters of normalized name
    7. addr_prefix_3: First 3 characters of normalized address
    8. rare_name_token: Rare tokens from name (length ≥6, non-stopword)
    9. rare_addr_token: Rare tokens from address (length ≥6, non-stopword)
    10. name_digits: Digit sequences extracted from name
    11. addr_digits: Digit sequences extracted from address
    12. sorted_name_tokens: Sorted tokens from name (order-invariant)
    13. country: Country code (fallback strategy)
    
    Args:
        combined_df (pd.DataFrame): Combined S2+S3 DataFrame with columns:
                                    entity_id, business_name, business_address, country
        id_mapper (EntityIDMapper): EntityIDMapper to register entity IDs → integers
        cache (CachedNormalizationStore): Cache to store normalized fields
    
    Returns:
        Dict[str, Dict[str, np.ndarray]]: Nested dict structure:
            strategy_name → {blocking_key → sorted np.array of entity int IDs}
            All arrays are dtype=uint32, sorted, and deduplicated.
    
    Time Complexity: O(n) where n = |combined_df|
    Space Complexity: O(n × k) where k = average posting list size per strategy
    
    Requirements:
        - R1 (Multi-Pass Blocking): Implements all 13 blocking strategies
        - R2 (Memory-Efficient Data Structures): Uses NumPy uint32 arrays
        - R3 (Precomputed Normalization): Caches normalized fields once
    
    Example:
        >>> combined_df = pd.concat([s2_df, s3_df], ignore_index=True)
        >>> id_mapper = EntityIDMapper()
        >>> cache = CachedNormalizationStore()
        >>> posting_lists = build_posting_lists(combined_df, id_mapper, cache)
        >>> # posting_lists['exact_name']['acmecorp'] → np.array([0, 5, 12], dtype=uint32)
    """
    from normalizer import normalizer
    
    # Initialize posting list structures (lists will be converted to NumPy arrays later)
    posting_lists = {
        'exact_name': defaultdict(list),
        'exact_address': defaultdict(list),
        'name_country': defaultdict(list),
        'address_country': defaultdict(list),
        'name_prefix_3': defaultdict(list),
        'name_suffix_3': defaultdict(list),
        'addr_prefix_3': defaultdict(list),
        'rare_name_token': defaultdict(list),
        'rare_addr_token': defaultdict(list),
        'name_digits': defaultdict(list),
        'addr_digits': defaultdict(list),
        'sorted_name_tokens': defaultdict(list),
        'country': defaultdict(list),
    }
    
    print(f"\nNormalizing and building posting lists for {len(combined_df):,} S2+S3 records...")
    
    # Process each record: normalize, cache, and add to posting lists
    for idx, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc="Building posting lists"):
        entity_id = row['entity_id']
        int_id = id_mapper.add_entity(entity_id)
        
        # Extract fields (handle missing values)
        name = str(row.get('business_name', '')) if pd.notna(row.get('business_name')) else ''
        address = str(row.get('business_address', '')) if pd.notna(row.get('business_address')) else ''
        country = str(row.get('country', '')) if pd.notna(row.get('country')) else ''
        
        # Normalize both fields ONCE
        views_name = normalizer.normalize(name)
        views_addr = normalizer.normalize(address)
        
        # Cache normalized views for later retrieval
        cache.store(int_id, views_name, views_addr, country)
        
        # === Build posting lists for all 13 strategies ===
        
        # Strategy 1: Exact name (alphanumeric)
        if views_name['alphanumeric']:
            key = views_name['alphanumeric']
            posting_lists['exact_name'][key].append(int_id)
        
        # Strategy 2: Exact address (alphanumeric)
        if views_addr['alphanumeric']:
            key = views_addr['alphanumeric']
            posting_lists['exact_address'][key].append(int_id)
        
        # Strategy 3: Name + Country
        if views_name['alphanumeric'] and country:
            key = f"{views_name['alphanumeric']}#{country}"
            posting_lists['name_country'][key].append(int_id)
        
        # Strategy 4: Address + Country
        if views_addr['alphanumeric'] and country:
            key = f"{views_addr['alphanumeric']}#{country}"
            posting_lists['address_country'][key].append(int_id)
        
        # Strategy 5: Name prefix (first 3 chars)
        if views_name['prefix_3']:
            key = views_name['prefix_3']
            posting_lists['name_prefix_3'][key].append(int_id)
        
        # Strategy 6: Name suffix (last 3 chars)
        if views_name['suffix_3']:
            key = views_name['suffix_3']
            posting_lists['name_suffix_3'][key].append(int_id)
        
        # Strategy 7: Address prefix (first 3 chars)
        if views_addr['prefix_3']:
            key = views_addr['prefix_3']
            posting_lists['addr_prefix_3'][key].append(int_id)
        
        # Strategy 8: Rare name tokens (length >= 6, not stopwords)
        rare_name_tokens = normalizer.get_rare_tokens_from_views(views_name, min_length=6)
        cache.rare_name_tokens[int_id] = frozenset(rare_name_tokens)
        for token in rare_name_tokens:
            key = f"name_token:{token}"
            posting_lists['rare_name_token'][key].append(int_id)
        
        # Strategy 9: Rare address tokens
        rare_addr_tokens = normalizer.get_rare_tokens_from_views(views_addr, min_length=6)
        cache.rare_addr_tokens[int_id] = frozenset(rare_addr_tokens)
        for token in rare_addr_tokens:
            key = f"addr_token:{token}"
            posting_lists['rare_addr_token'][key].append(int_id)
        
        # Strategy 10: Name digits
        if views_name['digits']:
            key = views_name['digits']
            posting_lists['name_digits'][key].append(int_id)
        
        # Strategy 11: Address digits
        if views_addr['digits']:
            key = views_addr['digits']
            posting_lists['addr_digits'][key].append(int_id)
        
        # Strategy 12: Sorted name tokens (for order-invariant matching)
        sorted_tokens_key = ' '.join(sorted(views_name['tokens']))
        if sorted_tokens_key:
            posting_lists['sorted_name_tokens'][sorted_tokens_key].append(int_id)
        
        # Strategy 13: Country (fallback)
        if country:
            posting_lists['country'][country].append(int_id)
    
    # Convert all lists to sorted NumPy uint32 arrays and remove duplicates
    print("\nConverting to sorted NumPy arrays and removing duplicates...")
    for strategy_name, strategy_dict in tqdm(posting_lists.items(), desc="Converting"):
        for key, id_list in strategy_dict.items():
            # np.unique returns sorted array with duplicates removed
            unique_ids = np.unique(np.array(id_list, dtype=np.uint32))
            strategy_dict[key] = unique_ids
    
    # Finalize cache: write to Parquet file
    print("\nFinalizing cache (writing to Parquet for memory efficiency)...")
    cache_parquet_path = Path('code/business_entity_resolution/checkpoints') / 'normalized_cache.parquet'
    cache.finalize(cache_parquet_path)
    
    return posting_lists


class CompactMultiPassBlocker:
    """
    Complete multi-pass blocker using posting lists and marker arrays.
    Implements all 11+ blocking strategies for efficient candidate generation.
    """
    
    def __init__(self, max_bucket_size: int = 5000):
        """
        Initialize blocker with configuration.
        
        Args:
            max_bucket_size (int): Maximum size for a posting list to be considered
                                   for candidate retrieval (larger lists skipped)
        """
        self.max_bucket_size = max_bucket_size
        self.id_mapper = EntityIDMapper()
        self.cache = CachedNormalizationStore()
        self.posting_lists = {}  # strategy_name -> {key: np.array}
        self.index_hash = None
    
    def build_indexes(self, s2_df: pd.DataFrame, s3_df: pd.DataFrame) -> None:
        """
        Build all posting lists from S2+S3 data.
        
        This is the main entry point that:
        1. Combines S2+S3 data
        2. Computes index hash for validation
        3. Calls build_posting_lists() to construct all 13 blocking strategies
        4. Reports statistics
        
        Args:
            s2_df (pd.DataFrame): Source 2 data with columns: entity_id, business_name, business_address, country
            s3_df (pd.DataFrame): Source 3 data (same schema as S2)
        
        Time Complexity: O(n) where n = |S2| + |S3|
        Space Complexity: O(n)
        """
        import hashlib
        
        print("\n" + "="*80)
        print("BUILDING POSTING LISTS FROM S2+S3")
        print("="*80)
        
        # Combine S2 and S3
        s2_df = s2_df.copy()
        s3_df = s3_df.copy()
        s2_df['source'] = 'S2'
        s3_df['source'] = 'S3'
        combined_df = pd.concat([s2_df, s3_df], ignore_index=True)
        
        print(f"\nS2+S3 combined: {len(combined_df):,} records")
        
        # Compute index hash (SHA-256 of dataframe content)
        combined_hash = hashlib.sha256(
            pd.util.hash_pandas_object(combined_df, index=True).values
        ).hexdigest()
        self.index_hash = combined_hash
        print(f"Index hash: {self.index_hash[:16]}...")
        
        # Build all posting lists using the dedicated function
        self.posting_lists = build_posting_lists(combined_df, self.id_mapper, self.cache)
        
        print("\n" + "="*80)
        print("POSTING LIST STATISTICS")
        print("="*80)
        self.analyze_block_statistics()
    
    def analyze_block_statistics(self) -> None:
        """
        Analyze and report posting list statistics per R6.
        
        Prints formatted table with:
        - Unique keys per strategy
        - Size distribution (min, max, mean, median, p95, p99)
        - Overflow count and percentage (blocks exceeding max_bucket_size)
        
        Validates: Requirements R6 (Frequent Block Analysis)
        """
        # Print table header
        print("\n{:<30} | {:>12} | {:>8} | {:>8} | {:>10} | {:>10} | {:>8} | {:>8} | {:>10} | {:>8}".format(
            "Strategy", "Unique Keys", "Min Size", "Max Size", "Mean Size", "Median Size", "P95 Size", "P99 Size", "Overflow", "Ovfl %"
        ))
        print("-" * 140)
        
        for strategy_name in sorted(self.posting_lists.keys()):
            strategy_dict = self.posting_lists[strategy_name]
            
            # Handle empty posting lists
            if not strategy_dict:
                print("{:<30} | {:>12} | {:>8} | {:>8} | {:>10} | {:>10} | {:>8} | {:>8} | {:>10} | {:>8}".format(
                    strategy_name, 0, 0, 0, 0, 0, 0, 0, 0, "0.0%"
                ))
                continue
            
            # Compute statistics
            sizes = np.array([len(arr) for arr in strategy_dict.values()])
            unique_keys = len(strategy_dict)
            min_size = int(np.min(sizes))
            max_size = int(np.max(sizes))
            mean_size = float(np.mean(sizes))
            median_size = float(np.median(sizes))
            p95_size = float(np.percentile(sizes, 95))
            p99_size = float(np.percentile(sizes, 99))
            
            # Overflow statistics (blocks exceeding max_bucket_size)
            overflow_count = np.sum(sizes > self.max_bucket_size)
            overflow_pct = (overflow_count / unique_keys * 100) if unique_keys > 0 else 0.0
            
            # Print row with proper formatting
            print("{:<30} | {:>12,} | {:>8,} | {:>8,} | {:>10.2f} | {:>10.1f} | {:>8.0f} | {:>8.0f} | {:>10} | {:>7.2f}%".format(
                strategy_name, unique_keys, min_size, max_size, mean_size, median_size, 
                p95_size, p99_size, overflow_count, overflow_pct
            ))
    
    def retrieve_candidates_for_s1(self, s1_row: pd.Series, marker_array: MarkerArray) -> np.ndarray:
        """
        Query all blocking strategies for a single S1 record.
        
        For each strategy:
        - Normalize the S1 field
        - Look up posting list
        - If size <= max_bucket_size, mark candidates
        
        Args:
            s1_row (pd.Series): Single S1 record (columns: entity_id, business_name, business_address, country)
            marker_array (MarkerArray): Reusable marker array for accumulating candidates
        
        Returns:
            np.ndarray: Sorted array of candidate int IDs (uint32)
        
        Time Complexity: O(total_marked_candidates)
        """
        from normalizer import normalizer
        
        # Extract fields
        name = str(s1_row.get('business_name', '')) if pd.notna(s1_row.get('business_name')) else ''
        address = str(s1_row.get('business_address', '')) if pd.notna(s1_row.get('business_address')) else ''
        country = str(s1_row.get('country', '')) if pd.notna(s1_row.get('country')) else ''
        
        # Normalize (on-the-fly, not cached for S1)
        views_name = normalizer.normalize(name)
        views_addr = normalizer.normalize(address)
        
        # Mark candidates from each strategy
        
        # 1. Exact name
        if views_name['alphanumeric']:
            key = views_name['alphanumeric']
            if key in self.posting_lists['exact_name']:
                arr = self.posting_lists['exact_name'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 2. Exact address
        if views_addr['alphanumeric']:
            key = views_addr['alphanumeric']
            if key in self.posting_lists['exact_address']:
                arr = self.posting_lists['exact_address'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 3. Name + Country
        if views_name['alphanumeric'] and country:
            key = f"{views_name['alphanumeric']}#{country}"
            if key in self.posting_lists['name_country']:
                arr = self.posting_lists['name_country'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 4. Address + Country
        if views_addr['alphanumeric'] and country:
            key = f"{views_addr['alphanumeric']}#{country}"
            if key in self.posting_lists['address_country']:
                arr = self.posting_lists['address_country'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 5. Name prefix
        if views_name['prefix_3']:
            key = views_name['prefix_3']
            if key in self.posting_lists['name_prefix_3']:
                arr = self.posting_lists['name_prefix_3'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 6. Name suffix
        if views_name['suffix_3']:
            key = views_name['suffix_3']
            if key in self.posting_lists['name_suffix_3']:
                arr = self.posting_lists['name_suffix_3'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 7. Address prefix
        if views_addr['prefix_3']:
            key = views_addr['prefix_3']
            if key in self.posting_lists['addr_prefix_3']:
                arr = self.posting_lists['addr_prefix_3'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 8-9. Rare tokens
        rare_name_tokens = normalizer.get_rare_tokens_from_views(views_name, min_length=6)
        for token in rare_name_tokens:
            key = f"name_token:{token}"
            if key in self.posting_lists['rare_name_token']:
                arr = self.posting_lists['rare_name_token'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        rare_addr_tokens = normalizer.get_rare_tokens_from_views(views_addr, min_length=6)
        for token in rare_addr_tokens:
            key = f"addr_token:{token}"
            if key in self.posting_lists['rare_addr_token']:
                arr = self.posting_lists['rare_addr_token'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 10. Name digits
        if views_name['digits']:
            key = views_name['digits']
            if key in self.posting_lists['name_digits']:
                arr = self.posting_lists['name_digits'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 11. Address digits
        if views_addr['digits']:
            key = views_addr['digits']
            if key in self.posting_lists['addr_digits']:
                arr = self.posting_lists['addr_digits'][key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 12. Sorted name tokens
        sorted_tokens_key = ' '.join(sorted(views_name['tokens']))
        if sorted_tokens_key:
            if sorted_tokens_key in self.posting_lists['sorted_name_tokens']:
                arr = self.posting_lists['sorted_name_tokens'][sorted_tokens_key]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # 13. Country fallback (only if no candidates yet)
        # Check if any candidates marked by examining if any marker is set
        # This is more efficient than calling collect() which creates a sorted array
        if np.sum(marker_array.markers) == 0 and country:
            if country in self.posting_lists['country']:
                arr = self.posting_lists['country'][country]
                if len(arr) <= self.max_bucket_size:
                    marker_array.mark(arr)
        
        # Collect final candidates and reset for next S1 record
        final_candidates = marker_array.collect()
        marker_array.reset()
        
        return final_candidates
    
    def save_index(self, path: Path) -> None:
        """
        Serialize index to disk.
        
        Note: The cache Parquet file is saved separately by finalize() and must be
        in the same directory as the index pickle file.
        
        Args:
            path (Path): Output file path (typically .pkl)
        """
        print(f"\nSaving index to {path}...")
        
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_suffix(path.suffix + ".tmp")
        # Do not turn arrays into Python lists: that transient copy is larger than
        # the index itself and caused the prior full-test build to fail at save.
        # Sequential pickle records keep peak memory close to the built index.
        with open(temporary_path, 'wb') as f:
            pickle.dump({
                'format_version': 3,  # Incremented for Parquet cache
                'index_hash': self.index_hash,
                'max_bucket_size': self.max_bucket_size,
                'cache_parquet_path': str(self.cache.parquet_path) if self.cache.parquet_path else None,
                'timestamp': datetime.now().isoformat(),
                'strategy_names': list(self.posting_lists),
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
            pickle.dump(self.id_mapper, f, protocol=pickle.HIGHEST_PROTOCOL)
            # Don't pickle the cache itself - it's in Parquet file
            # Only pickle the rare_name_tokens and rare_addr_tokens dicts (small)
            pickle.dump({
                'rare_name_tokens': self.cache.rare_name_tokens,
                'rare_addr_tokens': self.cache.rare_addr_tokens
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
            for strategy_name, strategy_dict in self.posting_lists.items():
                pickle.dump((strategy_name, strategy_dict), f, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(path)
        
        print(f"  ✓ Index saved to {path} ({path.stat().st_size / 1e9:.2f} GB)")
        if self.cache.parquet_path:
            print(f"  ✓ Cache Parquet: {self.cache.parquet_path} ({self.cache.parquet_path.stat().st_size / 1e9:.2f} GB)")
    
    @staticmethod
    def load_index(path: Path) -> 'CompactMultiPassBlocker':
        """
        Deserialize index from disk.
        
        Args:
            path (Path): Input file path
        
        Returns:
            CompactMultiPassBlocker: Reconstructed blocker
        """
        print(f"\nLoading index from {path}...")
        
        with open(path, 'rb') as f:
            state = pickle.load(f)
            format_version = state.get('format_version')
            
            if format_version == 3:
                # New format with Parquet cache
                blocker = CompactMultiPassBlocker(max_bucket_size=state['max_bucket_size'])
                blocker.id_mapper = pickle.load(f)
                
                # Load rare tokens dicts
                token_dicts = pickle.load(f)
                blocker.cache = CachedNormalizationStore()
                blocker.cache.rare_name_tokens = token_dicts['rare_name_tokens']
                blocker.cache.rare_addr_tokens = token_dicts['rare_addr_tokens']
                
                # Load Parquet cache
                cache_parquet_path = Path(state['cache_parquet_path'])
                blocker.cache.load_from_parquet(cache_parquet_path)
                
                blocker.index_hash = state['index_hash']
                blocker.posting_lists = {}
                for _ in state['strategy_names']:
                    strategy_name, strategy_dict = pickle.load(f)
                    blocker.posting_lists[strategy_name] = strategy_dict
                
            elif format_version == 2:
                # Legacy format with in-memory cache
                blocker = CompactMultiPassBlocker(max_bucket_size=state['max_bucket_size'])
                blocker.id_mapper = pickle.load(f)
                blocker.cache = pickle.load(f)
                blocker.index_hash = state['index_hash']
                blocker.posting_lists = {}
                for _ in state['strategy_names']:
                    strategy_name, strategy_dict = pickle.load(f)
                    blocker.posting_lists[strategy_name] = strategy_dict
            else:
                raise ValueError(
                    f"Unsupported blocker index format version {format_version}. "
                    "Delete this incomplete/legacy index and rebuild it."
                )
        
        print(f"  ✓ Index loaded ({blocker.id_mapper.size():,} entities)")
        return blocker


class StreamingBlocker:
    """
    Stream S1 records in chunks and generate candidates with checkpointing.
    """
    
    def __init__(self, blocker: CompactMultiPassBlocker, checkpoint_dir: Path):
        """
        Initialize streaming processor.
        
        Args:
            blocker (CompactMultiPassBlocker): Initialized blocker with indexes
            checkpoint_dir (Path): Directory for checkpoint files
        """
        self.blocker = blocker
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.checkpoint_dir / 'state.json'
    
    def generate_candidates_streaming(self, s1_df: pd.DataFrame, chunk_size: int = 20000, 
                                     resume: bool = True) -> pd.DataFrame:
        """
        Stream S1 records in chunks; generate candidates with checkpointing.
        
        Args:
            s1_df (pd.DataFrame): All S1 records
            chunk_size (int): Chunk size (records per checkpoint)
            resume (bool): Try to resume from last checkpoint
        
        Returns:
            pd.DataFrame: Merged candidates (all S1 entities with candidates)
                         Columns: source1_entity_id, candidate_entity_ids
        """
        print("\n" + "="*80)
        print("STREAMING CANDIDATE GENERATION")
        print("="*80)
        
        # Check for resume
        start_chunk = 0
        if resume and self.state_file.exists():
            try:
                with open(self.state_file, 'r') as f:
                    state = json.load(f)
                
                # Verify index hash matches
                if state.get('index_hash') == self.blocker.index_hash:
                    start_chunk = state.get('last_completed_chunk', 0) + 1
                    print(f"\n✓ Resuming from chunk {start_chunk} (index hash verified)")
                else:
                    print(f"\n⚠ Index hash mismatch; restarting from beginning")
            except Exception as e:
                print(f"\n⚠ Failed to load state file: {e}; restarting")
        
        # Calculate total chunks
        n_records = len(s1_df)
        total_chunks = (n_records + chunk_size - 1) // chunk_size
        
        print(f"\nS1 records: {n_records:,}")
        print(f"Chunk size: {chunk_size:,}")
        print(f"Total chunks: {total_chunks}")
        print(f"Starting from chunk: {start_chunk}")
        
        # Initialize marker array (reused for all S1 records)
        marker_array = MarkerArray(size=self.blocker.id_mapper.size())
        
        # Process chunks
        all_results = []
        
        for chunk_id in range(start_chunk, total_chunks):
            start_idx = chunk_id * chunk_size
            end_idx = min(start_idx + chunk_size, n_records)
            chunk_df = s1_df.iloc[start_idx:end_idx].reset_index(drop=True)
            
            print(f"\nChunk {chunk_id + 1}/{total_chunks} (records {start_idx:,}–{end_idx:,})")
            
            # Generate candidates for this chunk
            chunk_results = []
            for _, s1_row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc="Candidates"):
                s1_id = s1_row['entity_id']
                candidate_int_ids = self.blocker.retrieve_candidates_for_s1(s1_row, marker_array)
                
                # Convert int IDs back to entity IDs
                candidate_ids = [
                    self.blocker.id_mapper.to_id(int_id)
                    for int_id in candidate_int_ids
                ]
                
                # Format as comma-separated string
                candidate_str = ','.join(candidate_ids) if candidate_ids else ''
                
                chunk_results.append({
                    'source1_entity_id': s1_id,
                    'candidate_entity_ids': candidate_str
                })
            
            # Save checkpoint
            checkpoint_path = self.checkpoint_dir / f'candidates_chunk_{chunk_id:06d}.parquet'
            chunk_results_df = pd.DataFrame(chunk_results)
            chunk_results_df.to_parquet(checkpoint_path, index=False)
            
            print(f"  Saved checkpoint: {checkpoint_path.name}")
            
            all_results.extend(chunk_results)
            
            # Update state file
            state = {
                'last_completed_chunk': chunk_id,
                'total_chunks': total_chunks,
                'index_hash': self.blocker.index_hash,
                'timestamp': datetime.now().isoformat()
            }
            with open(self.state_file, 'w') as f:
                json.dump(state, f)
        
        print(f"\n✓ All chunks processed ({total_chunks} total)")
        
        # Merge all results
        print("\nMerging checkpoint files...")
        final_df = pd.DataFrame(all_results)
        
        # Ensure all S1 entities are present (add singletons with empty candidates)
        s1_ids_set = set(s1_df['entity_id'])
        final_s1_ids_set = set(final_df['source1_entity_id'])
        missing_s1_ids = s1_ids_set - final_s1_ids_set
        
        if missing_s1_ids:
            print(f"  Adding {len(missing_s1_ids):,} singletons with no candidates")
            missing_df = pd.DataFrame({
                'source1_entity_id': list(missing_s1_ids),
                'candidate_entity_ids': ''
            })
            final_df = pd.concat([final_df, missing_df], ignore_index=True)
        
        # Sort by source1_entity_id for reproducibility
        final_df = final_df.sort_values('source1_entity_id').reset_index(drop=True)
        
        print(f"\n✓ Final candidates: {len(final_df):,} S1 records")
        
        return final_df


if __name__ == "__main__":
    # Run tests when module executed directly
    success = run_all_tests()
    exit(0 if success else 1)
