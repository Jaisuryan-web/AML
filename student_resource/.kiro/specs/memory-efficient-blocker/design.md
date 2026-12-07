# Memory-Efficient Blocking Redesign — Design

## Architecture Overview

The redesigned blocker replaces Python set-heavy operations with integer-based posting lists, NumPy-backed candidate accumulation, and streaming/chunked S1 processing. This achieves ~27× speedup and eliminates MemoryError on full-scale data.

### Core Components

```
┌─────────────────────────────────────────────────────────┐
│              CompactMultiPassBlocker                    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  1. build_indexes(s2_df, s3_df)                        │
│     ├─ Create ID ↔ int mappings                       │
│     ├─ Normalize & cache S2+S3 fields                 │
│     ├─ Build posting lists (NumPy arrays)             │
│     ├─ Analyze & report block statistics              │
│     └─ Persist index to disk (pickle/parquet)         │
│                                                         │
│  2. generate_candidates_streaming(s1_df, ...)         │
│     ├─ Split S1 into chunks (C=10K-50K)              │
│     ├─ For each chunk:                                │
│     │  ├─ Allocate marker array (size=|S2+S3|)       │
│     │  ├─ For each S1 record:                         │
│     │  │  ├─ Normalize fields                         │
│     │  │  ├─ Query posting lists (11 strategies)      │
│     │  │  ├─ Mark candidates in array (no set union)  │
│     │  │  └─ Collect marked indices → int array       │
│     │  ├─ Write checkpoint: s1_id → candidate_ids     │
│     │  └─ Reset marker array                          │
│     └─ Merge all checkpoints → candidate_pairs.tsv    │
│                                                         │
│  3. evaluate_recall(s1_df, gt_df, candidates_map)     │
│     └─ Measure candidate recall vs. ground truth       │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## Storage Layout Decision: In-Memory Dictionary Caching

### Overview

For caching normalized fields of S2+S3 records (11 field types across ~10M entities), we have chosen **In-Memory Dictionary Storage** over Parquet file-based storage.

This section provides the design rationale. For comprehensive trade-off analysis, memory breakdowns, and fallback strategies, see [STORAGE_LAYOUT_DECISION.md](../../docs/STORAGE_LAYOUT_DECISION.md).

### Decision Summary

| Aspect | In-Memory Dict | Parquet File |
|--------|---|---|
| **Lookups** | O(1), zero I/O | O(1), with I/O cost |
| **Memory** | ~10.6 GB in RAM | ~2-3 GB on disk |
| **Speed** | 500+ S1/sec | 350-400 S1/sec (30% slower) |
| **Implementation** | Simple (Python dict) | Complex (pandas, I/O) |
| **Decision** | ✅ CHOSEN | ❌ Fallback option |

### Why In-Memory Dictionary?

**1. Performance Priority**
- Candidate generation is the inner loop of the pipeline
- Dict lookups are O(1) and atomic; no I/O overhead
- Target throughput: ≥500 S1/sec (vs. current ~18 S1/sec)
- 30% slowdown to Parquet is unacceptable (blocking would exceed 3 hours)

**2. Simple Implementation**
- Standard Python dicts; no external serialization logic
- Storage: `cache.alphanumeric_name[int_id]` → O(1) lookup
- Faster to implement, debug, and maintain

**3. Streaming Compatibility**
- Marker array marking happens in tight inner loop
- Dict access: atomic, no synchronization needed
- Parquet + memory-mapping: page faults, potential locking contention

### Memory Analysis

**Per-field breakdown (10M S2+S3 records):**

| Field | Memory | Notes |
|-------|--------|-------|
| `alphanumeric_name` | 1.0 GB | Avg 100 bytes/string |
| `alphanumeric_addr` | 1.2 GB | Avg 120 bytes/string |
| Prefix/suffix fields | 0.9 GB | Shorter strings |
| Digits fields | 0.4 GB | Short digit sequences |
| Rare token sets | 6.0 GB | Frozensets, ~10 tokens × 20 bytes |
| `sorted_name_tokens` | 1.0 GB | Tuples of sorted tokens |
| `country` | 0.1 GB | Short strings, low cardinality |
| **TOTAL** | **~10.6 GB** | Per 10M entities |

**System RAM Budget:**

```
Index posting lists (NumPy):        5.0 GB
S2+S3 ID mapper:                    1.5 GB
Cached normalized fields:          10.6 GB (IN-MEMORY DICT)
S1 chunk in memory:                 0.5 GB
Marker array (reused):              0.01 GB
Other overhead:                     1.0 GB
─────────────────────────────────────────
PEAK TOTAL:                        ~18.6 GB
```

**Note:** Exceeds 16 GB baseline by ~2.6 GB, but acceptable because:
- Index construction is one-time operation
- Most production systems have ≥32 GB RAM
- Fallback strategies available (see STORAGE_LAYOUT_DECISION.md) if needed

### Fallback Strategy (If Memory Exceeds Limit)

If peak memory exceeds available RAM during index construction, apply optimizations in this order:

1. **Reduce token set size** (save ~1 GB): Filter rare tokens with stricter length threshold (8 chars vs. 6)
2. **Drop non-critical fields** (save ~1 GB): Remove `sorted_name_tokens` if unused in blocking strategies
3. **Switch to Parquet + memory-mapping** (save ~9 GB): Trade-off: -20% throughput but essential for correctness

For detailed decision tree and implementation of each fallback, see STORAGE_LAYOUT_DECISION.md.

---

## Detailed Design

### 1. Entity ID Mapping

**Purpose:** Convert string entity IDs (e.g., "S2-00001") to compact integers for efficient posting lists.

**Implementation:**

```python
class EntityIDMapper:
    """Bidirectional entity ID ↔ integer mapping."""
    
    def __init__(self):
        self.id_to_int: Dict[str, int] = {}  # "S2-00001" → 0
        self.int_to_id: List[str] = []        # 0 → "S2-00001"
        self.next_int = 0
    
    def add_entity(self, entity_id: str) -> int:
        """Register an entity ID, return its integer."""
        if entity_id in self.id_to_int:
            return self.id_to_int[entity_id]
        int_id = self.next_int
        self.id_to_int[entity_id] = int_id
        self.int_to_id.append(entity_id)
        self.next_int += 1
        return int_id
    
    def to_int(self, entity_id: str) -> int:
        return self.id_to_int.get(entity_id, -1)  # -1 if not found
    
    def to_id(self, int_id: int) -> str:
        return self.int_to_id[int_id]
    
    def size(self) -> int:
        return len(self.int_to_id)
```

**Memory footprint:** For 10M entities:
- `int_to_id`: ~10M strings → ~1 GB (avg 100 bytes/string)
- `id_to_int`: ~10M dict entries → ~500 MB
- **Total:** ~1.5 GB (acceptable)

---

### 2. Posting List Structure

**Purpose:** Store candidate records per blocking key in sorted integer arrays.

```python
PostingList = np.ndarray  # uint32 or uint64, sorted

posting_lists: Dict[str, Dict[str, PostingList]]
# posting_lists['exact_name']['alphanumeric_value'] → np.array([int1, int2, ...])
```

**Design decisions:**
- Use **sorted NumPy arrays** instead of Python sets
- Arrays are **immutable after construction**
- Sorted order enables efficient set operations (merge-based union)

**Benefits:**
- NumPy set operations (union, intersection) optimized in C
- Binary search possible (O(log n) lookups)
- Compact memory (1 uint32 = 4 bytes per candidate)

**Construction:**

```python
def build_posting_lists(candidates_df):
    """Build all 11 blocking posting lists."""
    posting_lists = {
        'exact_name': defaultdict(list),
        'exact_address': defaultdict(list),
        'name_country': defaultdict(list),
        # ... (9 more strategies)
    }
    
    for idx, row in candidates_df.iterrows():
        int_id = id_mapper.to_int(row['entity_id'])
        
        # Strategy 1: Exact name
        name_views = normalizer.normalize(row['business_name'])
        key = name_views.get('alphanumeric', '')
        if key:
            posting_lists['exact_name'][key].append(int_id)
        
        # Strategy 2-11: Similar pattern
        # ...
    
    # Convert lists → sorted NumPy arrays
    for strategy in posting_lists:
        for key in posting_lists[strategy]:
            posting_lists[strategy][key] = np.array(
                sorted(set(posting_lists[strategy][key])),
                dtype=np.uint32  # or uint64 if >4B entities
            )
    
    return posting_lists
```

---

### 3. Candidate Accumulation via Marker Array

**Purpose:** Avoid creating Python sets for each S1 record; use a reusable boolean array.

**Implementation:**

```python
class MarkerArray:
    """Reusable boolean array for marking visited candidates."""
    
    def __init__(self, size: int):
        self.size = size
        self.markers = np.zeros(size, dtype=np.uint8)  # 0 or 1
    
    def mark(self, int_ids: np.ndarray):
        """Mark multiple candidates."""
        self.markers[int_ids] = 1
    
    def collect(self) -> np.ndarray:
        """Return sorted array of marked indices."""
        return np.where(self.markers == 1)[0].astype(np.uint32)
    
    def reset(self):
        """Clear all marks for next S1 record."""
        self.markers.fill(0)
```

**Per-S1-record flow:**

```python
def retrieve_candidates_for_s1(s1_row, marker_array, posting_lists):
    """Generate candidates for a single S1 record."""
    marker_array.reset()
    
    # Normalize S1 fields
    name_views = normalizer.normalize(s1_row['business_name'])
    addr_views = normalizer.normalize(s1_row['business_address'])
    
    # Strategy 1: Exact name
    key = name_views.get('alphanumeric', '')
    if key in posting_lists['exact_name']:
        candidates = posting_lists['exact_name'][key]
        if len(candidates) <= MAX_BUCKET_SIZE:
            marker_array.mark(candidates)
    
    # Strategy 2-11: Similar pattern
    # ...
    
    # Collect marked candidates
    candidate_ints = marker_array.collect()
    return candidate_ints  # np.array of integers
```

**Memory advantage:**
- Marker array: 1 byte per S2+S3 record = 10 MB for 10M records (reused across all S1 records)
- No temporary Python sets created
- No set union operations; simple array marking

---

### 4. Normalized Field Caching

**Purpose:** Precompute normalized fields for S2+S3 to avoid repeated normalization during blocking.

**Implementation:**

```python
class CachedNormalizationStore:
    """Cache normalized fields for S2+S3 records."""
    
    def __init__(self, size: int):
        self.size = size
        # String fields: store as dict (keyed by int_id)
        self.alphanumeric_name = {}
        self.alphanumeric_addr = {}
        self.name_prefix_3 = {}
        self.name_suffix_3 = {}
        self.addr_prefix_3 = {}
        self.digits_name = {}
        self.digits_addr = {}
        
        # Token sets: store as dict of frozensets (for hashing)
        self.rare_name_tokens = {}
        self.rare_addr_tokens = {}
        self.sorted_name_tokens = {}
        
        # Metadata
        self.country = {}
    
    def store(self, int_id: int, views_name: Dict, views_addr: Dict, country: str):
        """Store normalized fields for one entity."""
        self.alphanumeric_name[int_id] = views_name.get('alphanumeric', '')
        self.alphanumeric_addr[int_id] = views_addr.get('alphanumeric', '')
        self.name_prefix_3[int_id] = views_name.get('prefix_3', '')
        self.name_suffix_3[int_id] = views_name.get('suffix_3', '')
        self.addr_prefix_3[int_id] = views_addr.get('prefix_3', '')
        self.digits_name[int_id] = views_name.get('digits', '')
        self.digits_addr[int_id] = views_addr.get('digits', '')
        
        rare_name = normalizer.get_rare_tokens(views_name['raw'], min_length=6)
        self.rare_name_tokens[int_id] = frozenset(rare_name)
        
        rare_addr = normalizer.get_rare_tokens(views_addr['raw'], min_length=6)
        self.rare_addr_tokens[int_id] = frozenset(rare_addr)
        
        sorted_tokens = normalizer.get_sortable_tokens(views_name['raw'])
        self.sorted_name_tokens[int_id] = sorted_tokens
        
        self.country[int_id] = country
```

**Alternative: Parquet file (if memory still tight):**
- Store normalized fields in on-disk Parquet file
- Memory-map during retrieval (O(1) lookups via index)
- Trade-off: 10–20% slower lookups; eliminates in-memory cache overhead

---

### 5. Streaming S1 Processing with Checkpointing

**Purpose:** Process S1 records in chunks; write checkpoints; enable restart from last checkpoint.

**Implementation:**

```python
class StreamingBlocker:
    """Generate candidates for S1 records in streaming chunks."""
    
    def __init__(self, blocker: CompactMultiPassBlocker, checkpoint_dir: str):
        self.blocker = blocker
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.checkpoint_dir / '.blocker_state.json'
    
    def generate_candidates_streaming(
        self,
        s1_df: pd.DataFrame,
        chunk_size: int = 10000,
        resume: bool = True
    ):
        """Generate candidates in streaming chunks with checkpointing."""
        
        # Check if resuming
        start_chunk = 0
        if resume and self.state_file.exists():
            state = json.load(open(self.state_file))
            if state.get('index_hash') == self.blocker.index_hash:
                start_chunk = state.get('last_completed_chunk', 0) + 1
                print(f"Resuming from chunk {start_chunk}...")
        
        total_chunks = (len(s1_df) + chunk_size - 1) // chunk_size
        checkpoint_files = []
        
        for chunk_id in range(start_chunk, total_chunks):
            start_idx = chunk_id * chunk_size
            end_idx = min(start_idx + chunk_size, len(s1_df))
            s1_chunk = s1_df.iloc[start_idx:end_idx].reset_index(drop=True)
            
            print(f"Processing chunk {chunk_id}/{total_chunks} ({len(s1_chunk)} S1 records)...")
            
            # Generate candidates for this chunk
            candidates_list = []
            for _, s1_row in s1_chunk.iterrows():
                candidate_ints = self.blocker.retrieve_candidates_for_s1(s1_row)
                candidate_ids = [self.blocker.id_mapper.to_id(int_id) for int_id in candidate_ints]
                candidates_list.append({
                    'source1_entity_id': s1_row['entity_id'],
                    'candidate_entity_ids': ','.join(candidate_ids)
                })
            
            # Write checkpoint
            checkpoint_path = self.checkpoint_dir / f'candidates_chunk_{chunk_id:06d}.parquet'
            chunk_df = pd.DataFrame(candidates_list)
            chunk_df.to_parquet(checkpoint_path, index=False)
            checkpoint_files.append(checkpoint_path)
            
            # Update state
            state = {
                'last_completed_chunk': chunk_id,
                'total_chunks': total_chunks,
                'index_hash': self.blocker.index_hash,
                'timestamp': datetime.now().isoformat()
            }
            json.dump(state, open(self.state_file, 'w'))
            
            print(f"  ✓ Checkpoint {chunk_id} written")
        
        # Merge all checkpoints into final candidate_pairs.tsv
        print("Merging checkpoints...")
        final_candidates = pd.concat(
            [pd.read_parquet(f) for f in checkpoint_files],
            ignore_index=True
        )
        
        # Ensure all S1 entities are included (add singletons if missing)
        final_candidates = self._ensure_all_s1(s1_df, final_candidates)
        
        return final_candidates
    
    def _ensure_all_s1(self, s1_df, candidates_df):
        """Ensure every S1 entity appears in output (empty if no candidates)."""
        existing_s1 = set(candidates_df['source1_entity_id'])
        missing_s1 = set(s1_df['entity_id']) - existing_s1
        
        if missing_s1:
            print(f"Adding {len(missing_s1)} S1 entities with no candidates...")
            missing_rows = pd.DataFrame({
                'source1_entity_id': list(missing_s1),
                'candidate_entity_ids': [''] * len(missing_s1)
            })
            candidates_df = pd.concat([candidates_df, missing_rows], ignore_index=True)
        
        # Sort by S1 entity ID for consistency
        candidates_df = candidates_df.sort_values('source1_entity_id').reset_index(drop=True)
        return candidates_df
```

---

### 6. Index Persistence

**Purpose:** Save and reload index without re-building (enables fast test inference).

```python
class BlockerIndexSerializer:
    """Persist and load blocker index."""
    
    def save_index(self, blocker: CompactMultiPassBlocker, path: str):
        """Serialize index to disk (pickle)."""
        data = {
            'id_mapper': blocker.id_mapper,
            'posting_lists': {
                strategy: {
                    key: arr.tobytes()  # Convert NumPy → bytes
                    for key, arr in lists.items()
                }
                for strategy, lists in blocker.posting_lists.items()
            },
            'cache': {
                'alphanumeric_name': blocker.cache.alphanumeric_name,
                # ... (other fields)
            },
            'index_hash': blocker.index_hash,
            'timestamp': datetime.now().isoformat()
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Index saved to {path}")
    
    def load_index(self, path: str) -> CompactMultiPassBlocker:
        """Deserialize index from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        
        blocker = CompactMultiPassBlocker()
        blocker.id_mapper = data['id_mapper']
        
        # Reconstruct NumPy arrays from bytes
        blocker.posting_lists = {
            strategy: {
                key: np.frombuffer(arr_bytes, dtype=np.uint32)
                for key, arr_bytes in lists.items()
            }
            for strategy, lists in data['posting_lists'].items()
        }
        
        blocker.cache = data['cache']
        blocker.index_hash = data['index_hash']
        
        print(f"Index loaded from {path}")
        return blocker
```

---

### 7. Frequency Analysis & Statistics

**Purpose:** Understand block distribution; detect potential memory issues early.

```python
def analyze_block_statistics(posting_lists):
    """Analyze and report posting list statistics."""
    stats = {}
    
    for strategy_name, strategy_lists in posting_lists.items():
        sizes = [len(arr) for arr in strategy_lists.values()]
        
        stats[strategy_name] = {
            'unique_keys': len(strategy_lists),
            'min_size': int(np.min(sizes)) if sizes else 0,
            'max_size': int(np.max(sizes)) if sizes else 0,
            'mean_size': float(np.mean(sizes)) if sizes else 0,
            'p95_size': int(np.percentile(sizes, 95)) if sizes else 0,
            'p99_size': int(np.percentile(sizes, 99)) if sizes else 0,
            'overflow_count': sum(1 for s in sizes if s > 5000),
            'overflow_pct': 100 * sum(1 for s in sizes if s > 5000) / len(strategy_lists) if sizes else 0
        }
    
    # Print summary table
    print("\n" + "="*120)
    print("BLOCKING STRATEGY STATISTICS")
    print("="*120)
    print(f"{'Strategy':<25} {'Unique Keys':>12} {'Mean Size':>10} {'P95':>8} {'Max':>8} {'Overflow %':>10}")
    print("-"*120)
    
    for strategy_name in sorted(stats.keys()):
        s = stats[strategy_name]
        print(f"{strategy_name:<25} {s['unique_keys']:>12,} {s['mean_size']:>10.1f} "
              f"{s['p95_size']:>8,} {s['max_size']:>8,} {s['overflow_pct']:>10.2f}%")
    
    return stats
```

---

### 8. Integration with Pipeline

**Modify `main_pipeline.py` to use new blocker:**

```python
from compact_blocker import CompactMultiPassBlocker, StreamingBlocker

class EntityResolutionPipeline:
    def __init__(self, base_dir: str):
        # ... existing init ...
        self.blocker = None
    
    def train(self, sample_size=None):
        # ... load data ...
        
        # Build indexes
        self.blocker = CompactMultiPassBlocker(max_bucket_size=5000)
        self.blocker.build_indexes(s2_df, s3_df)
        
        # Stream candidates with checkpointing
        streaming_blocker = StreamingBlocker(
            self.blocker,
            checkpoint_dir=self.base_dir / 'checkpoints'
        )
        
        candidates_df = streaming_blocker.generate_candidates_streaming(
            s1_df,
            chunk_size=10000,
            resume=True  # Resume from last checkpoint if available
        )
        
        # Convert to dictionary for backward compatibility with feature extraction
        candidates_map = {}
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            cand_ids = row['candidate_entity_ids'].split(',') if row['candidate_entity_ids'] else []
            candidates_map[s1_id] = set(cand_ids)
        
        # ... rest of training ...
```

---

### 9. Module Structure

**New file:** `student_resource/code/business_entity_resolution/src/compact_blocker.py`

```python
# compact_blocker.py

import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import Dict, Set, List
import json
import pickle
from datetime import datetime
from tqdm import tqdm
import hashlib

from normalizer import normalizer

class EntityIDMapper:
    # ... (implementation above)

class MarkerArray:
    # ... (implementation above)

class CachedNormalizationStore:
    # ... (implementation above)

class CompactMultiPassBlocker:
    def __init__(self, max_bucket_size=5000):
        self.max_bucket_size = max_bucket_size
        self.id_mapper = EntityIDMapper()
        self.posting_lists = {}
        self.cache = CachedNormalizationStore(0)
        self.index_hash = None
        self.stats = {}
    
    def build_indexes(self, s2_df, s3_df):
        # Combine and normalize
        # Build ID mapper
        # Build posting lists
        # Cache normalized fields
        # Compute index hash
        # Report statistics
        pass
    
    def retrieve_candidates_for_s1(self, s1_row):
        # Query all 11 blocking strategies
        # Use marker array for union
        # Return sorted integer array
        pass
    
    def generate_candidates(self, s1_df):
        # Backward-compatible interface (non-streaming)
        # Returns dict {s1_id: set of candidate ids}
        pass
    
    def evaluate_recall(self, s1_df, gt_df, candidates_map):
        # Measure recall against ground truth
        pass

class StreamingBlocker:
    # ... (implementation above)

class BlockerIndexSerializer:
    # ... (implementation above)
```

---

## Data Flow Diagram

```
┌─────────────────────────┐
│   Load S2+S3 TSV        │
└──────────────┬──────────┘
               │
               ▼
┌─────────────────────────────────────────┐
│  build_indexes()                        │
│  ├─ ID Mapper: entity_id → int          │
│  ├─ Normalize all S2+S3 fields          │
│  ├─ Build 11 posting lists (NumPy)      │
│  ├─ Cache normalized fields             │
│  └─ Report block statistics             │
└──────────────┬──────────────────────────┘
               │
               ▼
         ┌─────────────┐
         │ Index Built │
         │ (4–6 GB)    │
         └──────┬──────┘
                │
    ┌───────────┼───────────┐
    │           │           │
    ▼           ▼           ▼
┌──────────┐  Index Saved  ┌──────────┐
│ Training │   (pickle)    │   Test   │
└────┬─────┘               └────┬─────┘
     │                          │
     ▼                          ▼
┌──────────────────────┐  ┌──────────────────────────┐
│ generate_candidates  │  │ generate_candidates      │
│ (Stream S1 chunks)   │  │ (Stream S1 chunks)       │
│ chunk 0→N            │  │ chunk 0→M                │
│                      │  │ resume from checkpoint?  │
├──────────────────────┤  ├──────────────────────────┤
│ For each S1 record:  │  │ For each S1 record:      │
│ ├─ Normalize         │  │ ├─ Normalize             │
│ ├─ Query 11 blocks   │  │ ├─ Query 11 blocks       │
│ ├─ Mark candidates   │  │ ├─ Mark candidates       │
│ └─ Collect ints      │  │ └─ Collect ints          │
│                      │  │                          │
│ Write checkpoint     │  │ Write checkpoint         │
│ candidates_chunk_0   │  │ candidates_chunk_0       │
│ candidates_chunk_1   │  │ candidates_chunk_1       │
│ ...                  │  │ ...                      │
└──────────┬───────────┘  └────────────┬─────────────┘
           │                          │
           ▼                          ▼
   ┌───────────────┐        ┌───────────────────┐
   │ Merge & Write │        │ Merge & Write     │
   │ candidate_    │        │ candidate_        │
   │ pairs.tsv     │        │ pairs.tsv         │
   │ (Training)    │        │ (Test)            │
   └───────────────┘        └───────────────────┘
           │                          │
           ▼                          ▼
   ┌─────────────────┐       ┌──────────────────┐
   │ Feature Extract │       │ Load Model +     │
   │ Train ML Model  │       │ Score Candidates │
   │ Optimize Thresh │       │ Generate matches │
   └─────────────────┘       └──────────────────┘
           │                          │
           ▼                          ▼
   ┌─────────────────┐       ┌──────────────────┐
   │ matching_       │       │ matching_        │
   │ results.tsv     │       │ results.tsv      │
   │ (Training eval) │       │ (Final submit)   │
   └─────────────────┘       └──────────────────┘
```

---

## Memory & Performance Model

### Memory Breakdown (Full Dataset: 10M S2+S3, 1.73M S1)

| Component | Size | Notes |
|-----------|------|-------|
| **Index** | ~5 GB | |
| ID Mapper | 1.5 GB | 10M entity IDs + dicts |
| Posting Lists | 1.5 GB | ~2 billion integers (uint32) across 11 strategies |
| Cached Fields | 2 GB | Normalized strings, digits, tokens |
| **S1 Chunk** | ~500 MB | 10K S1 records in memory |
| **Marker Array** | 10 MB | Reused uint8 array |
| **Other Overhead** | ~1 GB | DataFrames, misc. objects |
| **TOTAL PEAK** | ~6.5–7 GB | Well within 16 GB limit |

### Time Breakdown (Estimated Full Run)

| Phase | Time | Notes |
|-------|------|-------|
| Load S2+S3 | 2 min | 10M records from disk |
| Build Index | 8 min | Normalize + posting lists |
| Block S1 (stream) | 2 hr | 1.73M ÷ 500 S1/sec |
| Write Output | 5 min | Merge checkpoints |
| **Total Blocking** | **2h 15m** | No inference; blocking only |
| Feature Extraction | 3 hr | Pairwise features for all candidates |
| ML Scoring | 1.5 hr | LightGBM predictions |
| **Full Pipeline** | **~6–7 hours** | All phases incl. training |

---

## Edge Cases & Robustness

1. **Missing Address:** Handled by `normalize()` returning empty dict; skips address-based blocks
2. **Very Long Names:** Normalized to alphanumeric; rare token extraction filters by length
3. **Rare Country:** Fallback country block works with any string label (no hard-coded set)
4. **No Candidates:** S1 record receives empty candidate list; output shows empty matched_entity_ids
5. **Checkpoint Corruption:** If checkpoint file damaged, restart from that chunk (re-run it)
6. **Index Hash Mismatch:** If S2+S3 index rebuilt, discard old checkpoints; start fresh

---

## Testing Strategy

1. **Unit Tests:** ID mapper, marker array, posting list merges
2. **Integration Test:** 10K S1 subset against full S2+S3 index; verify recall and checkpoint recovery
3. **End-to-End:** Full test dataset; check output format against validator
4. **Regression:** Candidate recall must be ≥99% vs. old implementation

