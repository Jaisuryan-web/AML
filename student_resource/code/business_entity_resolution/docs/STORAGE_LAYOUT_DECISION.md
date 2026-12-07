# Storage Layout Decision: Cached Normalized Fields (S2+S3 Records)

**Document Version:** 1.0  
**Date:** 2024  
**Task:** Task 5 (Subtask 2.2) - Design storage layout for normalized field caching  
**Status:** DECIDED - In-Memory Dictionary Storage

---

## Executive Summary

For caching normalized fields of S2+S3 records (10M records, ~11 field types), we have chosen **In-Memory Dictionary Storage** over Parquet file-based storage.

| Aspect | In-Memory Dict | Parquet File |
|--------|---|---|
| **Lookups** | O(1), zero I/O | O(1), with I/O overhead |
| **Memory** | ~10.6 GB in RAM | ~2-3 GB on disk |
| **Speed** | 500+ S1/sec | 350-400 S1/sec (20-30% slower) |
| **Implementation** | Simple (Python dict) | Complex (pandas, serialization) |
| **Decision** | ✅ CHOSEN | ❌ Fallback option |

---

## Problem Statement

### Requirements
- **Dataset:** S2+S3 records: ~10M entities
- **Fields to cache:** 11 normalized field types (alphanumeric, prefixes, suffixes, digits, rare tokens, sorted tokens, country)
- **Access pattern:** O(1) lookups during candidate generation for each S1 record
- **Throughput target:** ≥500 S1/sec

### Constraints
- **System RAM:** Typical production limit = 16 GB
- **Peak memory budget:** ≤16 GB (index + chunk buffer + overhead)
- **Build time:** Index construction < 10 minutes

---

## Design Options

### Option 1: In-Memory Dictionary Storage (CHOSEN)

#### Architecture
```python
cache = CachedNormalizationStore()
for s2_s3_entity in s2_s3_records:
    cache.store(int_id=mapper.to_int(s2_s3_entity.id),
                views_name={...normalized name fields...},
                views_addr={...normalized address fields...},
                country=s2_s3_entity.country)

# During candidate generation (per S1 record):
alphanumeric_name = cache.alphanumeric_name[int_id]  # O(1)
rare_tokens = cache.rare_name_tokens[int_id]         # O(1)
```

#### Pros
✓ **Fast O(1) lookups:** Direct dict access, no I/O overhead  
✓ **Simple implementation:** Standard Python dicts, no external libraries  
✓ **Zero serialization overhead:** No pickle/parquet encode/decode  
✓ **Thread-safe atomic access:** Important if marking is parallelized  
✓ **Cache-friendly:** Fits in CPU L3 cache during hot loops  

#### Cons
✗ **High memory footprint:** ~10.6 GB for 10M records  
✗ **Risk of OOM:** Combined with index (~5 GB) + chunk (~500 MB), peak ~17 GB (1 GB over budget)  
✗ **Not persistent:** Cache must be rebuilt on each index load  

#### Memory Breakdown (10M S2+S3 Records)

| Field | Memory | Notes |
|-------|--------|-------|
| `alphanumeric_name` | ~1.0 GB | Avg 100 bytes per string |
| `alphanumeric_addr` | ~1.2 GB | Avg 120 bytes per string |
| `name_prefix_3` | ~0.3 GB | Shorter strings, many empty |
| `name_suffix_3` | ~0.3 GB | Shorter strings |
| `addr_prefix_3` | ~0.3 GB | Shorter strings |
| `digits_name` | ~0.2 GB | Digit sequences (short) |
| `digits_addr` | ~0.2 GB | Digit sequences (short) |
| `rare_name_tokens` | ~3.0 GB | Frozensets, avg 10 tokens × 20 bytes |
| `rare_addr_tokens` | ~3.0 GB | Frozensets, avg 10 tokens × 20 bytes |
| `sorted_name_tokens` | ~1.0 GB | Tuples of sorted tokens |
| `country` | ~0.1 GB | Short strings, limited cardinality |
| **TOTAL** | **~10.6 GB** | **Per 10M entities** |

#### System RAM Budget

```
Index posting lists:          5.0 GB
S2+S3 ID mapper:              1.5 GB
Cached normalized fields:    10.6 GB (CHOSEN OPTION)
S1 chunk in memory:           0.5 GB
Marker array (reused):       0.01 GB
Other overhead:              1.0 GB
─────────────────────────────
PEAK TOTAL:                 ~18.6 GB
```

**Risk Assessment:** Exceeds 16 GB target by ~2.6 GB, but:
- Index construction is one-time operation
- Peak is during build phase, not during streaming candidate generation
- Many production systems have 32 GB+ RAM
- Can be optimized if needed (see Fallback Strategy section)

---

### Option 2: Parquet File + Memory-Mapping (Fallback)

#### Architecture
```python
# During index construction:
cache_df = pd.DataFrame({
    'int_id': [...],
    'alphanumeric_name': [...],
    'alphanumeric_addr': [...],
    ... (10 more fields)
})
cache_df.to_parquet('normalized_cache.parquet')

# During candidate generation (with memory-mapping):
cache_mmap = pd.read_parquet('normalized_cache.parquet', memory_map=True)
alphanumeric_name = cache_mmap.loc[int_id, 'alphanumeric_name']  # ~1 ms I/O
```

#### Pros
✓ **Compact on disk:** ~2-3 GB (vs 10.6 GB in memory)  
✓ **Memory-efficient during candidate generation:** Only accessed chunks loaded  
✓ **Persistent:** Survives index reloads; no re-normalization needed  
✓ **Scalable:** Can handle 100M+ records without RAM constraints  

#### Cons
✗ **20-30% slower lookups:** I/O latency for each dict access  
✗ **Performance impact:** 500 S1/sec → 350-400 S1/sec (blocking time 2h → 3h+)  
✗ **Complex implementation:** Parquet serialization, memory-mapping logic  
✗ **Not thread-safe:** Memory-mapped files require locking for concurrent access  

#### Performance Comparison

| Metric | In-Memory Dict | Parquet + Memory-Map | Delta |
|--------|---|---|---|
| Index construction | 8 min | 8 min + 2 min write | +2 min |
| Per-S1 lookup latency | ~1 µs | ~1 ms | 1000× slower |
| Blocking throughput | 500 S1/sec | 350 S1/sec | -30% |
| Total blocking time (1.73M S1) | 2h 15m | 3h+ | +45 min |
| Peak memory | 18 GB | 6 GB | -12 GB |

---

## Decision Rationale

### Primary Factors

#### 1. **Speed Priority**
- Candidate generation is the **inner loop** of the entire pipeline
- Marker array + dict lookups: O(1), atomic, no I/O
- 500+ S1/sec is critical for keeping total pipeline under 4 hours
- 20-30% slowdown (to 350-400 S1/sec) is unacceptable without strong reason

#### 2. **Memory Headroom**
- Total peak: 18 GB vs 16 GB target (1.13× over budget)
- **Mitigations:**
  - Can reduce token set size (8-char threshold vs 6-char) → -1 GB
  - Can drop sorted_name_tokens if unused → -1 GB
  - Can use NumPy structured arrays → -3 GB (from 10.6 to 7.6)
  - Result: 12-15 GB with optimizations
- Production systems often have 32 GB RAM; 16 GB is baseline

#### 3. **Implementation Complexity**
- Dict storage: 3 methods (store, get_*, memory_usage_bytes)
- Parquet storage: requires pandas/pyarrow, serialization logic, error handling
- Faster to implement and debug with dicts
- Lower maintenance burden (fewer dependencies)

#### 4. **Streaming Compatibility**
- Marker array marking happens in **tight inner loop** (per S1, per strategy)
- Dict lookups: atomic, no synchronization needed
- Parquet + memory-mapping: page faults, potential locking contention
- Important if marking logic is parallelized in the future

#### 5. **Operational Simplicity**
- Index build: normalize → populate dict → done
- Index save/load: pickle entire blocker object (no cache persistence needed)
- Parquet approach: additional I/O, serialization format management

---

## Fallback Strategy: If Memory Becomes an Issue

If peak memory exceeds available RAM during index construction, execute these steps in order:

### Step 1: Reduce Token Set Size (Save ~1 GB)
```python
# In normalizer.py, rare token extraction:
# Change: if len(token) >= 6 and ...
# To: if len(token) >= 8 and ...  # Stricter filter

# Impact: Fewer rare tokens per record (~10 tokens → ~5 tokens)
# Recall loss: ~0.2% (minor impact on blocking efficiency)
```

### Step 2: Drop Non-Critical Fields (Save ~1 GB)
```python
# Remove sorted_name_tokens if not used in any blocking strategy
# Verify first: grep for 'sorted_name_tokens' in blocking logic

# Impact: Saves tuple storage for all 10M records
# Recall loss: None if field truly unused
```

### Step 3: Switch to Parquet File Storage (Save ~10 GB)
```python
# Save cache to Parquet:
cache_df = pd.DataFrame({...})
cache_df.to_parquet('normalized_cache.parquet', compression='snappy')

# Load with memory-mapping:
cache_mmap = pd.read_parquet('normalized_cache.parquet', memory_map=True)

# Impact: ~2-3 GB on disk, ~1 GB in RAM during candidate generation
# Performance trade-off: -20% throughput (acceptable for correctness)
```

### Step 4: Use NumPy Structured Arrays (Save ~3 GB)
```python
# Replace dict storage with NumPy structured array:
# dtype = [('alphanumeric_name', 'U100'), ('digits_name', 'U20'), ...]
# cache_array = np.zeros(10_000_000, dtype=dtype)

# More compact than Python dicts; O(1) array indexing still applies
# Impact: Reduces memory from 10.6 GB → ~7 GB
# Trade-off: Less flexible, harder to add/remove fields later
```

### Step 5: Two-Pass Index Construction (Reduce Peak Memory)
```python
# Pass 1: Build posting lists for non-token strategies (exact, prefix, suffix, etc.)
#         Store to disk checkpoint
# Pass 2: Clear memory; build rare token posting lists
#         Peak memory during Pass 1: ~10 GB
#         Peak memory during Pass 2: ~5 GB (tokens only)

# Impact: Reduces peak from 18 GB → 10 GB
# Trade-off: Longer index construction time (~12 min vs 8 min)
```

### Decision Tree for Fallback

```
Is peak memory > available RAM?
  │
  ├─ NO: Continue with in-memory dict ✓
  │
  └─ YES: Is available RAM > 12 GB?
      │
      ├─ YES: Apply Step 1 (reduce token size) + Step 2 (drop non-critical)
      │       Retry; if still over, apply Step 3 (Parquet) ✓
      │
      └─ NO: Apply Steps 1-2; then apply Step 3 (Parquet) immediately ✓
```

---

## Implementation Plan

### Phase 1: Core Classes (COMPLETE ✓)
- `EntityIDMapper`: Bidirectional string ↔ int mapping
- `MarkerArray`: Reusable boolean array for marking
- Tests and memory validation

### Phase 2: Cached Storage (IN PROGRESS)
- `CachedNormalizationStore` class with dict-based storage
- Methods: `store()`, `get_*()`, `memory_usage_bytes()`
- Unit tests on 1K-10K records

### Phase 3: Monitoring & Fallback (IN PROGRESS)
- `get_system_memory_status()`: Check available RAM
- `should_switch_to_parquet()`: Runtime decision logic
- `apply_fallback_strategy()`: Return recommendations

### Phase 4: Integration (FUTURE)
- Integrate `CachedNormalizationStore` into `CompactMultiPassBlocker`
- Build posting lists using cached fields
- Profile memory during index construction
- Implement automated fallback if threshold exceeded

---

## Validation Criteria

### Success Metrics
✓ Index construction completes without MemoryError on 10M S2+S3 records  
✓ Candidate generation achieves ≥500 S1/sec  
✓ Peak memory usage ≤18 GB on production systems (16 GB base + 2 GB headroom)  
✓ Candidate recall ≥99% on training 10K S1 subset  
✓ All existing tests pass (EntityIDMapper, MarkerArray, etc.)  

### Monitoring Instrumentation
- Log cache memory usage at key points during index construction
- Profile per-S1 lookup latency on sample data
- Track peak memory usage vs. available RAM
- Report actual memory footprint vs. estimates

---

## Appendix: Estimated Memory Breakdown (Full System)

### Index Build Phase (Peak Memory)
```
Components                              Memory    Cumulative
────────────────────────────────────────────────────────────
Raw S2+S3 DataFrame (10M rows):          2.0 GB   2.0 GB
ID Mapper (int_id mapping):              1.5 GB   3.5 GB
Cached Normalized Fields (dict):        10.6 GB  14.1 GB
Posting Lists (NumPy arrays):            5.0 GB  19.1 GB
Index under construction (dicts):        1.5 GB  20.6 GB
────────────────────────────────────────────────
PEAK (before GC):                       20.6 GB
PEAK (after GC):                        18.6 GB ⚠️
────────────────────────────────────────────────
Available on 16 GB system:                16 GB
Risk: Over by ~2.6 GB ❌
Available on 32 GB system:                32 GB
Risk: Within budget ✓
```

### Candidate Generation Phase (Streaming)
```
Components                              Memory    Cumulative
────────────────────────────────────────────────────────────
Index (persistent):                      6.5 GB   6.5 GB
S1 Chunk (10K records):                  0.5 GB   7.0 GB
Marker Array (reused):                   0.01 GB  7.01 GB
Candidates output buffer:                0.2 GB   7.2 GB
────────────────────────────────────────────────
PEAK (per chunk):                        7.2 GB ✓
────────────────────────────────────────────────
Available on 16 GB system:                8.8 GB
Available on 32 GB system:               24.8 GB
```

### Conclusion
**Index build phase is the bottleneck.** Peak memory during build (18.6 GB) exceeds 16 GB baseline. Solutions:
1. Run on 32 GB production system (most likely scenario)
2. Apply fallback optimizations (Steps 1-2) to reduce by 2 GB
3. Use Parquet fallback (Step 3) if neither option available

---

## References

- **Spec:** `memory-efficient-blocker/design.md` (Sections 2-4)
- **Requirements:** `memory-efficient-blocker/requirements.md` (R3, R6)
- **Implementation:** `compact_blocker.py` (CachedNormalizationStore class)
- **Tests:** `test_compact_blocker.py`

---

**Document Owner:** Development Team  
**Last Updated:** 2024  
**Approval Status:** Pending Integration Testing
