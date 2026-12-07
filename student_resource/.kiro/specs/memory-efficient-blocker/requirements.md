# Memory-Efficient Blocking Redesign — Requirements

## Executive Summary

The current multi-pass blocking implementation fails with MemoryError after indexing ~10M S2+S3 records and processing ~150K S1 records. The root cause is excessive Python set creation and union operations during candidate retrieval. This spec requires a redesign using compact integer-based posting lists, streaming/chunked S1 processing, and checkpoint-based recovery to enable full-scale entity resolution (1.73M test S1 records against 9.97M test S2+S3 records without OOM).

---

## Business Context

### Challenge Requirements (Immutable)
- **Input:** Source-1 (S1), Source-2 (S2), Source-3 (S3) TSV files with business entity data
- **Output:** Two TSV files:
  - `matching_results.tsv`: Final entity matches (S1 entity ID → comma-separated S2/S3 entity IDs)
  - `candidate_pairs.tsv`: Candidates passed to the ML matching model before final threshold filtering
- **Constraint:** Every predicted match must exist in candidate_pairs.tsv; every S1 entity must appear in both output files (empty if no candidates/matches)
- **Metric:** Macro F₀.₅ score (precision-heavy: 2× weight vs. recall)

### Previous Failure Context
- Training S2+S3 records indexed: 10,320,219
- Index construction time: ~3064 seconds (51 minutes)
- Processing reach: 150,536 / 2,206,821 S1 records before MemoryError
- Speed: ~18 S1/sec
- **Failure point:** Python set union inside `retrieve_candidates()` loop; temporary sets accumulated faster than garbage collection could reclaim

---

## Functional Requirements

### R1: High-Recall Multi-Pass Blocking (Preserved)

**Maintain all existing blocking strategies:**
1. **Exact name match** (normalized alphanumeric)
2. **Exact address match** (normalized alphanumeric)
3. **Name + Country** composite key
4. **Address + Country** composite key
5. **Name prefix/suffix** (3-character) for typo tolerance
6. **Rare name tokens** (length ≥ 6, non-stopword)
7. **Rare address tokens** (length ≥ 6, non-stopword)
8. **Name digits** (numeric sequences in name)
9. **Address digits** (house numbers, PINs, ZIPs)
10. **Sorted name tokens** (order-invariant matching)
11. **Country fallback** (when no other blocks match)

**Union semantics:** Candidates are the UNION of all applicable blocks for each S1 record (high recall).

**Blocking constraints:**
- `max_bucket_size=5000`: Do not add candidates from blocks exceeding 5000 records (prevent explosion from very common keys like country-level prefixes)
- Country fallback hard cap: 1000 candidates per S1 entity when no exact/rare matches found

### R2: Memory-Efficient Data Structures

**Index representation:**
- Use **integer-based posting lists** instead of Python sets:
  - Precompute a global entity ID → integer mapping (S2/S3 entity IDs → 0-indexed integers)
  - Store posting lists as NumPy arrays (uint32 or uint64, sorted)
  - Posting lists are immutable after index construction
  - No temporary Python sets during retrieval; use NumPy set operations (union via sorted-array merge)

**Candidate accumulation:**
- Use a **reusable integer marker array** (one boolean/uint8 array per S1 record):
  - Size: number of total S2+S3 records
  - Mark visited candidates with bit/boolean flags
  - Convert marked candidates to sorted integer array at the end
  - **Reuse** the same marker array across S1 records (reset for each entity)
  - Avoids creating Python sets for temporary candidate sets

**ID mapping:**
- Store bidirectional mapping: entity_id ↔ integer index
  - `id_to_int: Dict[str, int]`
  - `int_to_id: List[str]` (list indexed by integer)
  - Mapping size: ~10M for full dataset; acceptable overhead (~1 GB for 10M strings + indices)

### R3: Precomputed Normalization

**Cache normalized fields once during index construction:**
- For each S2+S3 record, compute and cache:
  - `alphanumeric_name`
  - `alphanumeric_addr`
  - `name_prefix_3`, `name_suffix_3`
  - `addr_prefix_3`
  - `digits_name`
  - `digits_addr`
  - `rare_name_tokens` (set of strings)
  - `rare_addr_tokens` (set of strings)
  - `sorted_name_tokens` (space-separated sorted tokens)

**Store in a compact structure:**
- NumPy record array or Parquet file (not repeated Python dict lookups)
- Allows O(1) retrieval during candidate generation for S1 records

**S1 normalization:**
- Normalize each S1 record on-the-fly during candidate retrieval (fast, per-record operation)
- Do NOT precompute S1 normalization; streaming means S1 records are processed in chunks

### R4: Streaming/Chunked S1 Processing

**Never accumulate entire S1 candidate matrix in memory:**
- Process S1 records in **chunks of C records** (e.g., C = 10,000)
- For each chunk:
  1. Load S1 chunk from disk
  2. Generate candidates for all S1 records in the chunk (using marker array)
  3. Write candidate chunk to TSV checkpoint file
  4. Discard chunk; proceed to next
  5. Memory consumption: O(C + |S2+S3|), independent of total S1 count

**Chunk size guidance:**
- Target: 100–200 MB per chunk
- Adjust based on available RAM and S2+S3 index size
- Typical: C = 10,000–50,000 S1 records per chunk

### R5: Checkpoint-Based Recovery

**Enable restart from last completed checkpoint:**
- After processing each S1 chunk, write a **checkpoint file**:
  - Format: Parquet or TSV with columns: `source1_entity_id`, `candidate_entity_ids` (comma-separated)
  - Location: `code/business_entity_resolution/checkpoints/candidates_chunk_<N>.parquet`
  - Atomic writes (write to temp file, rename to final)
- **State file:** `checkpoints/.blocker_state.json`:
  ```json
  {
    "last_completed_chunk": N,
    "total_chunks": M,
    "timestamp": "ISO-8601",
    "s1_total_count": ...,
    "s2_s3_index_hash": "..."
  }
  ```
- **Restart logic:**
  - On startup, check if state file exists and S2+S3 index hash matches
  - If yes: resume from `last_completed_chunk + 1`
  - If no: start from chunk 0 (index rebuilt; reset state)

**Final merge:**
- After all chunks completed, concatenate checkpoint files into single `candidate_pairs.tsv` in source order

### R6: Frequent Block Analysis & Overflow Prevention

**Analyze posting-list frequency:**
- During index construction, measure:
  - Number of unique posting lists per blocking strategy
  - Distribution of posting list sizes (min, max, mean, median, p95, p99)
  - Count of "very large" lists (>5000 records)
- Report statistics:
  ```
  Block Strategy | Unique Lists | Mean Size | P95 Size | Max Size | Overflow % (>5000)
  exact_name     | 1,234,567    | 2.1       | 5        | 45,000   | 0.02%
  country        | 3            | 3.4M      | 3.4M     | 3.4M     | 100% (skipped)
  ```

**Overflow handling:**
- Skip (do not add candidates from) any posting list exceeding `max_bucket_size`
- Log skipped blocks per S1 record (DEBUG level)
- Measure recall loss from skipping (if ground truth available)

### R7: Full Scalability

**Support full test dataset without OOM:**
- **Test S1 records:** ~1.73M
- **Test S2+S3 records:** ~9.97M
- **Required RAM:** ≤ 16 GB (typical production limit)
  - S2+S3 index in memory: ~4–6 GB
  - S1 chunk buffer + marker array: ~1–2 GB
  - Other overhead: ~1 GB
- **Estimated runtime:** ≤ 4 hours (streaming + ML scoring)

**Checkpoint strategy ensures:**
- If process crashes at 50%, restart completes in <2 hours (remaining 50%)
- No re-indexing required (index persists on disk)

### R8: Candidate Recall Measurement

**Benchmark against training ground truth:**
- Process a representative 10K–50K S1 subset from training data
- Measure:
  - **Candidate Recall:** % of true matches captured by blocking
  - **Average candidates/S1:** Mean, median, p95, p99, max
  - **Blocking efficiency:** Total candidate pairs vs. exhaustive (|S1| × |S2+S3|)

**Target:** ≥ 99% candidate recall (acceptable loss of <1% true matches due to blocking)

**Report format:**
```
Candidate Recall Benchmark (10K S1 subset, full S2+S3 index):
  True matches in subset: 15,234
  Recovered by blocking: 15,123
  Missed: 111
  Candidate Recall: 99.27%
  
  Candidate Count Statistics:
    Mean candidates/S1: 145.3
    Median: 98
    P95: 412
    P99: 1,203
    Max: 5,847
  
  Total candidate pairs: 1,453,000
  Exhaustive pairs: 99,700,000 (1.46% of exhaustive)
  
  Blocking strategies contribution:
    - exact_name: 625,000 pairs (43.0%)
    - exact_address: 201,500 pairs (13.9%)
    - rare_name_token: 312,000 pairs (21.5%)
    - ... (others)
```

### R9: Pipeline Integration

**Update pipeline to use new blocker:**
- `main_pipeline.py` loads new `CompactMultiPassBlocker` instead of `MultiPassBlocker`
- Same interface:
  - `build_indexes(s2_df, s3_df) → self`
  - `generate_candidates(s1_df, checkpoint_dir=None) → candidates_map (dict of sets for backward compat)`
  - `evaluate_recall(s1_df, ground_truth_df, candidates_map) → stats`
- **Backward compatibility:** Output dictionary {s1_entity_id: set of candidate IDs} for feature extraction (convert from integer arrays on-demand)

### R10: Output Correctness

**Guarantee challenge compliance:**
- **matching_results.tsv:** Every S1 entity has exactly one row; matched_entity_ids is comma-separated (no trailing commas); empty if no matches
- **candidate_pairs.tsv:** Same structure; candidates are the exact set passed to ML model scoring
- **Validation:** All matched IDs must exist in candidate_pairs.tsv (enforced in pipeline)
- Run `utils/validate_submission.py` before final submission

---

## Non-Functional Requirements

### NF1: Performance Targets

| Metric | Target | Notes |
|--------|--------|-------|
| Index construction time | < 10 minutes | Full S2+S3 dataset (10M records) |
| S1 processing speed | ≥ 500 S1/sec | Streaming chunks; faster than current ~18 S1/sec |
| Memory peak | ≤ 16 GB | Index + chunk buffer + overhead |
| Checkpoint latency | < 100 ms per chunk write | Async/buffered writes acceptable |
| Full test inference | < 4 hours | Index build (10 min) + blocking (2 hr) + ML scoring (1.5 hr) |

### NF2: Robustness

- **Graceful restart:** Crash → resume from last checkpoint without re-indexing
- **Index validation:** Checksum/hash verification to detect corruption
- **Error handling:** Missing fields (NaN addresses) handled without crashes; log warnings
- **Logging:** DEBUG, INFO, WARN, ERROR levels; structured JSON for monitoring

### NF3: Maintainability

- **Code structure:** Single `compact_blocker.py` module; clear separation of index building vs. candidate retrieval
- **Documentation:** Docstrings on all public methods; inline comments for complex bit/marker operations
- **Testing:** Unit tests for ID mapping, posting list operations, marker array logic; integration test on small dataset

---

## Success Criteria

1. ✅ **No MemoryError** on full test dataset (1.73M S1 × 9.97M S2+S3)
2. ✅ **Candidate recall ≥ 99%** on training 10K S1 benchmark
3. ✅ **Speed ≥ 500 S1/sec** (27× faster than previous 18 S1/sec)
4. ✅ **Complete in ≤ 4 hours** (index + blocking + scoring)
5. ✅ **Matching output format identical** to challenge spec
6. ✅ **Every matched ID exists in candidate_pairs.tsv**
7. ✅ **Checkpoint recovery works:** Stop/resume without data loss or re-indexing

---

## Out of Scope

- Machine learning model improvements (features, hyperparameters) — focus is blocking scalability
- Address normalization beyond existing `normalizer.py` logic
- External APIs, geocoding, business registries
- Distributed processing (single-machine optimization)
- GPU acceleration (NumPy operations assumed sufficient)
