# Implementation Plan: Memory-Efficient Blocker

## Overview

This plan implements a memory-efficient blocking redesign using compact integer-based posting lists, streaming S1 processing, and checkpoint-based recovery to handle 1.73M test S1 records against 9.97M S2+S3 records without memory errors.

## Tasks

- [x] 1. Set up core data structures in compact_blocker.py
  - [x] 1.1 Implement EntityIDMapper class
    - Create bidirectional entity ID ↔ integer mapping with add_entity, to_int, to_id, size methods
    - _Requirements: R2 (Memory-Efficient Data Structures)_
  
  - [x] 1.2 Implement MarkerArray class
    - Create reusable uint8 NumPy array with mark, collect, reset methods for candidate accumulation
    - _Requirements: R2 (Memory-Efficient Data Structures)_
  
  - [ ]* 1.3 Write unit tests for EntityIDMapper and MarkerArray
    - Test 1000 entity mapping, mark/collect/verify sorted output, reset/reuse 100 times
    - _Requirements: R2 (Memory-Efficient Data Structures)_

- [x] 2. Implement normalized field caching
  - [x] 2.1 Implement CachedNormalizationStore class
    - Create storage for 11 normalized field types (alphanumeric_name, alphanumeric_addr, name_prefix_3, name_suffix_3, addr_prefix_3, digits_name, digits_addr, rare_name_tokens, rare_addr_tokens, sorted_name_tokens, country) with dict-based lookups
    - _Requirements: R3 (Precomputed Normalization)_
  
  - [ ]* 2.2 Write tests for CachedNormalizationStore
    - Store/retrieve 100 records, measure memory for 10M entities, verify frozensets
    - _Requirements: R3 (Precomputed Normalization)_

- [x] 3. Implement posting list construction
  - [x] 3.1 Implement build_posting_lists function
    - Build all 13 blocking strategies (exact_name, exact_address, name_country, address_country, name_prefix_3, name_suffix_3, addr_prefix_3, rare_name_token, rare_addr_token, name_digits, addr_digits, sorted_name_tokens, country) as sorted NumPy uint32 arrays
    - Normalize S2+S3 records, populate cache, remove duplicates from posting lists
    - _Requirements: R1 (Multi-Pass Blocking), R2 (Memory-Efficient Data Structures)_
  
  - [ ]* 3.2 Write tests for posting list construction
    - Build on 1K records, verify non-empty, check all strategies present, verify sorted arrays
    - _Requirements: R1 (Multi-Pass Blocking)_

- [x] 4. Checkpoint - Ensure core data structures pass tests
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement block statistics analysis
  - [x] 5.1 Implement analyze_block_statistics function
    - Collect per-strategy stats (unique_keys, min/max/mean/p95/p99 sizes, overflow count/pct) and print formatted table
    - _Requirements: R6 (Frequent Block Analysis)_
  
  - [ ]* 5.2 Test block statistics on full S2+S3 index
    - Verify all strategies appear, check stats make sense (p95 ≤ max)
    - _Requirements: R6 (Frequent Block Analysis)_

- [x] 6. Implement per-S1 candidate retrieval
  - [x] 6.1 Implement retrieve_candidates_for_s1 function
    - Query all 13 blocking strategies for single S1 record, normalize S1 fields on-the-fly, skip blocks exceeding max_bucket_size, mark candidates in marker array, handle missing fields, return sorted integer array
    - _Requirements: R1 (Multi-Pass Blocking), R2 (Memory-Efficient Data Structures)_
  
  - [ ]* 6.2 Write tests for candidate retrieval
    - Test on 100 S1 records with full index, verify candidates exist, check recall if ground truth available, verify sorted output
    - _Requirements: R1 (Multi-Pass Blocking)_

- [x] 7. Implement index persistence
  - [x] 7.1 Implement save_index and load_index functions
    - Pickle entire blocker state (id_mapper, posting_lists as bytes, cache dicts, index_hash SHA-256 of S2+S3 dataframe, metadata)
    - _Requirements: R7 (Full Scalability)_
  
  - [x] 7.2 Write tests for index persistence
    - Build index on 1K records, save/load/verify identical, compare hash after save/load, measure I/O time on full index
    - _Requirements: R7 (Full Scalability)_

- [x] 8. Implement streaming S1 processor with checkpointing
  - [x] 8.1 Implement StreamingBlocker class
    - Create generate_candidates_streaming method with resume capability: check state file + index hash match, process S1 in chunks, write candidates_chunk_N.parquet, update state file after each chunk
    - _Requirements: R4 (Streaming/Chunked), R5 (Checkpoint-Based Recovery)_
  
  - [x] 8.2 Implement checkpoint merge logic
    - Merge all checkpoint files into single DataFrame, ensure all S1 entities present (add singletons if missing)
    - _Requirements: R4 (Streaming/Chunked), R5 (Checkpoint-Based Recovery)_
  
  - [x] 8.3 Write tests for streaming and checkpointing
    - Process 1K S1 in chunks of 100, stop/resume/verify no data loss, verify merge, check all S1 present
    - _Requirements: R5 (Checkpoint-Based Recovery)_

- [x] 9. Checkpoint - Ensure streaming blocker passes tests
  - Ensure all tests pass, ask the user if questions arise.

- [x] 10. Integrate with main pipeline
  - [x] 10.1 Update EntityResolutionPipeline.train() in main_pipeline.py
    - Replace MultiPassBlocker with CompactMultiPassBlocker, use StreamingBlocker for candidate generation, convert DataFrame to dict for backward compatibility
    - _Requirements: R9 (Pipeline Integration)_
  
  - [x] 10.2 Update predict_test() in main_pipeline.py
    - Load/rebuild blocker index, use StreamingBlocker for test set, write candidate_pairs.tsv from checkpoint merge
    - _Requirements: R9 (Pipeline Integration)_
  
  - [x] 10.3 Add command-line options
    - Add --blocker-index, --checkpoint-dir, --resume options
    - _Requirements: R9 (Pipeline Integration)_
  
  - [x] 10.4 Write integration tests
    - Run training on 10K S1 sample, run test on 10K S1 sample, verify outputs identical to old implementation
    - _Requirements: R9 (Pipeline Integration)_

- [x] 11. Benchmark on 10K S1 subset
  - [x] 11.1 Create benchmark_blocker.py script
    - Build index on full training S2+S3, generate candidates for 10K S1 subset, measure all metrics (time, memory, candidate stats, recall)
    - _Requirements: R8 (Candidate Recall Measurement), NF1 (Performance Targets)_
  
  - [x] 11.2 Run benchmark and validate targets
    - Verify recall ≥99%, speed ≥500 S1/sec, memory ≤8 GB, no MemoryError, output formatted report
    - _Requirements: R8 (Candidate Recall Measurement), NF1 (Performance Targets)_

- [x] 12. Checkpoint - Ensure benchmark meets targets
  - Ensure all tests pass, ask the user if questions arise.

- [x] 13. Run full test inference
  - [x] 13.1 Execute blocking on full test set (1.73M S1)
    - Load test S1/S2/S3, build or load index, stream candidates in chunks (10K-50K per chunk), write checkpoints, merge into candidate_pairs.tsv
    - _Requirements: R7 (Full Scalability), R10 (Output Correctness)_
  
  - [x] 13.2 Measure and validate full run metrics
    - Verify total time ≤4 hours, memory peak ≤16 GB, all S1 entities in output, spot-check candidates
    - _Requirements: R7 (Full Scalability), NF1 (Performance Targets)_

- [ ] 14. Final validation and output formatting
  - [x] 14.1 Score candidates and generate matching_results.tsv
    - Score all candidate pairs using ML model, apply optimized threshold, verify every matched ID in candidate_pairs.tsv
    - _Requirements: R10 (Output Correctness)_
  
  - [ ] 14.2 Run validation and generate summary report
    - Run utils/validate_submission.py (format, duplicates, IDs, S1 presence, matched IDs in candidates), generate summary report (total S1 entities, entities with matches, singletons, avg matches/matched entity, total candidate pairs, validation checks)
    - _Requirements: R10 (Output Correctness)_

## Notes

- Tasks marked with `*` are optional testing tasks and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Checkpoints ensure incremental validation
- Core data structures (Tasks 1-3) must complete before candidate retrieval (Task 6)
- Streaming implementation (Task 8) depends on candidate retrieval (Task 6)
- Benchmark (Task 11) validates approach before full test inference (Task 13)
- Total estimated time: 17-18 days with concurrent work on independent tasks

## Task Dependency Graph

```json
{
  "waves": [
    { "id": 0, "tasks": ["1.1", "1.2", "2.1"] },
    { "id": 1, "tasks": ["1.3", "2.2", "3.1"] },
    { "id": 2, "tasks": ["3.2", "5.1"] },
    { "id": 3, "tasks": ["5.2", "6.1"] },
    { "id": 4, "tasks": ["6.2", "7.1"] },
    { "id": 5, "tasks": ["7.2", "8.1"] },
    { "id": 6, "tasks": ["8.2", "8.3"] },
    { "id": 7, "tasks": ["10.1", "10.2", "10.3"] },
    { "id": 8, "tasks": ["10.4", "11.1"] },
    { "id": 9, "tasks": ["11.2"] },
    { "id": 10, "tasks": ["13.1"] },
    { "id": 11, "tasks": ["13.2", "14.1"] },
    { "id": 12, "tasks": ["14.2"] }
  ]
}
```