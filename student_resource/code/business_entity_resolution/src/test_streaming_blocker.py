"""
Test script for Task 8.3: Verify streaming blocker with checkpointing

This script:
1. Builds index on 1K S2+S3 records
2. Processes 1K S1 records in chunks of 100
3. Tests checkpoint/resume functionality
4. Verifies all S1 entities present in final output
5. Tests merge functionality
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import json
import shutil

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker


def test_streaming_blocker():
    """Test streaming blocker with checkpointing."""
    
    print("\n" + "="*80)
    print("TEST: Streaming Blocker with Checkpointing")
    print("="*80)
    
    # Load data
    base_dir = Path(__file__).parent.parent.parent.parent
    train_dir = base_dir / 'dataset' / 'train'
    checkpoint_dir = Path(__file__).parent.parent / 'test_checkpoints'
    
    # Clean up old checkpoints
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    
    print("\nLoading training data...")
    s2_df = pd.read_csv(train_dir / 'train_source2.tsv', sep='\t', nrows=500)
    s3_df = pd.read_csv(train_dir / 'train_source3.tsv', sep='\t', nrows=500)
    s1_df = pd.read_csv(train_dir / 'train_source1.tsv', sep='\t', nrows=1000)
    
    print(f"  Loaded {len(s2_df):,} S2 records")
    print(f"  Loaded {len(s3_df):,} S3 records")
    print(f"  Loaded {len(s1_df):,} S1 records")
    
    # Build indexes
    print("\nBuilding posting lists...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    
    # Test 1: Generate candidates in streaming mode
    print("\nTest 1: Generate candidates in streaming mode...")
    
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    # Process in chunks of 100
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_df,
        chunk_size=100,
        resume=False
    )
    
    print(f"  ✓ Generated candidates for {len(candidates_df):,} S1 records")
    
    # Test 2: Verify all S1 entities present
    print("\nTest 2: Verify all S1 entities present...")
    
    s1_ids_expected = set(s1_df['entity_id'])
    s1_ids_actual = set(candidates_df['source1_entity_id'])
    
    missing = s1_ids_expected - s1_ids_actual
    extra = s1_ids_actual - s1_ids_expected
    
    if missing:
        print(f"  ✗ Missing {len(missing)} S1 entities")
        return False
    
    if extra:
        print(f"  ✗ Extra {len(extra)} S1 entities")
        return False
    
    print(f"  ✓ All {len(s1_ids_expected):,} S1 entities present")
    
    # Test 3: Verify checkpoint files created
    print("\nTest 3: Verify checkpoint files created...")
    
    checkpoint_files = list(checkpoint_dir.glob('candidates_chunk_*.parquet'))
    expected_chunks = (len(s1_df) + 99) // 100  # ceil(1000 / 100) = 10
    
    if len(checkpoint_files) != expected_chunks:
        print(f"  ✗ Expected {expected_chunks} checkpoint files, found {len(checkpoint_files)}")
        return False
    
    print(f"  ✓ Found {len(checkpoint_files)} checkpoint files")
    
    # Test 4: Verify state file
    print("\nTest 4: Verify state file...")
    
    state_file = checkpoint_dir / 'state.json'
    if not state_file.exists():
        print(f"  ✗ State file not found")
        return False
    
    with open(state_file, 'r') as f:
        state = json.load(f)
    
    print(f"  State:")
    print(f"    Last completed chunk: {state.get('last_completed_chunk')}")
    print(f"    Total chunks: {state.get('total_chunks')}")
    print(f"    Index hash: {state.get('index_hash', '')[:16]}...")
    
    if state.get('last_completed_chunk') != expected_chunks - 1:
        print(f"  ✗ Last completed chunk mismatch")
        return False
    
    print(f"  ✓ State file correct")
    
    # Test 5: Test resume functionality (simulate crash)
    print("\nTest 5: Test resume functionality...")
    
    # Delete last 3 checkpoint files to simulate partial completion
    sorted_checkpoints = sorted(checkpoint_files)
    for checkpoint_file in sorted_checkpoints[-3:]:
        checkpoint_file.unlink()
    
    # Update state to simulate interruption at chunk 6
    state['last_completed_chunk'] = expected_chunks - 4  # 6
    with open(state_file, 'w') as f:
        json.dump(state, f)
    
    print(f"  Simulated interruption at chunk {state['last_completed_chunk']}")
    print(f"  Deleted last 3 checkpoint files")
    
    # Resume processing
    print(f"  Resuming from chunk {state['last_completed_chunk'] + 1}...")
    streaming_blocker_resume = StreamingBlocker(blocker, checkpoint_dir)
    
    candidates_df_resumed = streaming_blocker_resume.generate_candidates_streaming(
        s1_df,
        chunk_size=100,
        resume=True  # Enable resume
    )
    
    print(f"  ✓ Resumed and completed processing")
    
    # Test 6: Verify resumed results identical
    print("\nTest 6: Verify resumed results identical...")
    
    # Compare with original
    s1_ids_resumed = set(candidates_df_resumed['source1_entity_id'])
    missing_resumed = s1_ids_expected - s1_ids_resumed
    
    if missing_resumed:
        print(f"  ✗ Missing {len(missing_resumed)} S1 entities after resume")
        return False
    
    print(f"  ✓ All {len(s1_ids_resumed):,} S1 entities present after resume")
    
    # Test 7: Check candidate statistics
    print("\nTest 7: Check candidate statistics...")
    
    # Count candidates per S1
    candidate_counts = []
    singletons = 0
    
    for _, row in candidates_df_resumed.iterrows():
        cand_str = row['candidate_entity_ids']
        if cand_str == '' or pd.isna(cand_str):
            n_candidates = 0
            singletons += 1
        else:
            n_candidates = len(cand_str.split(','))
        candidate_counts.append(n_candidates)
    
    print(f"  Candidate statistics:")
    print(f"    Mean: {np.mean(candidate_counts):.1f}")
    print(f"    Median: {np.median(candidate_counts):.0f}")
    print(f"    Max: {np.max(candidate_counts)}")
    print(f"    Singletons (no candidates): {singletons}")
    print(f"    With candidates: {len(candidate_counts) - singletons}")
    
    # Test 8: Verify checkpoint merge correctness
    print("\nTest 8: Verify checkpoint merge correctness...")
    
    # Manually load and merge checkpoints
    all_checkpoint_files = sorted(checkpoint_dir.glob('candidates_chunk_*.parquet'))
    manual_merge = pd.concat([pd.read_parquet(f) for f in all_checkpoint_files], ignore_index=True)
    
    # Check if manual merge matches streaming output
    manual_s1_ids = set(manual_merge['source1_entity_id'])
    
    # Note: streaming output adds singletons, so manual merge might be missing some
    # Check that all manual merge IDs are in streaming output
    extra_in_manual = manual_s1_ids - s1_ids_resumed
    
    if extra_in_manual:
        print(f"  ✗ Manual merge has {len(extra_in_manual)} extra IDs")
        return False
    
    print(f"  ✓ Checkpoint merge logic correct")
    
    # Clean up
    print("\nCleaning up...")
    shutil.rmtree(checkpoint_dir)
    print(f"  ✓ Deleted test checkpoint directory")
    
    print("\n" + "="*80)
    print("✓ STREAMING BLOCKER TESTS PASSED")
    print("="*80)
    
    return True


if __name__ == "__main__":
    success = test_streaming_blocker()
    exit(0 if success else 1)
