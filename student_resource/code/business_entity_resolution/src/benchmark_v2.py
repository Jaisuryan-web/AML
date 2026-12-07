#!/usr/bin/env python3
"""
Optimized benchmark with fast normalization and checkpointing.
Tests 10K S1 against full S2+S3 index.
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path

from blocker_v2 import OptimizedBlockerV2


def benchmark_v2_fast(s1_size: int = 10000):
    """
    Benchmark optimized blocker with fast normalization.
    """
    print("="*80)
    print(f"OPTIMIZED BLOCKER BENCHMARK: S1 sample = {s1_size:,}")
    print("="*80)
    
    base_dir = Path(__file__).parent.parent.parent.parent
    data_dir = base_dir / 'dataset' / 'train'
    
    # Load data
    print("\nLoading data...")
    s1_df_full = pd.read_csv(data_dir / 'train_source1.tsv', sep='\t')
    s2_df = pd.read_csv(data_dir / 'train_source2.tsv', sep='\t')
    s3_df = pd.read_csv(data_dir / 'train_source3.tsv', sep='\t')
    gt_df = pd.read_csv(data_dir / 'train_ground_truth.tsv', sep='\t')
    
    print(f"  Source-1 (full): {len(s1_df_full):,} records")
    print(f"  Source-2: {len(s2_df):,} records")
    print(f"  Source-3: {len(s3_df):,} records")
    print(f"  Ground truth: {len(gt_df):,} records")
    
    # Sample S1
    print(f"\nSampling {s1_size:,} S1 records...")
    s1_df = s1_df_full.sample(n=min(s1_size, len(s1_df_full)), random_state=42).reset_index(drop=True)
    gt_df_sample = gt_df[gt_df['source1_entity_id'].isin(s1_df['entity_id'])].reset_index(drop=True)
    
    print(f"  Sampled S1: {len(s1_df):,} records")
    print(f"  Matching ground truth: {len(gt_df_sample):,} records")
    
    # Build indexes
    print("\n" + "="*80)
    print("INDEX BUILDING")
    print("="*80)
    
    blocker = OptimizedBlockerV2(max_bucket_size=5000, chunk_size=5000)
    
    time_index_start = time.time()
    blocker.build_indexes_fast(s2_df, s3_df)
    time_index = time.time() - time_index_start
    
    # Generate candidates
    print("\n" + "="*80)
    print("CANDIDATE GENERATION")
    print("="*80)
    
    checkpoint_dir = base_dir / '.checkpoints' / f'blocker_v2_s1_{s1_size}'
    
    time_cand_start = time.time()
    candidates_map = blocker.generate_candidates_fast(s1_df, checkpoint_dir=checkpoint_dir)
    time_cand = time.time() - time_cand_start
    
    # Evaluate recall
    print("\n" + "="*80)
    print("RECALL EVALUATION")
    print("="*80)
    
    recall_stats = blocker.evaluate_recall(s1_df, gt_df_sample, candidates_map)
    
    # Summary
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)
    
    print(f"\nDataset:")
    print(f"  S1 (sample): {len(s1_df):,}")
    print(f"  S2+S3 (index): {len(s2_df) + len(s3_df):,}")
    print(f"  Ground truth: {len(gt_df_sample):,}")
    
    print(f"\nTiming:")
    print(f"  Index construction: {time_index:.1f}s")
    print(f"  Candidate generation: {time_cand:.1f}s ({len(s1_df)/time_cand:.1f} S1/sec)")
    print(f"  Total: {time_index + time_cand:.1f}s")
    
    total_s1_test = len(s1_df_full)
    estimated_time_full = time_index + (total_s1_test * time_cand / len(s1_df))
    
    print(f"\nEstimated Full Run ({total_s1_test:,} S1):")
    print(f"  Candidate generation: {estimated_time_full - time_index:.1f}s")
    print(f"  Total: {estimated_time_full / 60:.1f} minutes ({estimated_time_full / 3600:.2f} hours)")
    
    print(f"\nCandidate Statistics:")
    print(f"  Total S1: {blocker.stats['total_s1']:,}")
    print(f"  Total candidates: {blocker.stats['total_candidates']:,}")
    print(f"  Mean/S1: {blocker.stats['mean_candidates']:.1f}")
    print(f"  Median/S1: {blocker.stats['median_candidates']:.1f}")
    print(f"  P95/S1: {blocker.stats['p95_candidates']:.1f}")
    print(f"  P99/S1: {blocker.stats['p99_candidates']:.1f}")
    print(f"  Max/S1: {blocker.stats['max_candidates']:.0f}")
    print(f"  Singletons: {blocker.stats['zero_candidates']:,}")
    
    print(f"\nRecall (on {len(gt_df_sample):,} ground truth pairs):")
    print(f"  Recovered: {recall_stats['recovered_matches']:,}")
    print(f"  Missed: {recall_stats['missed_matches']:,}")
    print(f"  Recall: {recall_stats['candidate_recall']:.4f} ({recall_stats['candidate_recall']*100:.2f}%)")
    
    print("\n" + "="*80)
    
    return blocker, candidates_map, recall_stats


if __name__ == '__main__':
    # Run optimized benchmark
    blocker, candidates_map, recall_stats = benchmark_v2_fast(10000)
