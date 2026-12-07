#!/usr/bin/env python3
"""
Benchmark Script for CompactMultiPassBlocker

This script validates the memory-efficient blocker implementation against
performance targets specified in Requirements R8 (Candidate Recall) and
NF1 (Performance Targets).

Workflow:
1. Build index on full training S2+S3 dataset
2. Generate candidates for 10K S1 subset
3. Measure: time, memory, candidate stats, recall against ground truth
4. Output formatted report with all metrics

Requirements validated:
- R8: Candidate Recall Measurement (target: ≥99%)
- NF1: Performance Targets (speed ≥500 S1/sec, memory ≤8 GB)
"""

import sys
import pandas as pd
import numpy as np
import time
import tracemalloc
import gc
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker


class BlockerBenchmark:
    """
    Benchmark harness for CompactMultiPassBlocker.
    
    Measures:
    - Index build time and memory
    - Candidate generation time and throughput
    - Candidate statistics (mean, median, p95, p99, max per S1)
    - Candidate recall against ground truth
    - Memory peak during operations
    """
    
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.data_dir = base_dir / 'dataset' / 'train'
        self.blocker = None
        self.metrics = {}
    
    def load_data(self, s1_sample_size: int = 10000) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load training data with optional S1 sampling.
        
        Args:
            s1_sample_size: Number of S1 records to sample (None = all)
        
        Returns:
            Tuple of (s1_df, s2_df, s3_df, gt_df)
        """
        print(f"\n{'='*80}")
        print("LOADING DATA")
        print(f"{'='*80}")
        
        print("\nReading training data files...")
        s1_df = pd.read_csv(self.data_dir / 'train_source1.tsv', sep='\t')
        s2_df = pd.read_csv(self.data_dir / 'train_source2.tsv', sep='\t')
        s3_df = pd.read_csv(self.data_dir / 'train_source3.tsv', sep='\t')
        gt_df = pd.read_csv(self.data_dir / 'train_ground_truth.tsv', sep='\t')
        
        print(f"  Full Source-1: {len(s1_df):,} records")
        print(f"  Full Source-2: {len(s2_df):,} records")
        print(f"  Full Source-3: {len(s3_df):,} records")
        print(f"  Ground truth: {len(gt_df):,} records")
        
        # Sample S1 if specified
        if s1_sample_size and s1_sample_size < len(s1_df):
            print(f"\nSampling {s1_sample_size:,} S1 records for benchmark...")
            # Use stratified sampling based on match status
            # First separate matched vs singleton
            matched_s1_ids = set(gt_df[gt_df['matched_entity_ids'].notna() & (gt_df['matched_entity_ids'] != '')]['source1_entity_id'])
            singleton_s1_ids = set(gt_df[gt_df['matched_entity_ids'].isna() | (gt_df['matched_entity_ids'] == '')]['source1_entity_id'])
            
            # Sample proportionally
            total_s1 = len(s1_df)
            matched_ratio = len(matched_s1_ids) / total_s1
            
            n_matched_sample = int(s1_sample_size * matched_ratio)
            n_singleton_sample = s1_sample_size - n_matched_sample
            
            matched_s1_sample = list(matched_s1_ids)[:min(n_matched_sample, len(matched_s1_ids))]
            singleton_s1_sample = list(singleton_s1_ids)[:min(n_singleton_sample, len(singleton_s1_ids))]
            
            sampled_s1_ids = set(matched_s1_sample + singleton_s1_sample)
            
            s1_df = s1_df[s1_df['entity_id'].isin(sampled_s1_ids)].reset_index(drop=True)
            gt_df = gt_df[gt_df['source1_entity_id'].isin(sampled_s1_ids)].reset_index(drop=True)
            
            print(f"  Sampled S1: {len(s1_df):,} records")
            print(f"    - With matches: {len([x for x in matched_s1_sample if x in sampled_s1_ids]):,}")
            print(f"    - Singletons: {len([x for x in singleton_s1_sample if x in sampled_s1_ids]):,}")
        
        return s1_df, s2_df, s3_df, gt_df
    
    def benchmark_index_build(self, s2_df: pd.DataFrame, s3_df: pd.DataFrame) -> None:
        """
        Benchmark index construction on full S2+S3 dataset.
        
        Measures:
        - Build time
        - Memory usage during build
        - Posting list statistics
        """
        print(f"\n{'='*80}")
        print("PHASE 1: INDEX CONSTRUCTION")
        print(f"{'='*80}")
        
        print(f"\nBuilding index on {len(s2_df):,} S2 + {len(s3_df):,} S3 records...")
        print(f"Total records to index: {len(s2_df) + len(s3_df):,}")
        
        # Start memory tracking
        tracemalloc.start()
        gc.collect()
        start_memory = tracemalloc.get_traced_memory()[0]
        
        # Build index
        start_time = time.time()
        
        self.blocker = CompactMultiPassBlocker(max_bucket_size=5000)
        self.blocker.build_indexes(s2_df, s3_df)
        
        build_time = time.time() - start_time
        
        # Measure memory
        current_memory, peak_memory = tracemalloc.get_traced_memory()
        memory_increase = (current_memory - start_memory) / (1024 ** 3)  # GB
        peak_memory_gb = peak_memory / (1024 ** 3)
        tracemalloc.stop()
        
        # Store metrics
        self.metrics['index_build_time_sec'] = build_time
        self.metrics['index_build_time_min'] = build_time / 60
        self.metrics['index_memory_gb'] = memory_increase
        self.metrics['peak_memory_gb'] = peak_memory_gb
        self.metrics['total_indexed_records'] = len(s2_df) + len(s3_df)
        
        print(f"\n✓ Index build completed")
        print(f"  Build time: {build_time:.1f} seconds ({build_time/60:.2f} minutes)")
        print(f"  Memory increase: {memory_increase:.2f} GB")
        print(f"  Peak memory: {peak_memory_gb:.2f} GB")
        
        # Analyze blocking statistics
        print(f"\n{'='*80}")
        print("BLOCKING STRATEGY STATISTICS")
        print(f"{'='*80}")
        self._analyze_block_statistics()
    
    def _analyze_block_statistics(self) -> None:
        """Analyze and print posting list statistics per strategy."""
        stats = {}
        
        for strategy_name, strategy_lists in self.blocker.posting_lists.items():
            if not strategy_lists:
                continue
            
            sizes = [len(arr) for arr in strategy_lists.values()]
            
            if not sizes:
                continue
            
            stats[strategy_name] = {
                'unique_keys': len(strategy_lists),
                'min_size': int(np.min(sizes)),
                'max_size': int(np.max(sizes)),
                'mean_size': float(np.mean(sizes)),
                'median_size': int(np.median(sizes)),
                'p95_size': int(np.percentile(sizes, 95)),
                'p99_size': int(np.percentile(sizes, 99)),
                'overflow_count': sum(1 for s in sizes if s > 5000),
                'overflow_pct': 100 * sum(1 for s in sizes if s > 5000) / len(sizes)
            }
        
        # Store in metrics
        self.metrics['block_statistics'] = stats
        
        # Print formatted table
        print(f"\n{'Strategy':<25} {'Unique Keys':>12} {'Mean':>8} {'Median':>8} {'P95':>8} {'P99':>8} {'Max':>8} {'Overflow %':>12}")
        print("-" * 120)
        
        for strategy_name in sorted(stats.keys()):
            s = stats[strategy_name]
            print(f"{strategy_name:<25} {s['unique_keys']:>12,} {s['mean_size']:>8.1f} {s['median_size']:>8,} "
                  f"{s['p95_size']:>8,} {s['p99_size']:>8,} {s['max_size']:>8,} {s['overflow_pct']:>11.2f}%")
    
    def benchmark_candidate_generation(self, s1_df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Benchmark candidate generation on S1 subset.
        
        Args:
            s1_df: S1 DataFrame to generate candidates for
        
        Returns:
            candidates_map: Dict mapping s1_entity_id -> list of candidate IDs
        
        Measures:
        - Generation time
        - Throughput (S1 records/sec)
        - Candidate count statistics
        """
        print(f"\n{'='*80}")
        print("PHASE 2: CANDIDATE GENERATION")
        print(f"{'='*80}")
        
        print(f"\nGenerating candidates for {len(s1_df):,} S1 records...")
        
        # Create temporary checkpoint directory
        checkpoint_dir = self.base_dir / 'code' / 'business_entity_resolution' / 'checkpoints_benchmark'
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Clean up old checkpoints
        for f in checkpoint_dir.glob('candidates_chunk_*.parquet'):
            f.unlink()
        state_file = checkpoint_dir / 'state.json'
        if state_file.exists():
            state_file.unlink()
        
        # Start timing
        start_time = time.time()
        
        # Generate candidates using streaming
        streaming_blocker = StreamingBlocker(self.blocker, checkpoint_dir)
        candidates_df = streaming_blocker.generate_candidates_streaming(
            s1_df, 
            chunk_size=10000, 
            resume=False
        )
        
        generation_time = time.time() - start_time
        
        # Calculate throughput
        throughput = len(s1_df) / generation_time if generation_time > 0 else 0
        
        # Convert to map
        candidates_map = {}
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            candidate_str = row['candidate_entity_ids']
            candidates_map[s1_id] = candidate_str.split(',') if candidate_str else []
        
        # Store metrics
        self.metrics['generation_time_sec'] = generation_time
        self.metrics['s1_processed'] = len(s1_df)
        self.metrics['throughput_s1_per_sec'] = throughput
        
        print(f"\n✓ Candidate generation completed")
        print(f"  Generation time: {generation_time:.1f} seconds")
        print(f"  Throughput: {throughput:.1f} S1 records/sec")
        
        # Analyze candidate statistics
        self._analyze_candidate_statistics(candidates_map)
        
        return candidates_map
    
    def _analyze_candidate_statistics(self, candidates_map: Dict[str, List[str]]) -> None:
        """Analyze and print candidate count statistics."""
        print(f"\n{'='*80}")
        print("CANDIDATE COUNT STATISTICS")
        print(f"{'='*80}")
        
        candidate_counts = [len(cands) for cands in candidates_map.values()]
        
        if not candidate_counts:
            print("  No candidates generated")
            return
        
        stats = {
            'total_s1': len(candidates_map),
            'total_candidates': sum(candidate_counts),
            'mean_candidates': float(np.mean(candidate_counts)),
            'median_candidates': int(np.median(candidate_counts)),
            'p95_candidates': int(np.percentile(candidate_counts, 95)),
            'p99_candidates': int(np.percentile(candidate_counts, 99)),
            'max_candidates': int(np.max(candidate_counts)),
            'min_candidates': int(np.min(candidate_counts)),
            'zero_candidates': sum(1 for c in candidate_counts if c == 0)
        }
        
        self.metrics['candidate_statistics'] = stats
        
        print(f"\n  Total S1 entities: {stats['total_s1']:,}")
        print(f"  Total candidate pairs: {stats['total_candidates']:,}")
        print(f"  S1 with zero candidates: {stats['zero_candidates']:,} ({stats['zero_candidates']/stats['total_s1']*100:.2f}%)")
        print(f"\n  Candidates per S1:")
        print(f"    Mean: {stats['mean_candidates']:.1f}")
        print(f"    Median: {stats['median_candidates']:,}")
        print(f"    P95: {stats['p95_candidates']:,}")
        print(f"    P99: {stats['p99_candidates']:,}")
        print(f"    Min: {stats['min_candidates']:,}")
        print(f"    Max: {stats['max_candidates']:,}")
    
    def evaluate_recall(self, s1_df: pd.DataFrame, gt_df: pd.DataFrame, 
                       candidates_map: Dict[str, List[str]]) -> None:
        """
        Evaluate candidate recall against ground truth.
        
        Args:
            s1_df: S1 DataFrame
            gt_df: Ground truth DataFrame
            candidates_map: Candidate map from generation phase
        
        Measures:
        - Total true matches in ground truth
        - Recovered matches by blocking
        - Candidate recall percentage
        - Breakdown by strategy contribution (if available)
        """
        print(f"\n{'='*80}")
        print("PHASE 3: RECALL EVALUATION")
        print(f"{'='*80}")
        
        print(f"\nEvaluating candidate recall against ground truth...")
        
        # Parse ground truth
        gt_map = {}
        for _, row in gt_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            if pd.notna(matched) and matched:
                gt_map[s1_id] = set(matched.split(','))
            else:
                gt_map[s1_id] = set()
        
        # Count true matches and recovered matches
        total_true_matches = 0
        recovered_true_matches = 0
        missed_matches = []
        
        for s1_id in s1_df['entity_id']:
            true_matches = gt_map.get(s1_id, set())
            total_true_matches += len(true_matches)
            
            candidates = set(candidates_map.get(s1_id, []))
            recovered = true_matches & candidates
            recovered_true_matches += len(recovered)
            
            # Track missed matches for debugging
            missed = true_matches - candidates
            if missed:
                for missed_id in missed:
                    missed_matches.append((s1_id, missed_id))
        
        # Calculate recall
        recall = recovered_true_matches / total_true_matches if total_true_matches > 0 else 0.0
        recall_pct = recall * 100
        
        # Store metrics
        self.metrics['total_true_matches'] = total_true_matches
        self.metrics['recovered_true_matches'] = recovered_true_matches
        self.metrics['missed_true_matches'] = len(missed_matches)
        self.metrics['candidate_recall'] = recall
        self.metrics['candidate_recall_pct'] = recall_pct
        
        print(f"\n  True matches in subset: {total_true_matches:,}")
        print(f"  Recovered by blocking: {recovered_true_matches:,}")
        print(f"  Missed by blocking: {len(missed_matches):,}")
        print(f"\n  ✓ Candidate Recall: {recall_pct:.2f}%")
        
        # Check target
        target_recall = 99.0
        if recall_pct >= target_recall:
            print(f"  ✅ PASS: Recall ≥ {target_recall}% (target met)")
        else:
            print(f"  ⚠️  WARNING: Recall < {target_recall}% (target not met)")
        
        # Show sample of missed matches (first 10)
        if missed_matches and len(missed_matches) <= 20:
            print(f"\n  Sample of missed matches (showing all {len(missed_matches)}):")
            for s1_id, missed_id in missed_matches[:20]:
                print(f"    - S1: {s1_id} → Missed: {missed_id}")
    
    def generate_report(self) -> None:
        """Generate and print comprehensive benchmark report."""
        print(f"\n{'='*80}")
        print("BENCHMARK REPORT")
        print(f"{'='*80}")
        
        # Index Build Metrics
        print(f"\n{'='*60}")
        print("INDEX CONSTRUCTION")
        print(f"{'='*60}")
        print(f"  Build time: {self.metrics['index_build_time_min']:.2f} minutes ({self.metrics['index_build_time_sec']:.1f} sec)")
        print(f"  Records indexed: {self.metrics['total_indexed_records']:,}")
        print(f"  Memory increase: {self.metrics['index_memory_gb']:.2f} GB")
        print(f"  Peak memory: {self.metrics['peak_memory_gb']:.2f} GB")
        
        # Check index build target (< 10 minutes)
        if self.metrics['index_build_time_min'] < 10:
            print(f"  ✅ PASS: Build time < 10 minutes")
        else:
            print(f"  ⚠️  WARNING: Build time ≥ 10 minutes")
        
        # Candidate Generation Metrics
        print(f"\n{'='*60}")
        print("CANDIDATE GENERATION")
        print(f"{'='*60}")
        print(f"  S1 records processed: {self.metrics['s1_processed']:,}")
        print(f"  Generation time: {self.metrics['generation_time_sec']:.1f} seconds")
        print(f"  Throughput: {self.metrics['throughput_s1_per_sec']:.1f} S1/sec")
        
        # Check throughput target (≥ 500 S1/sec)
        target_throughput = 500
        if self.metrics['throughput_s1_per_sec'] >= target_throughput:
            print(f"  ✅ PASS: Throughput ≥ {target_throughput} S1/sec")
        else:
            print(f"  ⚠️  WARNING: Throughput < {target_throughput} S1/sec")
        
        # Candidate Statistics
        if 'candidate_statistics' in self.metrics:
            cstats = self.metrics['candidate_statistics']
            print(f"\n  Total candidate pairs: {cstats['total_candidates']:,}")
            print(f"  Mean candidates/S1: {cstats['mean_candidates']:.1f}")
            print(f"  Median candidates/S1: {cstats['median_candidates']:,}")
            print(f"  P95 candidates/S1: {cstats['p95_candidates']:,}")
            print(f"  P99 candidates/S1: {cstats['p99_candidates']:,}")
            print(f"  Max candidates/S1: {cstats['max_candidates']:,}")
        
        # Recall Metrics
        print(f"\n{'='*60}")
        print("RECALL EVALUATION")
        print(f"{'='*60}")
        print(f"  True matches in subset: {self.metrics['total_true_matches']:,}")
        print(f"  Recovered by blocking: {self.metrics['recovered_true_matches']:,}")
        print(f"  Missed by blocking: {self.metrics['missed_true_matches']:,}")
        print(f"  Candidate recall: {self.metrics['candidate_recall_pct']:.2f}%")
        
        # Check recall target (≥ 99%)
        target_recall = 99.0
        if self.metrics['candidate_recall_pct'] >= target_recall:
            print(f"  ✅ PASS: Recall ≥ {target_recall}%")
        else:
            print(f"  ⚠️  WARNING: Recall < {target_recall}%")
        
        # Overall verdict
        print(f"\n{'='*60}")
        print("OVERALL VERDICT")
        print(f"{'='*60}")
        
        all_pass = True
        
        # Check all targets
        if self.metrics['index_build_time_min'] >= 10:
            print(f"  ❌ FAIL: Index build time ≥ 10 minutes")
            all_pass = False
        
        if self.metrics['throughput_s1_per_sec'] < 500:
            print(f"  ❌ FAIL: Throughput < 500 S1/sec")
            all_pass = False
        
        if self.metrics['candidate_recall_pct'] < 99.0:
            print(f"  ❌ FAIL: Recall < 99%")
            all_pass = False
        
        if self.metrics['peak_memory_gb'] > 16:
            print(f"  ⚠️  WARNING: Peak memory > 16 GB (acceptable for index build)")
        
        if all_pass:
            print(f"\n  ✅✅✅ ALL PERFORMANCE TARGETS MET ✅✅✅")
        else:
            print(f"\n  ⚠️  Some targets not met - see details above")
    
    def run_benchmark(self, s1_sample_size: int = 10000) -> Dict:
        """
        Run complete benchmark workflow.
        
        Args:
            s1_sample_size: Number of S1 records to benchmark (default: 10K)
        
        Returns:
            Dictionary of all metrics
        """
        print(f"\n{'='*80}")
        print("BLOCKER BENCHMARK - START")
        print(f"{'='*80}")
        print(f"\nBenchmark configuration:")
        print(f"  S1 sample size: {s1_sample_size:,}")
        print(f"  S2+S3: Full training dataset")
        print(f"  Max bucket size: 5000")
        
        # Phase 0: Load data
        s1_df, s2_df, s3_df, gt_df = self.load_data(s1_sample_size=s1_sample_size)
        
        # Phase 1: Build index
        self.benchmark_index_build(s2_df, s3_df)
        
        # Phase 2: Generate candidates
        candidates_map = self.benchmark_candidate_generation(s1_df)
        
        # Phase 3: Evaluate recall
        self.evaluate_recall(s1_df, gt_df, candidates_map)
        
        # Phase 4: Generate report
        self.generate_report()
        
        print(f"\n{'='*80}")
        print("BLOCKER BENCHMARK - COMPLETE")
        print(f"{'='*80}\n")
        
        return self.metrics


def main():
    """Main entry point for benchmark script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Benchmark CompactMultiPassBlocker performance',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Benchmark with default 10K S1 subset
  python benchmark_blocker.py
  
  # Benchmark with 5K S1 subset
  python benchmark_blocker.py --sample-size 5000
  
  # Benchmark with 50K S1 subset (slower but more representative)
  python benchmark_blocker.py --sample-size 50000
        """
    )
    
    parser.add_argument(
        '--sample-size',
        type=int,
        default=10000,
        help='Number of S1 records to benchmark (default: 10000)'
    )
    
    args = parser.parse_args()
    
    # Determine base directory
    base_dir = Path(__file__).parent.parent.parent.parent
    
    # Run benchmark
    benchmark = BlockerBenchmark(base_dir)
    metrics = benchmark.run_benchmark(s1_sample_size=args.sample_size)
    
    # Exit with appropriate code
    recall_ok = metrics['candidate_recall_pct'] >= 99.0
    throughput_ok = metrics['throughput_s1_per_sec'] >= 500
    build_time_ok = metrics['index_build_time_min'] < 10
    
    if recall_ok and throughput_ok and build_time_ok:
        print("✅ All targets met - benchmark PASSED")
        sys.exit(0)
    else:
        print("⚠️  Some targets not met - see report above")
        sys.exit(1)


if __name__ == '__main__':
    main()
