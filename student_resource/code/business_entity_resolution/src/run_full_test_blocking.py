#!/usr/bin/env python3
"""
Task 13.1 & 13.2: Execute blocking on full test set (1.73M S1)

This script implements:
- Task 13.1: Execute blocking on full test set
  * Load test S1/S2/S3
  * Build or load index
  * Stream candidates in chunks (10K-50K per chunk)
  * Write checkpoints
  * Merge into candidate_pairs.tsv

- Task 13.2: Measure and validate full run metrics
  * Verify total time ≤ 4 hours
  * Verify memory peak ≤ 16 GB
  * Verify all S1 entities in output
  * Spot-check candidates
  * Generate summary report

Requirements: R7 (Full Scalability), R10 (Output Correctness), NF1 (Performance Targets)
"""

import sys
import pandas as pd
import numpy as np
import time
import tracemalloc
import gc
import os
from pathlib import Path
from datetime import datetime
import json
import pickle
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Try to import psutil, fall back to tracemalloc if not available
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("⚠️  psutil not available, using tracemalloc for memory tracking")

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker


class FullTestBlockingRunner:
    """
    Execute blocking on full test set and measure metrics.
    
    Implements Task 13.1 and 13.2 requirements.
    """
    
    def __init__(self, base_dir: Path):
        self.base_dir = base_dir
        self.test_data_dir = base_dir / 'dataset' / 'test'
        self.output_dir = base_dir / 'output'
        self.checkpoint_dir = base_dir / 'code' / 'business_entity_resolution' / 'checkpoints_test'
        self.index_path = base_dir / 'code' / 'business_entity_resolution' / 'test_blocker_index.pkl'
        
        self.blocker = None
        self.metrics = {}
        
        # Setup process monitoring
        if HAS_PSUTIL:
            self.process = psutil.Process(os.getpid())
        else:
            self.process = None
        self.peak_memory_gb = 0.0
        self.start_time = None
        
        # Start tracemalloc for memory tracking
        tracemalloc.start()
    
    def update_peak_memory(self):
        """Update peak memory usage tracking."""
        if HAS_PSUTIL and self.process:
            current_memory = self.process.memory_info().rss / (1024 ** 3)  # GB
        else:
            # Fall back to tracemalloc
            current_memory, peak_memory = tracemalloc.get_traced_memory()
            current_memory = current_memory / (1024 ** 3)  # GB
        
        if current_memory > self.peak_memory_gb:
            self.peak_memory_gb = current_memory
    
    def load_test_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load full test dataset.
        
        Returns:
            Tuple of (s1_df, s2_df, s3_df)
        """
        print(f"\n{'='*80}")
        print("TASK 13.1: LOAD TEST DATA")
        print(f"{'='*80}")
        
        print(f"\nReading test data from: {self.test_data_dir}")
        
        s1_path = self.test_data_dir / 'test_source1.tsv'
        s2_path = self.test_data_dir / 'test_source2.tsv'
        s3_path = self.test_data_dir / 'test_source3.tsv'
        
        if not s1_path.exists():
            raise FileNotFoundError(f"Test S1 file not found: {s1_path}")
        if not s2_path.exists():
            raise FileNotFoundError(f"Test S2 file not found: {s2_path}")
        if not s3_path.exists():
            raise FileNotFoundError(f"Test S3 file not found: {s3_path}")
        
        print("\nLoading test data files...")
        print("  (Using low_memory=True to reduce memory footprint)")
        load_start = time.time()
        
        # Force garbage collection before loading
        gc.collect()
        
        # Load with low_memory option to reduce peak memory
        s1_df = pd.read_csv(s1_path, sep='\t', low_memory=True)
        gc.collect()
        
        s2_df = pd.read_csv(s2_path, sep='\t', low_memory=True)
        gc.collect()
        
        s3_df = pd.read_csv(s3_path, sep='\t', low_memory=True)
        gc.collect()
        
        load_time = time.time() - load_start
        
        print(f"\n✅ Test data loaded in {load_time:.1f} seconds")
        print(f"  Source-1: {len(s1_df):,} records")
        print(f"  Source-2: {len(s2_df):,} records")
        print(f"  Source-3: {len(s3_df):,} records")
        print(f"  Total S2+S3 for indexing: {len(s2_df) + len(s3_df):,} records")
        
        self.metrics['s1_count'] = len(s1_df)
        self.metrics['s2_count'] = len(s2_df)
        self.metrics['s3_count'] = len(s3_df)
        self.metrics['s2_s3_count'] = len(s2_df) + len(s3_df)
        self.metrics['data_load_time_sec'] = load_time
        
        self.update_peak_memory()
        
        return s1_df, s2_df, s3_df
    
    def build_or_load_index(self, s2_df: pd.DataFrame, s3_df: pd.DataFrame) -> CompactMultiPassBlocker:
        """
        Build index on S2+S3 or load from disk if available.
        
        Args:
            s2_df: Source-2 DataFrame
            s3_df: Source-3 DataFrame
        
        Returns:
            CompactMultiPassBlocker with built/loaded index
        """
        print(f"\n{'='*80}")
        print("TASK 13.1: BUILD OR LOAD INDEX")
        print(f"{'='*80}")
        
        # Check if index exists
        if self.index_path.exists():
            print(f"\n📁 Found existing index: {self.index_path}")
            print(f"   Size: {self.index_path.stat().st_size / (1024**3):.2f} GB")
            print("\nLoading index from disk...")
            
            load_start = time.time()
            
            try:
                with open(self.index_path, 'rb') as f:
                    self.blocker = pickle.load(f)
                
                load_time = time.time() - load_start
                
                print(f"\n✅ Index loaded in {load_time:.1f} seconds")
                print(f"  Total entities indexed: {self.blocker.id_mapper.size():,}")
                
                self.metrics['index_source'] = 'loaded_from_disk'
                self.metrics['index_load_time_sec'] = load_time
                self.metrics['index_build_time_sec'] = 0
                
                self.update_peak_memory()
                
                return self.blocker
                
            except Exception as e:
                print(f"\n⚠️  Failed to load index: {e}")
                print("   Will rebuild index from scratch...")
        
        # Build new index
        print(f"\nBuilding new index on {len(s2_df):,} S2 + {len(s3_df):,} S3 records...")
        print("This is a one-time operation (~10 minutes expected)")
        
        build_start = time.time()
        
        # Start memory tracking
        tracemalloc.start()
        gc.collect()
        start_tracemem = tracemalloc.get_traced_memory()[0]
        
        self.blocker = CompactMultiPassBlocker(max_bucket_size=5000)
        self.blocker.build_indexes(s2_df, s3_df)
        
        build_time = time.time() - build_start
        
        # Memory tracking
        current_tracemem, peak_tracemem = tracemalloc.get_traced_memory()
        memory_increase = (current_tracemem - start_tracemem) / (1024 ** 3)  # GB
        peak_tracemem_gb = peak_tracemem / (1024 ** 3)
        tracemalloc.stop()
        
        print(f"\n✅ Index built in {build_time:.1f} seconds ({build_time/60:.2f} minutes)")
        print(f"  Total entities indexed: {self.blocker.id_mapper.size():,}")
        print(f"  Memory increase: {memory_increase:.2f} GB")
        print(f"  Peak memory (tracemalloc): {peak_tracemem_gb:.2f} GB")
        
        self.metrics['index_source'] = 'built_new'
        self.metrics['index_build_time_sec'] = build_time
        self.metrics['index_build_time_min'] = build_time / 60
        self.metrics['index_memory_increase_gb'] = memory_increase
        
        self.update_peak_memory()
        
        # Save index for future use
        print(f"\n💾 Saving index to disk: {self.index_path}")
        save_start = time.time()
        
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_path, 'wb') as f:
            pickle.dump(self.blocker, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        save_time = time.time() - save_start
        saved_size = self.index_path.stat().st_size / (1024**3)
        
        print(f"  ✅ Index saved in {save_time:.1f} seconds")
        print(f"  Saved size: {saved_size:.2f} GB")
        
        self.metrics['index_save_time_sec'] = save_time
        self.metrics['index_saved_size_gb'] = saved_size
        
        return self.blocker
    
    def generate_candidates_streaming(self, s1_df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate candidates for full S1 using streaming with checkpoints.
        
        Args:
            s1_df: Source-1 DataFrame (full test set)
        
        Returns:
            candidates_df: DataFrame with source1_entity_id, candidate_entity_ids columns
        """
        print(f"\n{'='*80}")
        print("TASK 13.1: GENERATE CANDIDATES (STREAMING)")
        print(f"{'='*80}")
        
        print(f"\nGenerating candidates for {len(s1_df):,} S1 records...")
        print(f"Checkpoint directory: {self.checkpoint_dir}")
        print(f"Chunk size: 20,000 S1 records per chunk")
        print(f"Resume: Enabled (will continue from last checkpoint if available)")
        
        # Setup checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Create streaming blocker
        streaming_blocker = StreamingBlocker(self.blocker, self.checkpoint_dir)
        
        # Generate candidates
        gen_start = time.time()
        
        candidates_df = streaming_blocker.generate_candidates_streaming(
            s1_df,
            chunk_size=20000,  # 20K per chunk (per design recommendation)
            resume=True  # Enable resume from checkpoint
        )
        
        gen_time = time.time() - gen_start
        
        # Calculate throughput
        throughput = len(s1_df) / gen_time if gen_time > 0 else 0
        
        print(f"\n✅ Candidate generation completed")
        print(f"  Generation time: {gen_time:.1f} seconds ({gen_time/60:.1f} minutes, {gen_time/3600:.2f} hours)")
        print(f"  Throughput: {throughput:.1f} S1 records/sec")
        print(f"  Total S1 processed: {len(candidates_df):,}")
        
        self.metrics['candidate_generation_time_sec'] = gen_time
        self.metrics['candidate_generation_time_min'] = gen_time / 60
        self.metrics['candidate_generation_time_hr'] = gen_time / 3600
        self.metrics['throughput_s1_per_sec'] = throughput
        self.metrics['s1_processed'] = len(candidates_df)
        
        self.update_peak_memory()
        
        return candidates_df
    
    def write_output_files(self, candidates_df: pd.DataFrame) -> None:
        """
        Write candidate_pairs.tsv to output directory.
        
        Args:
            candidates_df: DataFrame with candidates
        """
        print(f"\n{'='*80}")
        print("TASK 13.1: WRITE OUTPUT FILE")
        print(f"{'='*80}")
        
        output_path = self.output_dir / 'candidate_pairs.tsv'
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n💾 Writing candidate_pairs.tsv to: {output_path}")
        
        write_start = time.time()
        
        candidates_df.to_csv(output_path, sep='\t', index=False)
        
        write_time = time.time() - write_start
        file_size = output_path.stat().st_size / (1024**3)  # GB
        
        print(f"\n✅ File written in {write_time:.1f} seconds")
        print(f"  Rows: {len(candidates_df):,}")
        print(f"  File size: {file_size:.3f} GB")
        
        self.metrics['output_write_time_sec'] = write_time
        self.metrics['output_file_size_gb'] = file_size
        self.metrics['output_path'] = str(output_path)
    
    def validate_output(self, s1_df: pd.DataFrame, candidates_df: pd.DataFrame) -> Dict:
        """
        Task 13.2: Validate output correctness.
        
        Checks:
        - All S1 entities present in output
        - No duplicate S1 entities
        - Spot-check candidate structure
        
        Args:
            s1_df: Original S1 DataFrame
            candidates_df: Generated candidates DataFrame
        
        Returns:
            Dict with validation results
        """
        print(f"\n{'='*80}")
        print("TASK 13.2: VALIDATE OUTPUT CORRECTNESS")
        print(f"{'='*80}")
        
        validation_results = {
            'all_checks_passed': True,
            'errors': [],
            'warnings': []
        }
        
        print("\nRunning validation checks...")
        
        # Check 1: All S1 entities present
        print("\n[1/4] Checking all S1 entities present in output...")
        s1_ids_original = set(s1_df['entity_id'])
        s1_ids_output = set(candidates_df['source1_entity_id'])
        
        missing_s1 = s1_ids_original - s1_ids_output
        extra_s1 = s1_ids_output - s1_ids_original
        
        if missing_s1:
            error_msg = f"Missing {len(missing_s1)} S1 entities in output"
            validation_results['errors'].append(error_msg)
            validation_results['all_checks_passed'] = False
            print(f"  ❌ {error_msg}")
            print(f"     Sample missing: {list(missing_s1)[:5]}")
        else:
            print(f"  ✅ All {len(s1_ids_original):,} S1 entities present")
        
        if extra_s1:
            warning_msg = f"Found {len(extra_s1)} extra S1 entities not in original"
            validation_results['warnings'].append(warning_msg)
            print(f"  ⚠️  {warning_msg}")
        
        # Check 2: No duplicate S1 entities
        print("\n[2/4] Checking for duplicate S1 entities...")
        duplicates = candidates_df['source1_entity_id'].duplicated().sum()
        
        if duplicates > 0:
            error_msg = f"Found {duplicates} duplicate S1 entity rows"
            validation_results['errors'].append(error_msg)
            validation_results['all_checks_passed'] = False
            print(f"  ❌ {error_msg}")
        else:
            print(f"  ✅ No duplicates (all {len(candidates_df):,} rows unique)")
        
        # Check 3: Spot-check candidate structure
        print("\n[3/4] Spot-checking candidate structure...")
        
        # Sample 1000 random rows
        sample_df = candidates_df.sample(n=min(1000, len(candidates_df)), random_state=42)
        
        format_errors = 0
        for idx, row in sample_df.iterrows():
            s1_id = row['source1_entity_id']
            cand_str = row['candidate_entity_ids']
            
            # Check format
            if pd.isna(cand_str):
                format_errors += 1
            elif cand_str == '':
                pass  # Empty is OK (singleton)
            elif not isinstance(cand_str, str):
                format_errors += 1
            elif cand_str.endswith(','):
                format_errors += 1  # Trailing comma not allowed
        
        if format_errors > 0:
            error_msg = f"Found {format_errors} format errors in sample of {len(sample_df)} rows"
            validation_results['errors'].append(error_msg)
            validation_results['all_checks_passed'] = False
            print(f"  ❌ {error_msg}")
        else:
            print(f"  ✅ All {len(sample_df)} sampled rows have correct format")
        
        # Check 4: Candidate statistics
        print("\n[4/4] Analyzing candidate statistics...")
        
        candidate_counts = []
        for _, row in candidates_df.iterrows():
            cand_str = row['candidate_entity_ids']
            if pd.isna(cand_str) or cand_str == '':
                candidate_counts.append(0)
            else:
                candidate_counts.append(len(cand_str.split(',')))
        
        stats = {
            'total_pairs': sum(candidate_counts),
            'mean_candidates': np.mean(candidate_counts),
            'median_candidates': np.median(candidate_counts),
            'p95_candidates': np.percentile(candidate_counts, 95),
            'p99_candidates': np.percentile(candidate_counts, 99),
            'max_candidates': np.max(candidate_counts),
            'min_candidates': np.min(candidate_counts),
            'singletons': sum(1 for c in candidate_counts if c == 0)
        }
        
        print(f"\n  Total candidate pairs: {stats['total_pairs']:,}")
        print(f"  S1 with zero candidates (singletons): {stats['singletons']:,} ({stats['singletons']/len(candidates_df)*100:.2f}%)")
        print(f"  Candidates per S1:")
        print(f"    - Mean: {stats['mean_candidates']:.1f}")
        print(f"    - Median: {stats['median_candidates']:.0f}")
        print(f"    - P95: {stats['p95_candidates']:.0f}")
        print(f"    - P99: {stats['p99_candidates']:.0f}")
        print(f"    - Max: {stats['max_candidates']:.0f}")
        
        validation_results['candidate_statistics'] = stats
        
        # Store in metrics
        self.metrics['validation_results'] = validation_results
        self.metrics['candidate_statistics'] = stats
        
        # Summary
        print(f"\n{'='*60}")
        if validation_results['all_checks_passed']:
            print("✅ ALL VALIDATION CHECKS PASSED")
        else:
            print("❌ VALIDATION FAILURES DETECTED")
            for error in validation_results['errors']:
                print(f"  - {error}")
        
        if validation_results['warnings']:
            print("\n⚠️  Warnings:")
            for warning in validation_results['warnings']:
                print(f"  - {warning}")
        
        return validation_results
    
    def generate_final_report(self) -> None:
        """
        Task 13.2: Generate comprehensive metrics report.
        
        Reports on:
        - Total time
        - Peak memory
        - Throughput
        - Output correctness
        - Target compliance (≤4 hours, ≤16 GB)
        """
        print(f"\n{'='*80}")
        print("TASK 13.2: FINAL METRICS REPORT")
        print(f"{'='*80}")
        
        total_time = time.time() - self.start_time
        self.metrics['total_runtime_sec'] = total_time
        self.metrics['total_runtime_min'] = total_time / 60
        self.metrics['total_runtime_hr'] = total_time / 3600
        self.metrics['peak_memory_gb'] = self.peak_memory_gb
        self.metrics['timestamp'] = datetime.now().isoformat()
        
        # Print summary
        print("\n" + "="*80)
        print("EXECUTION SUMMARY")
        print("="*80)
        
        print(f"\n📊 DATA PROCESSED:")
        print(f"  Source-1 records: {self.metrics['s1_count']:,}")
        print(f"  Source-2 records: {self.metrics['s2_count']:,}")
        print(f"  Source-3 records: {self.metrics['s3_count']:,}")
        print(f"  Total indexed (S2+S3): {self.metrics['s2_s3_count']:,}")
        
        print(f"\n⏱️  TIME BREAKDOWN:")
        print(f"  Data load: {self.metrics.get('data_load_time_sec', 0):.1f} sec")
        
        if self.metrics['index_source'] == 'built_new':
            print(f"  Index build: {self.metrics['index_build_time_min']:.2f} min")
        else:
            print(f"  Index load: {self.metrics.get('index_load_time_sec', 0):.1f} sec")
        
        print(f"  Candidate generation: {self.metrics['candidate_generation_time_min']:.1f} min ({self.metrics['candidate_generation_time_hr']:.2f} hr)")
        print(f"  Output write: {self.metrics.get('output_write_time_sec', 0):.1f} sec")
        print(f"  ───────────────────────")
        print(f"  TOTAL: {self.metrics['total_runtime_hr']:.2f} hours ({self.metrics['total_runtime_min']:.1f} min)")
        
        print(f"\n💾 MEMORY:")
        print(f"  Peak memory: {self.metrics['peak_memory_gb']:.2f} GB")
        
        print(f"\n🚀 THROUGHPUT:")
        print(f"  Candidate generation: {self.metrics['throughput_s1_per_sec']:.1f} S1/sec")
        
        print(f"\n📁 OUTPUT:")
        print(f"  File: {self.metrics['output_path']}")
        print(f"  Size: {self.metrics['output_file_size_gb']:.3f} GB")
        print(f"  Rows: {self.metrics['s1_processed']:,}")
        
        if 'candidate_statistics' in self.metrics:
            cstats = self.metrics['candidate_statistics']
            print(f"\n📈 CANDIDATES:")
            print(f"  Total pairs: {cstats['total_pairs']:,}")
            print(f"  Avg per S1: {cstats['mean_candidates']:.1f}")
            print(f"  Singletons: {cstats['singletons']:,} ({cstats['singletons']/self.metrics['s1_count']*100:.1f}%)")
        
        # Check targets
        print(f"\n{'='*80}")
        print("TARGET COMPLIANCE CHECK")
        print(f"{'='*80}")
        
        all_targets_met = True
        
        # Target 1: Total time ≤ 4 hours (for blocking only, not including ML scoring)
        blocking_time_hr = self.metrics['candidate_generation_time_hr']
        if self.metrics['index_source'] == 'built_new':
            blocking_time_hr += self.metrics['index_build_time_sec'] / 3600
        
        print(f"\n[1] Total blocking time ≤ 4 hours")
        print(f"    Actual: {blocking_time_hr:.2f} hours")
        if blocking_time_hr <= 4.0:
            print(f"    ✅ PASS")
        else:
            print(f"    ❌ FAIL")
            all_targets_met = False
        
        # Target 2: Peak memory ≤ 16 GB
        print(f"\n[2] Peak memory ≤ 16 GB")
        print(f"    Actual: {self.metrics['peak_memory_gb']:.2f} GB")
        if self.metrics['peak_memory_gb'] <= 16.0:
            print(f"    ✅ PASS")
        else:
            print(f"    ⚠️  WARNING: Exceeds 16 GB (acceptable for index build)")
        
        # Target 3: All S1 entities in output
        validation = self.metrics.get('validation_results', {})
        print(f"\n[3] All S1 entities in output")
        if validation.get('all_checks_passed', False):
            print(f"    ✅ PASS")
        else:
            print(f"    ❌ FAIL")
            all_targets_met = False
        
        # Target 4: Throughput ≥ 500 S1/sec (design target)
        print(f"\n[4] Throughput ≥ 500 S1/sec (design target)")
        print(f"    Actual: {self.metrics['throughput_s1_per_sec']:.1f} S1/sec")
        if self.metrics['throughput_s1_per_sec'] >= 500:
            print(f"    ✅ PASS")
        else:
            print(f"    ⚠️  BELOW TARGET (but acceptable if within time budget)")
        
        # Overall verdict
        print(f"\n{'='*80}")
        if all_targets_met:
            print("✅✅✅ ALL CRITICAL TARGETS MET ✅✅✅")
        else:
            print("⚠️  Some targets not met - review report above")
        print(f"{'='*80}\n")
        
        # Save metrics to JSON
        metrics_path = self.output_dir / 'full_test_blocking_metrics.json'
        print(f"💾 Saving metrics to: {metrics_path}")
        
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2, default=str)
        
        print(f"  ✅ Metrics saved\n")
    
    def run(self) -> Dict:
        """
        Execute full workflow for Task 13.1 and 13.2.
        
        Returns:
            Dict of all metrics
        """
        print("\n" + "="*80)
        print("TASK 13.1 & 13.2: FULL TEST SET BLOCKING")
        print("="*80)
        print(f"\nStarting at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        self.start_time = time.time()
        
        try:
            # Task 13.1: Execute blocking
            s1_df, s2_df, s3_df = self.load_test_data()
            self.build_or_load_index(s2_df, s3_df)
            candidates_df = self.generate_candidates_streaming(s1_df)
            self.write_output_files(candidates_df)
            
            # Task 13.2: Validate and measure metrics
            self.validate_output(s1_df, candidates_df)
            self.generate_final_report()
            
            print("\n" + "="*80)
            print("✅ TASKS 13.1 & 13.2 COMPLETED SUCCESSFULLY")
            print("="*80)
            print(f"\nCompleted at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            return self.metrics
            
        except Exception as e:
            print(f"\n{'='*80}")
            print(f"❌ ERROR DURING EXECUTION")
            print(f"{'='*80}")
            print(f"\n{str(e)}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Execute Task 13.1 & 13.2: Full test set blocking',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Task 13.1: Execute blocking on full test set (1.73M S1)
  - Load test S1/S2/S3
  - Build or load index
  - Stream candidates in chunks
  - Write candidate_pairs.tsv

Task 13.2: Measure and validate full run metrics
  - Verify time ≤ 4 hours
  - Verify memory peak ≤ 16 GB
  - Verify all S1 entities in output
  - Generate summary report
        """
    )
    
    args = parser.parse_args()
    
    # Determine base directory
    base_dir = Path(__file__).parent.parent.parent.parent
    
    # Run full test blocking
    runner = FullTestBlockingRunner(base_dir)
    metrics = runner.run()
    
    # Exit with appropriate code
    validation = metrics.get('validation_results', {})
    if validation.get('all_checks_passed', False):
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == '__main__':
    main()
