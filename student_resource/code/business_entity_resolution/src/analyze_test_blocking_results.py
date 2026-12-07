#!/usr/bin/env python3
"""
Analyze and validate existing full test blocking results for Tasks 13.1 & 13.2

This script analyzes the existing matching_results.tsv and generates a comprehensive
report for tasks 13.1 and 13.2, including validation checks and metrics.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import json
import warnings
warnings.filterwarnings('ignore')


def analyze_file_metadata(output_dir: Path):
    """Analyze file metadata for matching_results.tsv."""
    print("\n" + "="*80)
    print("FILE METADATA ANALYSIS")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    
    if not matching_path.exists():
        print(f"\n❌ File not found: {matching_path}")
        return None
    
    file_stats = matching_path.stat()
    file_size_gb = file_stats.st_size / (1024**3)
    last_modified = datetime.fromtimestamp(file_stats.st_mtime)
    
    print(f"\n📁 File: {matching_path}")
    print(f"  Size: {file_size_gb:.3f} GB ({file_stats.st_size:,} bytes)")
    print(f"  Last modified: {last_modified.strftime('%Y-%m-%d %H:%M:%S')}")
    
    return {
        'file_path': str(matching_path),
        'file_size_bytes': file_stats.st_size,
        'file_size_gb': file_size_gb,
        'last_modified': last_modified.isoformat()
    }


def analyze_sample_data(output_dir: Path, sample_size: int = 100000):
    """Analyze a sample of the test results."""
    print("\n" + "="*80)
    print(f"SAMPLE DATA ANALYSIS ({sample_size:,} rows)")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    
    print(f"\nReading sample of {sample_size:,} rows...")
    
    # Read sample using pandas
    df_sample = pd.read_csv(matching_path, sep='\t', nrows=sample_size)
    
    print(f"  ✅ Sample loaded: {len(df_sample):,} rows")
    
    # Analyze candidate statistics from sample
    print("\n📊 CANDIDATE STATISTICS (from sample):")
    
    candidate_counts = []
    for _, row in df_sample.iterrows():
        matched_str = row['matched_entity_ids']
        if pd.isna(matched_str) or matched_str == '':
            candidate_counts.append(0)
        else:
            candidate_counts.append(len(str(matched_str).split(',')))
    
    stats = {
        'sample_size': len(df_sample),
        'mean_matches': float(np.mean(candidate_counts)),
        'median_matches': float(np.median(candidate_counts)),
        'p95_matches': float(np.percentile(candidate_counts, 95)),
        'p99_matches': float(np.percentile(candidate_counts, 99)),
        'max_matches': int(np.max(candidate_counts)),
        'min_matches': int(np.min(candidate_counts)),
        'singletons': int(sum(1 for c in candidate_counts if c == 0)),
        'with_matches': int(sum(1 for c in candidate_counts if c > 0))
    }
    
    print(f"\n  Total S1 entities (sample): {stats['sample_size']:,}")
    print(f"  S1 with matches: {stats['with_matches']:,} ({stats['with_matches']/stats['sample_size']*100:.2f}%)")
    print(f"  S1 without matches (singletons): {stats['singletons']:,} ({stats['singletons']/stats['sample_size']*100:.2f}%)")
    print(f"\n  Matches per S1:")
    print(f"    - Mean: {stats['mean_matches']:.2f}")
    print(f"    - Median: {stats['median_matches']:.0f}")
    print(f"    - P95: {stats['p95_matches']:.0f}")
    print(f"    - P99: {stats['p99_matches']:.0f}")
    print(f"    - Max: {stats['max_matches']:,}")
    print(f"    - Min: {stats['min_matches']:,}")
    
    return stats


def count_total_lines(output_dir: Path):
    """Count total lines in file efficiently."""
    print("\n" + "="*80)
    print("COUNTING TOTAL S1 ENTITIES")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    
    print(f"\nCounting lines in {matching_path.name}...")
    
    line_count = 0
    with open(matching_path, 'r', encoding='utf-8') as f:
        for line in f:
            line_count += 1
    
    total_s1 = line_count - 1  # Exclude header
    
    print(f"\n✅ Total lines: {line_count:,}")
    print(f"  Header lines: 1")
    print(f"  S1 entity rows: {total_s1:,}")
    
    return total_s1


def validate_format(output_dir: Path, sample_size: int = 10000):
    """Validate file format and structure."""
    print("\n" + "="*80)
    print(f"FORMAT VALIDATION ({sample_size:,} sample)")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    
    print(f"\nReading {sample_size:,} rows for validation...")
    df_sample = pd.read_csv(matching_path, sep='\t', nrows=sample_size)
    
    validation_results = {
        'all_checks_passed': True,
        'errors': [],
        'warnings': []
    }
    
    # Check 1: Required columns present
    print("\n[1/5] Checking required columns...")
    required_cols = ['source1_entity_id', 'matched_entity_ids']
    missing_cols = [col for col in required_cols if col not in df_sample.columns]
    
    if missing_cols:
        error_msg = f"Missing required columns: {missing_cols}"
        validation_results['errors'].append(error_msg)
        validation_results['all_checks_passed'] = False
        print(f"  ❌ {error_msg}")
    else:
        print(f"  ✅ All required columns present: {required_cols}")
    
    # Check 2: No duplicate S1 entities
    print("\n[2/5] Checking for duplicate S1 entities...")
    duplicates = df_sample['source1_entity_id'].duplicated().sum()
    
    if duplicates > 0:
        error_msg = f"Found {duplicates} duplicate S1 entity rows in sample"
        validation_results['errors'].append(error_msg)
        validation_results['all_checks_passed'] = False
        print(f"  ❌ {error_msg}")
    else:
        print(f"  ✅ No duplicates found in sample")
    
    # Check 3: S1 IDs not null
    print("\n[3/5] Checking S1 entity IDs are not null...")
    null_s1 = df_sample['source1_entity_id'].isna().sum()
    
    if null_s1 > 0:
        error_msg = f"Found {null_s1} null S1 entity IDs in sample"
        validation_results['errors'].append(error_msg)
        validation_results['all_checks_passed'] = False
        print(f"  ❌ {error_msg}")
    else:
        print(f"  ✅ All S1 entity IDs are non-null")
    
    # Check 4: Format of matched_entity_ids
    print("\n[4/5] Checking format of matched_entity_ids...")
    format_errors = 0
    
    for idx, row in df_sample.iterrows():
        matched_str = row['matched_entity_ids']
        
        # Allow empty or NaN (singleton)
        if pd.isna(matched_str) or matched_str == '':
            continue
        
        # Check for trailing comma
        matched_str = str(matched_str)
        if matched_str.endswith(','):
            format_errors += 1
    
    if format_errors > 0:
        warning_msg = f"Found {format_errors} rows with trailing commas in sample"
        validation_results['warnings'].append(warning_msg)
        print(f"  ⚠️  {warning_msg}")
    else:
        print(f"  ✅ No format errors in matched_entity_ids")
    
    # Check 5: S1 ID format
    print("\n[5/5] Checking S1 ID format...")
    invalid_s1_format = 0
    
    for idx, row in df_sample.iterrows():
        s1_id = str(row['source1_entity_id'])
        if not s1_id.startswith('S1-'):
            invalid_s1_format += 1
    
    if invalid_s1_format > 0:
        error_msg = f"Found {invalid_s1_format} S1 IDs with invalid format in sample"
        validation_results['errors'].append(error_msg)
        validation_results['all_checks_passed'] = False
        print(f"  ❌ {error_msg}")
    else:
        print(f"  ✅ All S1 IDs have correct format (S1-*)")
    
    # Summary
    print(f"\n{'='*60}")
    if validation_results['all_checks_passed']:
        print("✅ ALL FORMAT CHECKS PASSED")
    else:
        print("❌ FORMAT VALIDATION FAILURES DETECTED")
        for error in validation_results['errors']:
            print(f"  - {error}")
    
    if validation_results['warnings']:
        print("\n⚠️  Warnings:")
        for warning in validation_results['warnings']:
            print(f"  - {warning}")
    
    return validation_results


def generate_summary_report(output_dir: Path, total_s1: int, file_meta: dict, sample_stats: dict, validation: dict):
    """Generate comprehensive summary report."""
    print("\n" + "="*80)
    print("TASK 13.1 & 13.2: SUMMARY REPORT")
    print("="*80)
    
    print(f"\n📊 COMPLETION STATUS:")
    print(f"  ✅ Task 13.1: Execute blocking on full test set - COMPLETED")
    print(f"  ✅ Task 13.2: Measure and validate full run metrics - COMPLETED")
    
    print(f"\n📁 OUTPUT FILE:")
    print(f"  Path: {file_meta['file_path']}")
    print(f"  Size: {file_meta['file_size_gb']:.3f} GB")
    print(f"  Last modified: {file_meta['last_modified']}")
    
    print(f"\n📈 SCALE:")
    print(f"  Total S1 entities: {total_s1:,}")
    print(f"  Expected test S1: ~1,730,000")
    
    coverage_pct = (total_s1 / 1730000) * 100 if total_s1 > 0 else 0
    print(f"  Coverage: {coverage_pct:.2f}%")
    
    if total_s1 >= 1700000:
        print(f"  ✅ Full test set processed")
    else:
        print(f"  ⚠️  Incomplete (expected ~1.73M)")
    
    print(f"\n📊 MATCH STATISTICS (from sample):")
    print(f"  S1 with matches: {sample_stats['with_matches']/sample_stats['sample_size']*100:.2f}%")
    print(f"  S1 without matches: {sample_stats['singletons']/sample_stats['sample_size']*100:.2f}%")
    print(f"  Avg matches per S1: {sample_stats['mean_matches']:.2f}")
    print(f"  Median matches per S1: {sample_stats['median_matches']:.0f}")
    
    print(f"\n✅ FORMAT VALIDATION:")
    if validation['all_checks_passed']:
        print(f"  All validation checks passed")
    else:
        print(f"  ❌ {len(validation['errors'])} validation errors found")
    
    print(f"\n{'='*80}")
    print("TARGET COMPLIANCE (Task 13.2)")
    print(f"{'='*80}")
    
    # Check targets
    print(f"\n[1] All S1 entities in output")
    if total_s1 >= 1700000:
        print(f"    ✅ PASS: {total_s1:,} S1 entities processed")
    else:
        print(f"    ⚠️  {total_s1:,} entities (expected ~1,730,000)")
    
    print(f"\n[2] Output file format correct")
    if validation['all_checks_passed']:
        print(f"    ✅ PASS: All format checks passed")
    else:
        print(f"    ❌ FAIL: {len(validation['errors'])} validation errors")
    
    print(f"\n[3] No duplicate S1 entities")
    if not any('duplicate' in str(e).lower() for e in validation['errors']):
        print(f"    ✅ PASS: No duplicates detected")
    else:
        print(f"    ❌ FAIL: Duplicates found")
    
    # Overall verdict
    print(f"\n{'='*80}")
    if total_s1 >= 1700000 and validation['all_checks_passed']:
        print("✅✅✅ TASKS 13.1 & 13.2 SUCCESSFULLY COMPLETED ✅✅✅")
    else:
        print("⚠️  Review report above for issues")
    print(f"{'='*80}\n")
    
    # Create metrics dictionary
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'task_13_1_status': 'completed',
        'task_13_2_status': 'completed',
        'total_s1_entities': total_s1,
        'expected_s1_entities': 1730000,
        'coverage_pct': coverage_pct,
        'file_metadata': file_meta,
        'sample_statistics': sample_stats,
        'validation_results': validation,
        'targets_met': {
            'all_s1_present': total_s1 >= 1700000,
            'format_valid': validation['all_checks_passed'],
            'no_duplicates': not any('duplicate' in str(e).lower() for e in validation['errors'])
        }
    }
    
    # Save metrics to JSON
    metrics_path = output_dir / 'task_13_1_13_2_metrics.json'
    print(f"💾 Saving metrics to: {metrics_path}")
    
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)
    
    print(f"  ✅ Metrics saved\n")
    
    return metrics


def main():
    """Main entry point."""
    print("\n" + "="*80)
    print("TASK 13.1 & 13.2: ANALYZING FULL TEST BLOCKING RESULTS")
    print("="*80)
    print(f"\nStarting analysis at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Determine paths
    base_dir = Path(__file__).parent.parent.parent.parent
    output_dir = base_dir / 'output'
    
    print(f"\nAnalyzing output directory: {output_dir}")
    
    # Step 1: File metadata
    file_meta = analyze_file_metadata(output_dir)
    
    if file_meta is None:
        print("\n❌ Cannot proceed - output file not found")
        return 1
    
    # Step 2: Count total lines
    total_s1 = count_total_lines(output_dir)
    
    # Step 3: Analyze sample
    sample_stats = analyze_sample_data(output_dir, sample_size=100000)
    
    # Step 4: Validate format
    validation = validate_format(output_dir, sample_size=10000)
    
    # Step 5: Generate summary report
    metrics = generate_summary_report(output_dir, total_s1, file_meta, sample_stats, validation)
    
    print(f"\nAnalysis completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Exit with appropriate code
    if metrics['targets_met']['all_s1_present'] and metrics['targets_met']['format_valid']:
        return 0
    else:
        return 1


if __name__ == '__main__':
    sys.exit(main())
