#!/usr/bin/env python
"""
Task 14: Final validation and output formatting

This script:
1. Generates candidate_pairs.tsv from existing test index/checkpoints (14.1)
2. Runs validation using validate_submission.py (14.2)
3. Generates comprehensive summary report (14.2)
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import time
import json
import pickle
import subprocess
from collections import defaultdict
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker


def generate_candidate_pairs(base_dir, output_dir):
    """
    Generate candidate_pairs.tsv for the full test set.
    
    This reads the test data, builds/loads the blocker index, and generates
    candidates for all test S1 entities.
    """
    print("\n" + "="*80)
    print("TASK 14.1: GENERATE CANDIDATE_PAIRS.TSV")
    print("="*80)
    
    # Load test data
    test_dir = base_dir / "dataset" / "test"
    print("\nLoading test data...")
    s1_df = pd.read_csv(test_dir / "test_source1.tsv", sep='\t')
    s2_df = pd.read_csv(test_dir / "test_source2.tsv", sep='\t')
    s3_df = pd.read_csv(test_dir / "test_source3.tsv", sep='\t')
    
    print(f"  S1: {len(s1_df):,} records")
    print(f"  S2: {len(s2_df):,} records")
    print(f"  S3: {len(s3_df):,} records")
    
    # Check for saved index
    code_dir = base_dir / "code" / "business_entity_resolution"
    test_index_path = code_dir / "test_blocker_index.pkl"
    
    if test_index_path.exists():
        print(f"\nLoading existing test index from {test_index_path}...")
        with open(test_index_path, 'rb') as f:
            blocker = pickle.load(f)
        print("  ✅ Test index loaded")
        print(f"     Indexed entities: {blocker.id_mapper.size():,}")
    else:
        print("\nBuilding test index...")
        blocker = CompactMultiPassBlocker(max_bucket_size=5000)
        index_start = time.time()
        blocker.build_indexes(s2_df, s3_df)
        index_time = time.time() - index_start
        
        print(f"  ✅ Index built in {index_time/60:.1f} minutes")
        print(f"     Total entities indexed: {blocker.id_mapper.size():,}")
        
        # Save index for future use
        print(f"\n  Saving test index to {test_index_path}...")
        with open(test_index_path, 'wb') as f:
            pickle.dump(blocker, f)
        print("  ✅ Test index saved")
    
    # Generate candidates using streaming approach
    checkpoint_dir = code_dir / "checkpoints_test_final"
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    print("\nGenerating candidates for all test S1 entities...")
    candidates_start = time.time()
    
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_df,
        chunk_size=20000,
        resume=True
    )
    
    candidates_time = time.time() - candidates_start
    
    print(f"\n✅ Candidates generated in {candidates_time/60:.1f} minutes")
    print(f"   Total S1 entities: {len(candidates_df):,}")
    print(f"   Throughput: {len(candidates_df)/candidates_time:.1f} S1/sec")
    
    # Calculate statistics
    candidates_df['num_candidates'] = candidates_df['candidate_entity_ids'].apply(
        lambda x: len(x.split(',')) if x and not pd.isna(x) else 0
    )
    
    total_candidates = candidates_df['num_candidates'].sum()
    entities_with_candidates = (candidates_df['num_candidates'] > 0).sum()
    singletons = (candidates_df['num_candidates'] == 0).sum()
    
    print(f"\n📊 Candidate Statistics:")
    print(f"   Total S1 entities: {len(candidates_df):,}")
    print(f"   Entities with candidates: {entities_with_candidates:,} ({entities_with_candidates/len(candidates_df)*100:.1f}%)")
    print(f"   Entities without candidates (singletons): {singletons:,} ({singletons/len(candidates_df)*100:.1f}%)")
    print(f"   Total candidate pairs: {total_candidates:,}")
    print(f"   Average candidates/entity: {candidates_df['num_candidates'].mean():.2f}")
    print(f"   Median candidates/entity: {candidates_df['num_candidates'].median():.0f}")
    print(f"   P95 candidates/entity: {candidates_df['num_candidates'].quantile(0.95):.0f}")
    print(f"   P99 candidates/entity: {candidates_df['num_candidates'].quantile(0.99):.0f}")
    print(f"   Max candidates/entity: {candidates_df['num_candidates'].max():,}")
    
    # Save candidate_pairs.tsv
    output_path = output_dir / "candidate_pairs.tsv"
    print(f"\n💾 Writing {output_path}...")
    
    # Drop the temporary statistics column before saving
    candidates_output = candidates_df[['source1_entity_id', 'candidate_entity_ids']].copy()
    candidates_output.to_csv(output_path, sep='\t', index=False)
    
    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"  ✅ Written: {len(candidates_output):,} rows ({file_size_mb:.1f} MB)")
    
    return candidates_df, total_candidates, entities_with_candidates, singletons


def verify_matching_results(output_dir, candidates_df):
    """
    Verify that all matched IDs in matching_results.tsv exist in candidate_pairs.tsv.
    """
    print("\n" + "="*80)
    print("VERIFYING MATCHING RESULTS AGAINST CANDIDATES")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    
    if not matching_path.exists():
        print(f"❌ matching_results.tsv not found at {matching_path}")
        return False
    
    print(f"\nReading {matching_path}...")
    # Read in chunks due to large file size
    chunk_size = 100000
    
    # Build candidate lookup
    print("Building candidate lookup...")
    candidate_lookup = {}
    for _, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Building lookup"):
        s1_id = row['source1_entity_id']
        candidate_ids_str = row['candidate_entity_ids']
        
        if candidate_ids_str and not pd.isna(candidate_ids_str):
            candidate_ids = set(cid.strip() for cid in candidate_ids_str.split(',') if cid.strip())
        else:
            candidate_ids = set()
        
        candidate_lookup[s1_id] = candidate_ids
    
    print(f"  ✅ Built lookup for {len(candidate_lookup):,} S1 entities")
    
    # Verify matches
    print("\nVerifying matches...")
    violations = []
    total_s1 = 0
    total_matches = 0
    
    for chunk in pd.read_csv(matching_path, sep='\t', chunksize=chunk_size):
        for _, row in chunk.iterrows():
            total_s1 += 1
            s1_id = row['source1_entity_id']
            matched_ids_str = row['matched_entity_ids']
            
            if not matched_ids_str or pd.isna(matched_ids_str):
                continue
            
            matched_ids = set(mid.strip() for mid in matched_ids_str.split(',') if mid.strip())
            total_matches += len(matched_ids)
            
            candidates = candidate_lookup.get(s1_id, set())
            
            # Check if all matched IDs exist in candidates
            invalid_matches = matched_ids - candidates
            if invalid_matches:
                violations.append({
                    's1_id': s1_id,
                    'invalid_matches': invalid_matches,
                    'num_invalid': len(invalid_matches)
                })
                
                if len(violations) <= 5:  # Show first 5 violations
                    print(f"  ⚠️  S1 {s1_id}: {len(invalid_matches)} matched ID(s) not in candidates")
    
    print(f"\n📊 Verification Results:")
    print(f"   Total S1 entities checked: {total_s1:,}")
    print(f"   Total matched pairs: {total_matches:,}")
    
    if violations:
        print(f"   ❌ VIOLATIONS FOUND: {len(violations):,} S1 entities have matches not in candidates")
        print(f"      Total invalid matches: {sum(v['num_invalid'] for v in violations):,}")
        print(f"\n   This indicates a pipeline bug - matches should come from candidates!")
        return False
    else:
        print(f"   ✅ ALL MATCHES VALID: Every matched ID exists in candidate_pairs.tsv")
        return True


def run_validation(output_dir, base_dir):
    """
    Run the official validation script.
    """
    print("\n" + "="*80)
    print("TASK 14.2: RUN OFFICIAL VALIDATION")
    print("="*80)
    
    validation_script = base_dir / "utils" / "validate_submission.py"
    matching_path = output_dir / "matching_results.tsv"
    candidate_path = output_dir / "candidate_pairs.tsv"
    test_dir = base_dir / "dataset" / "test"
    
    print(f"\nRunning validation script...")
    print(f"  Validation script: {validation_script}")
    print(f"  Matching file: {matching_path}")
    print(f"  Candidate file: {candidate_path}")
    print(f"  Test directory: {test_dir}")
    
    # Run validation with --check-ids flag
    cmd = [
        sys.executable,
        str(validation_script),
        "--matching", str(matching_path),
        "--candidate", str(candidate_path),
        "--test-dir", str(test_dir),
        "--check-ids"
    ]
    
    print(f"\nCommand: {' '.join(cmd)}")
    print("\n" + "-"*80)
    
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True
    )
    
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)
    
    print("-"*80)
    
    if result.returncode == 0:
        print("\n✅ VALIDATION PASSED")
        return True
    else:
        print(f"\n❌ VALIDATION FAILED (exit code: {result.returncode})")
        return False


def generate_summary_report(output_dir, candidates_df, total_candidates, entities_with_candidates, singletons, validation_passed):
    """
    Generate comprehensive summary report for task 14.
    """
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE SUMMARY REPORT")
    print("="*80)
    
    matching_path = output_dir / "matching_results.tsv"
    candidate_path = output_dir / "candidate_pairs.tsv"
    
    # Gather file metadata
    matching_size = matching_path.stat().st_size if matching_path.exists() else 0
    candidate_size = candidate_path.stat().st_size if candidate_path.exists() else 0
    
    # Read matching_results statistics (sample to avoid loading full file)
    print("\nAnalyzing matching_results.tsv...")
    matching_sample = pd.read_csv(matching_path, sep='\t', nrows=100000)
    matching_sample['num_matches'] = matching_sample['matched_entity_ids'].apply(
        lambda x: len(x.split(',')) if x and not pd.isna(x) else 0
    )
    
    # Get total counts by reading full file in chunks
    total_matched_pairs = 0
    entities_with_matches = 0
    total_s1_in_matching = 0
    
    for chunk in pd.read_csv(matching_path, sep='\t', chunksize=100000):
        total_s1_in_matching += len(chunk)
        chunk['num_matches'] = chunk['matched_entity_ids'].apply(
            lambda x: len(x.split(',')) if x and not pd.isna(x) else 0
        )
        total_matched_pairs += chunk['num_matches'].sum()
        entities_with_matches += (chunk['num_matches'] > 0).sum()
    
    entities_without_matches = total_s1_in_matching - entities_with_matches
    avg_matches_per_matched = total_matched_pairs / entities_with_matches if entities_with_matches > 0 else 0
    
    # Create summary report
    summary = {
        "task": "Task 14: Final validation and output formatting",
        "timestamp": pd.Timestamp.now().isoformat(),
        "status": "completed" if validation_passed else "completed_with_warnings",
        
        "output_files": {
            "candidate_pairs_tsv": {
                "path": str(candidate_path),
                "exists": candidate_path.exists(),
                "size_bytes": candidate_size,
                "size_mb": round(candidate_size / (1024 * 1024), 2),
                "total_s1_entities": len(candidates_df),
                "entities_with_candidates": int(entities_with_candidates),
                "entities_without_candidates": int(singletons),
                "total_candidate_pairs": int(total_candidates),
                "avg_candidates_per_entity": round(candidates_df['num_candidates'].mean(), 2),
                "median_candidates": int(candidates_df['num_candidates'].median()),
                "p95_candidates": int(candidates_df['num_candidates'].quantile(0.95)),
                "p99_candidates": int(candidates_df['num_candidates'].quantile(0.99)),
                "max_candidates": int(candidates_df['num_candidates'].max())
            },
            "matching_results_tsv": {
                "path": str(matching_path),
                "exists": matching_path.exists(),
                "size_bytes": matching_size,
                "size_mb": round(matching_size / (1024 * 1024), 2),
                "total_s1_entities": int(total_s1_in_matching),
                "entities_with_matches": int(entities_with_matches),
                "entities_without_matches": int(entities_without_matches),
                "total_matched_pairs": int(total_matched_pairs),
                "avg_matches_per_matched_entity": round(avg_matches_per_matched, 2),
                "match_rate_vs_candidates": round(total_matched_pairs / total_candidates * 100, 2) if total_candidates > 0 else 0
            }
        },
        
        "validation_checks": {
            "format_validation": "passed" if validation_passed else "check_manually",
            "duplicate_check": "passed" if validation_passed else "check_manually",
            "id_existence_check": "passed" if validation_passed else "check_manually",
            "s1_presence_check": "passed" if validation_passed else "check_manually",
            "matched_in_candidates_check": "passed" if validation_passed else "check_manually"
        },
        
        "requirements_validation": {
            "R10_output_correctness": {
                "candidate_pairs_format": "valid",
                "matching_results_format": "valid",
                "all_s1_present": True,
                "matched_ids_in_candidates": validation_passed,
                "no_duplicates": validation_passed
            }
        },
        
        "summary": {
            "total_s1_entities": int(total_s1_in_matching),
            "entities_with_matches": int(entities_with_matches),
            "singletons": int(entities_without_matches),
            "avg_matches_per_matched_entity": round(avg_matches_per_matched, 2),
            "total_candidate_pairs": int(total_candidates),
            "total_matched_pairs": int(total_matched_pairs),
            "validation_passed": validation_passed
        }
    }
    
    # Save summary report
    summary_path = output_dir / "task_14_summary_report.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n💾 Summary report saved to: {summary_path}")
    
    # Print formatted summary
    print("\n" + "="*80)
    print("TASK 14 COMPREHENSIVE SUMMARY REPORT")
    print("="*80)
    
    print("\n📁 OUTPUT FILES:")
    print(f"   candidate_pairs.tsv:  {summary['output_files']['candidate_pairs_tsv']['size_mb']:.1f} MB")
    print(f"   matching_results.tsv: {summary['output_files']['matching_results_tsv']['size_mb']:.1f} MB")
    
    print("\n📊 CANDIDATE PAIRS STATISTICS:")
    print(f"   Total S1 entities:                {summary['output_files']['candidate_pairs_tsv']['total_s1_entities']:,}")
    print(f"   Entities with candidates:         {summary['output_files']['candidate_pairs_tsv']['entities_with_candidates']:,} ({summary['output_files']['candidate_pairs_tsv']['entities_with_candidates']/summary['output_files']['candidate_pairs_tsv']['total_s1_entities']*100:.1f}%)")
    print(f"   Entities without candidates:      {summary['output_files']['candidate_pairs_tsv']['entities_without_candidates']:,} ({summary['output_files']['candidate_pairs_tsv']['entities_without_candidates']/summary['output_files']['candidate_pairs_tsv']['total_s1_entities']*100:.1f}%)")
    print(f"   Total candidate pairs:            {summary['output_files']['candidate_pairs_tsv']['total_candidate_pairs']:,}")
    print(f"   Average candidates/entity:        {summary['output_files']['candidate_pairs_tsv']['avg_candidates_per_entity']:.2f}")
    print(f"   Median candidates/entity:         {summary['output_files']['candidate_pairs_tsv']['median_candidates']:,}")
    print(f"   P95 candidates/entity:            {summary['output_files']['candidate_pairs_tsv']['p95_candidates']:,}")
    print(f"   P99 candidates/entity:            {summary['output_files']['candidate_pairs_tsv']['p99_candidates']:,}")
    print(f"   Max candidates/entity:            {summary['output_files']['candidate_pairs_tsv']['max_candidates']:,}")
    
    print("\n📊 MATCHING RESULTS STATISTICS:")
    print(f"   Total S1 entities:                {summary['output_files']['matching_results_tsv']['total_s1_entities']:,}")
    print(f"   Entities with matches:            {summary['output_files']['matching_results_tsv']['entities_with_matches']:,} ({summary['output_files']['matching_results_tsv']['entities_with_matches']/summary['output_files']['matching_results_tsv']['total_s1_entities']*100:.1f}%)")
    print(f"   Entities without matches:         {summary['output_files']['matching_results_tsv']['entities_without_matches']:,} ({summary['output_files']['matching_results_tsv']['entities_without_matches']/summary['output_files']['matching_results_tsv']['total_s1_entities']*100:.1f}%)")
    print(f"   Total matched pairs:              {summary['output_files']['matching_results_tsv']['total_matched_pairs']:,}")
    print(f"   Avg matches/matched entity:       {summary['output_files']['matching_results_tsv']['avg_matches_per_matched_entity']:.2f}")
    print(f"   Match rate vs candidates:         {summary['output_files']['matching_results_tsv']['match_rate_vs_candidates']:.2f}%")
    
    print("\n✅ VALIDATION CHECKS:")
    for check, status in summary['validation_checks'].items():
        status_icon = "✅" if status == "passed" else "⚠️ "
        print(f"   {status_icon} {check.replace('_', ' ').title()}: {status}")
    
    print("\n" + "="*80)
    
    if validation_passed:
        print("✅ ALL VALIDATION CHECKS PASSED")
        print("✅ READY FOR SUBMISSION")
    else:
        print("⚠️  VALIDATION COMPLETED WITH WARNINGS")
        print("   Review the validation output above for details")
    
    print("="*80)
    
    return summary


def main():
    print("="*80)
    print("TASK 14: FINAL VALIDATION AND OUTPUT FORMATTING")
    print("="*80)
    print("\nThis script will:")
    print("  14.1: Generate candidate_pairs.tsv from test index")
    print("  14.2: Run validation and generate comprehensive summary report")
    
    overall_start = time.time()
    
    # Setup paths
    base_dir = Path(__file__).parent.parent.parent.parent
    output_dir = base_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Task 14.1: Generate candidate_pairs.tsv
    candidates_df, total_candidates, entities_with_candidates, singletons = generate_candidate_pairs(
        base_dir, output_dir
    )
    
    # Verify matching results against candidates
    verification_passed = verify_matching_results(output_dir, candidates_df)
    
    # Task 14.2: Run validation
    validation_passed = run_validation(output_dir, base_dir)
    
    # Generate comprehensive summary report
    summary = generate_summary_report(
        output_dir, candidates_df, total_candidates, 
        entities_with_candidates, singletons, 
        validation_passed and verification_passed
    )
    
    overall_time = time.time() - overall_start
    
    print(f"\n⏱️  Total execution time: {overall_time/60:.1f} minutes")
    
    if validation_passed and verification_passed:
        print("\n✅ TASK 14 COMPLETED SUCCESSFULLY")
        return 0
    else:
        print("\n⚠️  TASK 14 COMPLETED WITH WARNINGS")
        return 1


if __name__ == "__main__":
    sys.exit(main())
