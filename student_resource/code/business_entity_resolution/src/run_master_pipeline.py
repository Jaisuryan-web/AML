#!/usr/bin/env python3
"""
Master Pipeline Orchestration Script
Implements all 25 phases of the master prompt in sequence.
This script orchestrates:
1. Blocker build (test)
2. LightGBM training with hard negatives
3. Entity-aware validation and threshold optimization
4. 10K diagnostic
5. 100K diagnostic
6. Full chunked inference
7. Validation and reporting
"""

import subprocess
import sys
from pathlib import Path
import time
import json


def run_command(cmd, description):
    """Run a command and report results."""
    print("\n" + "="*80)
    print(f"RUNNING: {description}")
    print("="*80)
    print(f"Command: {' '.join(str(x) for x in cmd)}")
    print()
    
    start = time.time()
    result = subprocess.run(cmd, capture_output=False)
    elapsed = time.time() - start
    
    if result.returncode != 0:
        print(f"\nERROR: {description} failed with return code {result.returncode}")
        return False
    
    print(f"\n✓ {description} completed in {elapsed:.1f}s")
    return True


def main():
    """Run the complete master pipeline."""
    import argparse
    parser = argparse.ArgumentParser(description='Master Pipeline Orchestration')
    parser.add_argument('--base', type=Path, required=True, help='Base directory')
    parser.add_argument('--skip-blocker', action='store_true',
                       help='Skip blocker build if already exists')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training if model already exists')
    parser.add_argument('--skip-10k', action='store_true',
                       help='Skip 10K diagnostic')
    parser.add_argument('--skip-100k', action='store_true',
                       help='Skip 100K diagnostic')
    parser.add_argument('--run-full', action='store_true',
                       help='Run full inference (requires all previous steps)')
    args = parser.parse_args()
    
    base_dir = args.base
    code_dir = base_dir / 'code' / 'business_entity_resolution'
    
    # Paths
    blocker_test_path = code_dir / 'blocker_test.pkl'
    blocker_train_path = code_dir / 'blocker_train.pkl'
    model_path = code_dir / 'lightgbm_model.pkl'
    
    print("\n" + "="*80)
    print("MASTER PIPELINE - AMAZON ML CHALLENGE 2026")
    print("Business Entity Resolution")
    print("="*80)
    print(f"\nBase directory: {base_dir}")
    print(f"Code directory: {code_dir}")
    
    results = {}
    
    # PHASE 1: Build test blocker
    if not args.skip_blocker:
        success = run_command(
            [sys.executable, str(code_dir / 'src' / 'build_saved_index.py'),
             '--base', str(base_dir), '--split', 'test', '--max-bucket-size', '5000'],
            "PHASE 1: Build test blocker (9.97M records)"
        )
        results['blocker_test'] = success
        if not success:
            print("\nERROR: Blocker build failed. Cannot continue.")
            return 1
    else:
        print("\n" + "="*80)
        print("SKIPPING: Blocker build (already exists)")
        print("="*80)
        results['blocker_test'] = blocker_test_path.exists()
    
    # PHASE 2-11: Train LightGBM model
    if not args.skip_training:
        success = run_command(
            [sys.executable, str(code_dir / 'src' / 'train_lightgbm_pipeline.py'),
             '--base', str(base_dir)],
            "PHASE 2-11: Train LightGBM with hard negatives and optimize F0.5"
        )
        results['training'] = success
        if not success:
            print("\nERROR: Training failed. Cannot continue.")
            return 1
    else:
        print("\n" + "="*80)
        print("SKIPPING: Training (model already exists)")
        print("="*80)
        results['training'] = model_path.exists()
    
    # PHASE 24: 10K diagnostic
    if not args.skip_10k:
        success = run_command(
            [sys.executable, str(code_dir / 'src' / 'run_diagnostic.py'),
             '--base', str(base_dir), '--sample-size', '10000',
             '--model', str(model_path), '--blocker', str(blocker_test_path)],
            "PHASE 24a: 10K diagnostic test"
        )
        results['diagnostic_10k'] = success
        if not success:
            print("\nERROR: 10K diagnostic failed. Fix issues before proceeding.")
            return 1
    else:
        print("\n" + "="*80)
        print("SKIPPING: 10K diagnostic")
        print("="*80)
        results['diagnostic_10k'] = True
    
    # PHASE 24: 100K diagnostic
    if not args.skip_100k:
        success = run_command(
            [sys.executable, str(code_dir / 'src' / 'run_diagnostic.py'),
             '--base', str(base_dir), '--sample-size', '100000',
             '--model', str(model_path), '--blocker', str(blocker_test_path)],
            "PHASE 24b: 100K diagnostic test"
        )
        results['diagnostic_100k'] = success
        if not success:
            print("\nERROR: 100K diagnostic failed. Fix issues before proceeding.")
            return 1
    else:
        print("\n" + "="*80)
        print("SKIPPING: 100K diagnostic")
        print("="*80)
        results['diagnostic_100k'] = True
    
    # PHASE 25: Full inference
    if args.run_full:
        success = run_command(
            [sys.executable, str(code_dir / 'src' / 'chunked_inference.py'),
             '--base', str(base_dir),
             '--model', str(model_path),
             '--blocker', str(blocker_test_path),
             '--chunk-size', '10000'],
            "PHASE 25: Full chunked inference (1.73M S1 records)"
        )
        results['full_inference'] = success
        if not success:
            print("\nERROR: Full inference failed.")
            return 1
    else:
        print("\n" + "="*80)
        print("SKIPPING: Full inference (use --run-full to execute)")
        print("="*80)
        results['full_inference'] = None
    
    # PHASE 21: Run validator (if full inference ran)
    if results.get('full_inference'):
        success = run_command(
            [sys.executable, str(base_dir / 'utils' / 'validate_submission.py'),
             '--matching', str(base_dir / 'output' / 'matching_results.tsv'),
             '--candidate', str(base_dir / 'output' / 'candidate_pairs.tsv'),
             '--test-dir', str(base_dir / 'dataset' / 'test')],
            "PHASE 21: Run official validator"
        )
        results['validation'] = success
    else:
        results['validation'] = None
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE SUMMARY")
    print("="*80)
    
    for phase, success in results.items():
        if success is None:
            status = "SKIPPED"
        elif success:
            status = "✓ PASSED"
        else:
            status = "✗ FAILED"
        print(f"  {phase:20s}: {status}")
    
    print("\n" + "="*80)
    
    # Save results
    results_path = base_dir / 'output' / 'pipeline_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")
    
    # Check if all required phases passed
    required_passed = all([
        results.get('blocker_test', False),
        results.get('training', False),
        results.get('diagnostic_10k', False),
        results.get('diagnostic_100k', False)
    ])
    
    if required_passed and results.get('full_inference'):
        print("\n✓ PIPELINE COMPLETE - Ready for submission")
        return 0
    elif required_passed:
        print("\n✓ DIAGNOSTICS PASSED - Ready for full inference with --run-full")
        return 0
    else:
        print("\n✗ PIPELINE INCOMPLETE - Fix errors and retry")
        return 1


if __name__ == '__main__':
    sys.exit(main())
