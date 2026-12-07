#!/usr/bin/env python3
"""
Execute full test inference to generate output files.
This script runs Task 13.1, 14.1, and 14.2 from the memory-efficient-blocker spec.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from main_pipeline import EntityResolutionPipeline


def main():
    """Run full test inference pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run full test inference')
    parser.add_argument('--base-dir', type=str, 
                       default=r'c:\Users\admin\OneDrive\Documents\MLC\student_resource',
                       help='Base directory')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Sample size for S1 (default: all)')
    parser.add_argument('--source-limit', type=int, default=None,
                       help='Limit for S2+S3 records per source (default: all)')
    parser.add_argument('--batch-size', type=int, default=4,
                       help='Batch size for Ollama scoring')
    parser.add_argument('--disk-index-path', type=str, default=None,
                       help='Path to disk-backed blocker index')
    
    args = parser.parse_args()
    
    print("="*80)
    print("FULL TEST INFERENCE - TASK 13.1 + 14.1 + 14.2")
    print("="*80)
    print(f"\nBase directory: {args.base_dir}")
    print(f"Sample size: {args.sample_size or 'ALL (1.73M)'}")
    print(f"Source limit: {args.source_limit or 'ALL'}")
    print(f"Batch size: {args.batch_size}")
    
    # Initialize pipeline
    pipeline = EntityResolutionPipeline(base_dir=args.base_dir)
    
    # Run test inference
    print("\n" + "="*80)
    print("EXECUTING PREDICT_TEST")
    print("="*80)
    
    try:
        matching_path, candidate_path = pipeline.predict_test(
            sample_size=args.sample_size,
            source_limit=args.source_limit,
            batch_size=args.batch_size,
            disk_index_path=args.disk_index_path,
        )
        
        print("\n" + "="*80)
        print("SUCCESS - OUTPUT FILES GENERATED")
        print("="*80)
        print(f"\nMatching results: {matching_path}")
        print(f"Candidate pairs: {candidate_path}")
        
        # Run validation if available
        utils_dir = Path(args.base_dir) / 'utils'
        validator_path = utils_dir / 'validate_submission.py'
        
        if validator_path.exists():
            print("\n" + "="*80)
            print("RUNNING VALIDATION (TASK 14.2)")
            print("="*80)
            
            import subprocess
            result = subprocess.run([
                sys.executable,
                str(validator_path),
                '--matching', str(matching_path),
                '--candidate', str(candidate_path),
                '--test-dir', str(Path(args.base_dir) / 'dataset' / 'test')
            ], capture_output=True, text=True)
            
            print(result.stdout)
            if result.stderr:
                print("STDERR:", result.stderr)
            
            if result.returncode == 0:
                print("\n✓ VALIDATION PASSED")
            else:
                print(f"\n✗ VALIDATION FAILED (return code: {result.returncode})")
        else:
            print(f"\nWarning: Validator not found at {validator_path}")
            print("Skipping validation step")
        
        return 0
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
