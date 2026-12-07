#!/usr/bin/env python3
"""
Diagnostic Test Script - 10K and 100K Runs
Implements PHASE 24 of master prompt:
- Run 10K diagnostic before full run
- Run 100K diagnostic after 10K passes
- Validate output completeness
- Report statistics
"""

import pandas as pd
import numpy as np
import csv
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from compact_blocker import CompactMultiPassBlocker
from features import PairFeatureExtractor
from normalizer import normalizer


def run_diagnostic(base_dir: Path, sample_size: int, model_path: Path = None,
                  blocker_path: Path = None, use_disk_blocker: bool = True):
    """
    Run diagnostic test with specified sample size.
    """
    print("\n" + "="*80)
    print(f"DIAGNOSTIC TEST - {sample_size:,} S1 RECORDS")
    print("="*80)
    
    test_dir = base_dir / 'dataset' / 'test'
    output_dir = base_dir / 'output'
    
    # Load sample of S1
    print(f"\nLoading {sample_size:,} test Source-1 records...")
    s1_df = pd.read_csv(test_dir / 'test_source1.tsv', sep='\t', dtype=str, 
                       keep_default_na=False, nrows=sample_size)
    print(f"  Loaded {len(s1_df):,} records")
    
    # Setup output
    sample_output_dir = output_dir / f'diagnostic_{sample_size}'
    sample_output_dir.mkdir(parents=True, exist_ok=True)
    matching_path = sample_output_dir / 'matching_results.tsv'
    candidate_path = sample_output_dir / 'candidate_pairs.tsv'
    
    start_time = time.time()
    
    if use_disk_blocker:
        # Use disk-backed blocker for diagnostics
        from disk_blocker import DiskBackedBlocker
        
        print("\nUsing disk-backed blocker...")
        source_paths = [
            test_dir / 'test_source2.tsv',
            test_dir / 'test_source3.tsv',
        ]
        index_path = base_dir / 'code' / 'business_entity_resolution' / f'blocker_test_diagnostic_{sample_size}.sqlite'
        
        # Limit sources for diagnostic
        source_limit = min(100000, sample_size * 50)  # Reasonable limit for diagnostic
        
        blocker = DiskBackedBlocker(index_path, max_bucket_size=5000)
        blocker.build_from_tsv(source_paths, row_limit_per_source=source_limit)
        
        # Process S1 records
        print(f"\nProcessing {len(s1_df):,} S1 records...")
        
        candidate_count = 0
        match_count = 0
        zero_candidate_count = 0
        
        with open(matching_path, 'w', encoding='utf-8', newline='') as matching_file, \
             open(candidate_path, 'w', encoding='utf-8', newline='') as candidate_file:
            
            matching_writer = csv.writer(matching_file, delimiter='\t')
            candidate_writer = csv.writer(candidate_file, delimiter='\t')
            matching_writer.writerow(['source1_entity_id', 'matched_entity_ids'])
            candidate_writer.writerow(['source1_entity_id', 'candidate_entity_ids'])
            
            for _, s1_row in tqdm(s1_df.iterrows(), total=len(s1_df), desc="Scoring"):
                s1_id = s1_row['entity_id']
                
                # Retrieve candidates
                candidate_ids = blocker.retrieve_candidates(s1_row)
                candidate_records = blocker.get_records(candidate_ids)
                
                candidate_count += len(candidate_ids)
                if not candidate_ids:
                    zero_candidate_count += 1
                
                # For diagnostic, use simple heuristic matching
                # (In production, this would use the trained model)
                matches = []
                for cand_id in candidate_ids:
                    if cand_id in candidate_records:
                        cand_row = candidate_records[cand_id]
                        # Simple exact match heuristic
                        if (s1_row['business_name'].lower() == cand_row['business_name'].lower() and
                            s1_row['business_address'].lower() == cand_row['business_address'].lower()):
                            matches.append(cand_id)
                
                match_count += len(matches)
                
                candidate_writer.writerow([s1_id, ','.join(candidate_ids)])
                matching_writer.writerow([s1_id, ','.join(matches)])
        
        blocker.close()
        
    else:
        # Use in-memory blocker
        if blocker_path is None or not blocker_path.exists():
            print("\nERROR: Blocker path required for in-memory mode")
            return None, None
        
        print(f"\nLoading blocker from {blocker_path}...")
        blocker = CompactMultiPassBlocker.load_index(blocker_path)
        
        # Load S2+S3 for feature extraction
        print("\nLoading S2+S3 records...")
        s2_df = pd.read_csv(test_dir / 'test_source2.tsv', sep='\t', dtype=str, 
                           keep_default_na=False, nrows=sample_size * 50)
        s3_df = pd.read_csv(test_dir / 'test_source3.tsv', sep='\t', dtype=str, 
                           keep_default_na=False, nrows=sample_size * 50)
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        
        print(f"  Loaded {len(s2_s3_dict):,} S2+S3 records")
        
        # Load model if provided
        if model_path and model_path.exists():
            import pickle
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            model = model_data['model']
            threshold = model_data['threshold']
            feature_names = model_data['feature_names']
            feature_extractor = PairFeatureExtractor()
            print(f"  Model loaded with threshold {threshold:.4f}")
        else:
            model = None
            threshold = 0.5
            feature_names = None
            feature_extractor = None
            print("  No model loaded - using heuristic matching")
        
        candidate_count = 0
        match_count = 0
        zero_candidate_count = 0
        
        with open(matching_path, 'w', encoding='utf-8', newline='') as matching_file, \
             open(candidate_path, 'w', encoding='utf-8', newline='') as candidate_file:
            
            matching_writer = csv.writer(matching_file, delimiter='\t')
            candidate_writer = csv.writer(candidate_file, delimiter='\t')
            matching_writer.writerow(['source1_entity_id', 'matched_entity_ids'])
            candidate_writer.writerow(['source1_entity_id', 'candidate_entity_ids'])
            
            for _, s1_row in tqdm(s1_df.iterrows(), total=len(s1_df), desc="Processing"):
                s1_id = s1_row['entity_id']
                
                # Retrieve candidates
                candidates = blocker.retrieve_candidates(
                    s1_row['business_name'],
                    s1_row['business_address'],
                    s1_row['country']
                )
                
                candidate_ids = []
                candidate_scores = {}
                
                for cand_id in candidates:
                    if cand_id in s2_s3_dict:
                        candidate_ids.append(cand_id)
                        
                        if model and feature_extractor:
                            # Use model scoring
                            cand_row = pd.Series(s2_s3_dict[cand_id])
                            features = feature_extractor.extract_features(s1_row, cand_row)
                            feature_vector = pd.DataFrame([features])[feature_names]
                            score = model.predict(feature_vector)[0]
                            candidate_scores[cand_id] = score
                
                candidate_count += len(candidate_ids)
                if not candidate_ids:
                    zero_candidate_count += 1
                
                # Apply threshold
                if model:
                    matches = [cand_id for cand_id, score in candidate_scores.items() 
                              if score >= threshold]
                else:
                    # Heuristic: exact name match
                    matches = []
                    for cand_id in candidate_ids:
                        cand_row = s2_s3_dict[cand_id]
                        if s1_row['business_name'].lower() == cand_row['business_name'].lower():
                            matches.append(cand_id)
                
                match_count += len(matches)
                
                candidate_writer.writerow([s1_id, ','.join(sorted(candidate_ids))])
                matching_writer.writerow([s1_id, ','.join(sorted(matches))])
    
    elapsed = time.time() - start_time
    
    # Validate output
    print("\n" + "="*80)
    print("VALIDATING OUTPUT")
    print("="*80)
    
    # Check row counts
    matching_df = pd.read_csv(matching_path, sep='\t')
    candidate_df = pd.read_csv(candidate_path, sep='\t')
    
    print(f"\nInput S1: {len(s1_df):,}")
    print(f"Matching output rows: {len(matching_df):,}")
    print(f"Candidate output rows: {len(candidate_df):,}")
    
    # Check completeness
    input_s1_ids = set(s1_df['entity_id'])
    matching_s1_ids = set(matching_df['source1_entity_id'])
    candidate_s1_ids = set(candidate_df['source1_entity_id'])
    
    missing_matching = input_s1_ids - matching_s1_ids
    missing_candidate = input_s1_ids - candidate_s1_ids
    
    print(f"\nMissing from matching: {len(missing_matching)}")
    print(f"Missing from candidates: {len(missing_candidate)}")
    
    if len(missing_matching) > 0 or len(missing_candidate) > 0:
        print("ERROR: Output incomplete!")
        return None, None
    
    # Statistics
    print("\n" + "="*80)
    print("DIAGNOSTIC STATISTICS")
    print("="*80)
    
    print(f"\nProcessed S1: {len(s1_df):,}")
    print(f"Total candidates: {candidate_count:,}")
    print(f"Total matches: {match_count:,}")
    print(f"Zero-candidate S1: {zero_candidate_count:,} ({zero_candidate_count/len(s1_df)*100:.2f}%)")
    print(f"Avg candidates/S1: {candidate_count/len(s1_df):.2f}")
    print(f"Avg matches/S1: {match_count/len(s1_df):.2f}")
    print(f"Elapsed time: {elapsed:.1f}s")
    print(f"Throughput: {len(s1_df)/elapsed:.2f} S1/sec")
    
    print(f"\nOutput files:")
    print(f"  Matching: {matching_path}")
    print(f"  Candidates: {candidate_path}")
    
    print("\n" + "="*80)
    print("DIAGNOSTIC COMPLETE")
    print("="*80)
    
    return matching_path, candidate_path


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Diagnostic Test Script')
    parser.add_argument('--base', type=Path, required=True, help='Base directory')
    parser.add_argument('--sample-size', type=int, default=10000, 
                       help='Sample size for diagnostic')
    parser.add_argument('--model', type=Path, default=None,
                       help='Path to trained model (optional)')
    parser.add_argument('--blocker', type=Path, default=None,
                       help='Path to test blocker (optional)')
    parser.add_argument('--use-disk-blocker', action='store_true',
                       help='Use disk-backed blocker instead of in-memory')
    args = parser.parse_args()
    
    run_diagnostic(
        args.base, 
        args.sample_size,
        args.model,
        args.blocker,
        args.use_disk_blocker
    )
