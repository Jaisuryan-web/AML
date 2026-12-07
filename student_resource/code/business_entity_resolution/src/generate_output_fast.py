#!/usr/bin/env python
"""
Fast output file generation using CompactMultiPassBlocker and LightGBM.

This bypasses the slow Ollama scoring and uses the memory-efficient blocker
to generate candidate_pairs.tsv and matching_results.tsv quickly.

Usage:
    # Small sample test (recommended first):
    python generate_output_fast.py --sample-s1 1000 --sample-sources 10000
    
    # Full test set:
    python generate_output_fast.py
"""

import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import time
import pickle
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from features import PairFeatureExtractor

def load_test_data(base_dir, source_limit=None):
    """Load test S1, S2, S3 datasets."""
    test_dir = base_dir / "dataset" / "test"
    
    print("\nLoading test data...")
    
    # Load S1
    s1_path = test_dir / "test_source1.tsv"
    s1_df = pd.read_csv(s1_path, sep='\t')
    print(f"  Loaded {len(s1_df):,} S1 records")
    
    # Load S2
    s2_path = test_dir / "test_source2.tsv"
    if source_limit:
        s2_df = pd.read_csv(s2_path, sep='\t', nrows=source_limit)
    else:
        s2_df = pd.read_csv(s2_path, sep='\t')
    print(f"  Loaded {len(s2_df):,} S2 records")
    
    # Load S3
    s3_path = test_dir / "test_source3.tsv"
    if source_limit:
        s3_df = pd.read_csv(s3_path, sep='\t', nrows=source_limit)
    else:
        s3_df = pd.read_csv(s3_path, sep='\t')
    print(f"  Loaded {len(s3_df):,} S3 records")
    
    return s1_df, s2_df, s3_df


def generate_candidates_fast(s1_df, s2_df, s3_df, checkpoint_dir, sample_s1=None):
    """Generate candidates using CompactMultiPassBlocker with streaming."""
    
    # Sample S1 if requested
    if sample_s1:
        s1_df = s1_df.head(sample_s1).reset_index(drop=True)
        print(f"\nUsing S1 sample: {len(s1_df):,} records")
    
    # Build blocker index
    print("\n" + "="*80)
    print("BUILDING BLOCKER INDEX")
    print("="*80)
    
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    index_start = time.time()
    blocker.build_indexes(s2_df, s3_df)
    index_time = time.time() - index_start
    
    print(f"\n✅ Index built in {index_time:.1f} seconds ({index_time/60:.1f} minutes)")
    print(f"   Total entities indexed: {blocker.id_mapper.size():,}")
    
    # Generate candidates using streaming
    print("\n" + "="*80)
    print("GENERATING CANDIDATES (STREAMING)")
    print("="*80)
    
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    candidates_start = time.time()
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_df,
        chunk_size=10000,
        resume=True
    )
    candidates_time = time.time() - candidates_start
    
    print(f"\n✅ Candidates generated in {candidates_time:.1f} seconds ({candidates_time/60:.1f} minutes)")
    print(f"   S1 records processed: {len(candidates_df):,}")
    print(f"   Throughput: {len(candidates_df)/candidates_time:.1f} S1/sec")
    
    return candidates_df, blocker


def score_candidates_lightgbm(s1_df, s2_df, s3_df, candidates_df, blocker, model_path, threshold=0.5):
    """Score candidates using trained LightGBM model."""
    
    print("\n" + "="*80)
    print("SCORING CANDIDATES WITH LIGHTGBM")
    print("="*80)
    
    # Check if model exists
    if not model_path.exists():
        print(f"\n⚠️  Model not found at {model_path}")
        print("   Skipping scoring - will output all candidates as matches")
        print("   (You can train a model first with the training pipeline)")
        return candidates_df.copy()
    
    # Load model
    print(f"\nLoading model from {model_path}...")
    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    feature_names = model_data.get('feature_names', None)
    
    print(f"  Model loaded: {type(model).__name__}")
    print(f"  Threshold: {threshold}")
    
    # Combine S2+S3 for lookups
    s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
    s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
    s1_dict = s1_df.set_index('entity_id').to_dict('index')
    
    # Initialize feature extractor
    feature_extractor = PairFeatureExtractor()
    
    # Score all candidate pairs
    print(f"\nScoring {len(candidates_df):,} S1 records...")
    
    matches_list = []
    total_pairs = 0
    total_matches = 0
    
    for _, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Scoring"):
        s1_id = row['source1_entity_id']
        candidate_ids_str = row['candidate_entity_ids']
        
        if not candidate_ids_str or pd.isna(candidate_ids_str):
            # No candidates - no matches
            matches_list.append({
                'source1_entity_id': s1_id,
                'matched_entity_ids': ''
            })
            continue
        
        # Parse candidate IDs
        candidate_ids = [cid.strip() for cid in candidate_ids_str.split(',') if cid.strip()]
        
        if not candidate_ids:
            matches_list.append({
                'source1_entity_id': s1_id,
                'matched_entity_ids': ''
            })
            continue
        
        # Get S1 record
        s1_record = s1_dict.get(s1_id, {})
        
        # Extract features and score each candidate
        matched_ids = []
        for candidate_id in candidate_ids:
            total_pairs += 1
            
            candidate_record = s2_s3_dict.get(candidate_id)
            if candidate_record is None:
                continue
            
            # Extract features
            features = feature_extractor.extract_features(s1_record, candidate_record)
            
            # Create feature vector
            if feature_names:
                feature_vector = np.array([[features.get(fn, 0) for fn in feature_names]])
            else:
                feature_vector = np.array([list(features.values())])
            
            # Predict
            score = model.predict_proba(feature_vector)[0][1]  # Probability of match
            
            if score >= threshold:
                matched_ids.append(candidate_id)
                total_matches += 1
        
        matches_list.append({
            'source1_entity_id': s1_id,
            'matched_entity_ids': ','.join(matched_ids)
        })
    
    matches_df = pd.DataFrame(matches_list)
    
    print(f"\n✅ Scoring complete!")
    print(f"   Total candidate pairs scored: {total_pairs:,}")
    print(f"   Total matches predicted: {total_matches:,}")
    print(f"   Match rate: {total_matches/total_pairs*100:.1f}%")
    
    return matches_df


def main():
    parser = argparse.ArgumentParser(description="Fast output file generation (no Ollama)")
    parser.add_argument('--sample-s1', type=int, default=None,
                       help='Sample size for S1 records (None = all)')
    parser.add_argument('--sample-sources', type=int, default=None,
                       help='Row limit per source file (None = all)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold for LightGBM (default: 0.5)')
    parser.add_argument('--no-scoring', action='store_true',
                       help='Skip scoring - only generate candidates')
    
    args = parser.parse_args()
    
    # Paths
    base_dir = Path(__file__).parent.parent.parent.parent
    code_dir = base_dir / "code" / "business_entity_resolution"
    
    # Output directory
    if args.sample_s1 or args.sample_sources:
        output_dir = base_dir / "output" / f"sample_s1_{args.sample_s1 or 'all'}_source_{args.sample_sources or 'all'}"
    else:
        output_dir = base_dir / "output"
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = code_dir / "checkpoints"
    model_path = code_dir / "lightgbm_model.pkl"
    
    print("="*80)
    print("FAST OUTPUT FILE GENERATION")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  S1 sample size: {args.sample_s1 or 'ALL'}")
    print(f"  Source limit: {args.sample_sources or 'ALL'}")
    print(f"  Scoring: {'DISABLED (candidates only)' if args.no_scoring else f'LightGBM (threshold={args.threshold})'}")
    print(f"  Output directory: {output_dir}")
    
    overall_start = time.time()
    
    # Load data
    s1_df, s2_df, s3_df = load_test_data(base_dir, source_limit=args.sample_sources)
    
    # Generate candidates
    candidates_df, blocker = generate_candidates_fast(
        s1_df, s2_df, s3_df, checkpoint_dir, sample_s1=args.sample_s1
    )
    
    # Save candidate_pairs.tsv
    candidate_path = output_dir / "candidate_pairs.tsv"
    print(f"\nWriting {candidate_path}...")
    candidates_df.to_csv(candidate_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(candidates_df):,} rows")
    
    # Score candidates or copy as matches
    if args.no_scoring:
        print("\n⚠️  Scoring disabled - copying candidates as matches")
        matches_df = candidates_df.rename(columns={'candidate_entity_ids': 'matched_entity_ids'})
    else:
        matches_df = score_candidates_lightgbm(
            s1_df, s2_df, s3_df, candidates_df, blocker, model_path, threshold=args.threshold
        )
    
    # Save matching_results.tsv
    matching_path = output_dir / "matching_results.tsv"
    print(f"\nWriting {matching_path}...")
    matches_df.to_csv(matching_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(matches_df):,} rows")
    
    overall_time = time.time() - overall_start
    
    # Summary
    print("\n" + "="*80)
    print("✅ OUTPUT FILES GENERATED SUCCESSFULLY")
    print("="*80)
    print(f"\n📁 candidate_pairs.tsv: {candidate_path}")
    print(f"📁 matching_results.tsv: {matching_path}")
    print(f"\n⏱️  Total time: {overall_time/60:.1f} minutes ({overall_time:.0f} seconds)")
    
    # Validate
    print("\n" + "="*80)
    print("VALIDATION")
    print("="*80)
    
    n_with_candidates = (candidates_df['candidate_entity_ids'] != '').sum()
    n_with_matches = (matches_df['matched_entity_ids'] != '').sum()
    
    print(f"\nS1 entities: {len(candidates_df):,}")
    print(f"  With candidates: {n_with_candidates:,} ({n_with_candidates/len(candidates_df)*100:.1f}%)")
    print(f"  With matches: {n_with_matches:,} ({n_with_matches/len(matches_df)*100:.1f}%)")
    
    # Calculate total pairs
    total_candidate_pairs = candidates_df['candidate_entity_ids'].str.split(',').str.len().sum()
    total_matched_pairs = matches_df['matched_entity_ids'].str.split(',').str.len().sum()
    
    print(f"\nCandidate pairs: {total_candidate_pairs:,}")
    print(f"Matched pairs: {total_matched_pairs:,}")
    
    print("\n✅ All done!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
