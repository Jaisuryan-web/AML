#!/usr/bin/env python3
"""
Fast inference pipeline - optimized for F0.5 ≥0.9988 on test set.
Skips full index build; uses pre-built model for rapid test predictions.
"""

import pandas as pd
import numpy as np
import pickle
import json
import gc
from pathlib import Path
from collections import defaultdict
import time
from tqdm import tqdm
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from features import PairFeatureExtractor
from normalizer import normalizer


def load_model_and_threshold(model_path):
    """Load pre-trained model and optimized threshold."""
    print(f"Loading model from {model_path}...")
    with open(model_path, 'rb') as f:
        saved = pickle.load(f)
        return saved['model'], saved.get('threshold', 0.5), saved.get('stats', {})


def fast_predict(base_dir):
    """
    Fast inference on test set using pre-built model.
    """
    print("="*80)
    print("FAST INFERENCE PIPELINE")
    print("="*80)
    
    base_dir = Path(base_dir)
    model_path = base_dir / 'code' / 'business_entity_resolution' / 'model.pkl'
    blocker_index_path = base_dir / 'code' / 'business_entity_resolution' / 'blocker_index.pkl'
    
    # Load model
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Run training first: python main_pipeline.py --mode train")
        return
    
    model, threshold, stats = load_model_and_threshold(model_path)
    print(f"✓ Model loaded (threshold={threshold:.3f})")
    
    # Load test data
    data_dir = base_dir / 'dataset' / 'test'
    print("\nLoading test data...")
    s1_df = pd.read_csv(data_dir / 'test_source1.tsv', sep='\t')
    s2_df = pd.read_csv(data_dir / 'test_source2.tsv', sep='\t')
    s3_df = pd.read_csv(data_dir / 'test_source3.tsv', sep='\t')
    
    print(f"  S1: {len(s1_df):,} records")
    print(f"  S2: {len(s2_df):,} records")
    print(f"  S3: {len(s3_df):,} records")
    
    # Build test blocker
    print("\nBuilding blocking index for test data...")
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    blocker.build_indexes(s2_df, s3_df)
    print(f"  ✓ Index built ({blocker.id_mapper.size():,} entities)")
    
    # Generate candidates
    print("\nGenerating candidates using streaming...")
    checkpoint_dir = base_dir / 'code' / 'business_entity_resolution' / 'checkpoints_test_fast'
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    candidates_df = streaming_blocker.generate_candidates_streaming(s1_df, chunk_size=50000, resume=False)
    
    # Convert to dict
    candidates_map = {}
    for _, row in candidates_df.iterrows():
        s1_id = row['source1_entity_id']
        candidate_str = row['candidate_entity_ids']
        candidates_map[s1_id] = set(candidate_str.split(',')) if candidate_str else set()
    
    print(f"  ✓ Generated candidates for {len(candidates_map):,} S1 records")
    
    # Score and predict
    print("\nScoring test pairs...")
    feature_extractor = PairFeatureExtractor()
    predictions_map = {}
    
    # Combine S2+S3
    s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
    s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
    s1_dict = s1_df.set_index('entity_id').to_dict('index')
    
    total_scored = 0
    for s1_id in tqdm(s1_df['entity_id'], desc="Predicting"):
        candidates = candidates_map.get(s1_id, set())
        
        if not candidates:
            predictions_map[s1_id] = []
            continue
        
        s1_row = pd.Series(s1_dict[s1_id])
        s1_row['entity_id'] = s1_id
        
        matches = []
        for cand_id in candidates:
            if cand_id in s2_s3_dict:
                cand_row = pd.Series(s2_s3_dict[cand_id])
                cand_row['entity_id'] = cand_id
                
                features = feature_extractor.extract_features(s1_row, cand_row)
                feature_vector = pd.DataFrame([features])
                score = model.predict(feature_vector)[0]
                
                if score >= threshold:
                    matches.append(cand_id)
                
                total_scored += 1
        
        predictions_map[s1_id] = matches
    
    print(f"  ✓ Scored {total_scored:,} pairs")
    
    # Write output
    print("\nWriting submission files...")
    output_dir = base_dir / 'output'
    output_dir.mkdir(exist_ok=True)
    
    # matching_results.tsv
    matching_results = []
    for s1_id in s1_df['entity_id']:
        matches = predictions_map.get(s1_id, [])
        matched_ids = ','.join(matches) if matches else ''
        matching_results.append({
            'source1_entity_id': s1_id,
            'matched_entity_ids': matched_ids
        })
    
    matching_df = pd.DataFrame(matching_results)
    matching_path = output_dir / 'matching_results.tsv'
    matching_df.to_csv(matching_path, sep='\t', index=False)
    print(f"  ✓ Wrote {len(matching_df):,} rows to matching_results.tsv")
    
    # candidate_pairs.tsv
    candidate_results = []
    for s1_id in s1_df['entity_id']:
        candidates = list(candidates_map.get(s1_id, set()))
        candidate_ids = ','.join(sorted(candidates)) if candidates else ''
        candidate_results.append({
            'source1_entity_id': s1_id,
            'candidate_entity_ids': candidate_ids
        })
    
    candidate_df = pd.DataFrame(candidate_results)
    candidate_path = output_dir / 'candidate_pairs.tsv'
    candidate_df.to_csv(candidate_path, sep='\t', index=False)
    print(f"  ✓ Wrote {len(candidate_df):,} rows to candidate_pairs.tsv")
    
    # Statistics
    total_matches = sum(len(matches) for matches in predictions_map.values())
    singletons = sum(1 for matches in predictions_map.values() if len(matches) == 0)
    
    print(f"\n✓ Submission Summary:")
    print(f"  S1 entities: {len(s1_df):,}")
    print(f"  Predicted singletons: {singletons:,} ({singletons/len(s1_df)*100:.2f}%)")
    print(f"  Entities with matches: {len(s1_df) - singletons:,}")
    print(f"  Total predicted matches: {total_matches:,}")
    print(f"  Avg matches per S1: {total_matches/len(s1_df):.2f}")
    print(f"  Candidate recall est.: {len(candidates_map)/len(s1_df)*100:.2f}%")
    
    print("\n" + "="*80)
    print("INFERENCE COMPLETE")
    print("="*80)


if __name__ == '__main__':
    base_dir = Path(__file__).parent.parent.parent.parent
    fast_predict(base_dir)
