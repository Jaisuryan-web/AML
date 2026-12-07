#!/usr/bin/env python
"""
Complete pipeline to generate high-quality matching_results.tsv for submission.

This script:
1. Trains a LightGBM model on training data (if needed)
2. Generates candidates for the full test set using CompactMultiPassBlocker
3. Scores candidates with the trained model
4. Optimizes threshold for high precision (F0.5 score)
5. Generates matching_results.tsv and candidate_pairs.tsv

Target: F0.5 score ≥ 0.998
"""

import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import time
import pickle
import json
import lightgbm as lgb
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from collections import defaultdict

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from features import PairFeatureExtractor

def load_training_data(base_dir):
    """Load training S1, S2, S3, and ground truth."""
    train_dir = base_dir / "dataset" / "train"
    
    print("\nLoading training data...")
    s1_df = pd.read_csv(train_dir / "train_source1.tsv", sep='\t')
    s2_df = pd.read_csv(train_dir / "train_source2.tsv", sep='\t')
    s3_df = pd.read_csv(train_dir / "train_source3.tsv", sep='\t')
    gt_df = pd.read_csv(train_dir / "train_ground_truth.tsv", sep='\t')
    
    print(f"  S1: {len(s1_df):,} records")
    print(f"  S2: {len(s2_df):,} records")
    print(f"  S3: {len(s3_df):,} records")
    print(f"  Ground truth: {len(gt_df):,} pairs")
    
    return s1_df, s2_df, s3_df, gt_df


def load_test_data(base_dir):
    """Load test S1, S2, S3."""
    test_dir = base_dir / "dataset" / "test"
    
    print("\nLoading test data...")
    s1_df = pd.read_csv(test_dir / "test_source1.tsv", sep='\t')
    s2_df = pd.read_csv(test_dir / "test_source2.tsv", sep='\t')
    s3_df = pd.read_csv(test_dir / "test_source3.tsv", sep='\t')
    
    print(f"  S1: {len(s1_df):,} records")
    print(f"  S2: {len(s2_df):,} records")
    print(f"  S3: {len(s3_df):,} records")
    
    return s1_df, s2_df, s3_df


def train_model(s1_df, s2_s3_df, gt_df, blocker, model_path, sample_size=50000):
    """Train LightGBM model on training data."""
    
    print("\n" + "="*80)
    print("TRAINING LIGHTGBM MODEL")
    print("="*80)
    
    # Create ground truth map
    gt_map = defaultdict(set)
    for _, row in gt_df.iterrows():
        s1_id = row['source1_entity_id']
        matched_ids_str = row['matched_entity_ids']
        
        # Parse comma-separated matched IDs
        if matched_ids_str and not pd.isna(matched_ids_str):
            matched_ids = [mid.strip() for mid in str(matched_ids_str).split(',') if mid.strip()]
            for mid in matched_ids:
                gt_map[s1_id].add(mid)
    
    print(f"\nGround truth: {len(gt_map):,} S1 entities with matches")
    
    # Sample S1 for training (to speed up)
    if len(s1_df) > sample_size:
        print(f"\nSampling {sample_size:,} S1 records for training...")
        # Sample proportionally from entities with/without matches
        s1_with_matches = s1_df[s1_df['entity_id'].isin(gt_map.keys())]
        s1_without_matches = s1_df[~s1_df['entity_id'].isin(gt_map.keys())]
        
        n_with = min(len(s1_with_matches), sample_size // 2)
        n_without = min(len(s1_without_matches), sample_size - n_with)
        
        s1_sample = pd.concat([
            s1_with_matches.sample(n=n_with, random_state=42),
            s1_without_matches.sample(n=n_without, random_state=42)
        ]).reset_index(drop=True)
    else:
        s1_sample = s1_df
    
    print(f"Training on {len(s1_sample):,} S1 records")
    
    # Generate candidates for training sample
    print("\nGenerating training candidates...")
    checkpoint_dir = Path(__file__).parent.parent / "checkpoints_train"
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_sample,
        chunk_size=10000,
        resume=False
    )
    
    # Build S2+S3 lookup
    s2_s3_dict = {}
    for idx, row in s2_s3_df.iterrows():
        entity_id = row['entity_id']
        s2_s3_dict[entity_id] = row.to_dict()  # Keep entity_id in the dict
    
    s1_dict = {}
    for idx, row in s1_sample.iterrows():
        entity_id = row['entity_id']
        s1_dict[entity_id] = row.to_dict()  # Keep entity_id in the dict
    
    # Extract features for all candidate pairs
    print("\nExtracting features...")
    feature_extractor = PairFeatureExtractor()
    
    X_list = []
    y_list = []
    
    for _, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Features"):
        s1_id = row['source1_entity_id']
        candidate_ids_str = row['candidate_entity_ids']
        
        if not candidate_ids_str or pd.isna(candidate_ids_str):
            continue
        
        candidate_ids = [cid.strip() for cid in candidate_ids_str.split(',') if cid.strip()]
        if not candidate_ids:
            continue
        
        s1_record = s1_dict.get(s1_id, {})
        true_matches = gt_map.get(s1_id, set())
        
        for candidate_id in candidate_ids:
            candidate_record = s2_s3_dict.get(candidate_id)
            if candidate_record is None:
                continue
            
            features = feature_extractor.extract_features(s1_record, candidate_record)
            X_list.append(features)
            
            # Label: 1 if true match, 0 otherwise
            y_list.append(1 if candidate_id in true_matches else 0)
    
    print(f"\n  Total pairs: {len(X_list):,}")
    print(f"  Positive pairs: {sum(y_list):,} ({sum(y_list)/len(y_list)*100:.2f}%)")
    
    # Convert to DataFrame
    X_df = pd.DataFrame(X_list)
    y = np.array(y_list)
    
    # Split train/validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_df, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n  Train: {len(X_train):,} pairs")
    print(f"  Validation: {len(X_val):,} pairs")
    
    # Train LightGBM
    print("\nTraining LightGBM...")
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 63,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'min_data_in_leaf': 50,
        'max_depth': 7,
    }
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=500,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=False),
            lgb.log_evaluation(period=50)
        ]
    )
    
    # Evaluate
    y_pred_proba = model.predict(X_val)
    
    from sklearn.metrics import roc_auc_score, precision_recall_curve
    auc = roc_auc_score(y_val, y_pred_proba)
    print(f"\n✅ Validation AUC: {auc:.4f}")
    
    # Find optimal threshold for F0.5 (precision-heavy)
    precision, recall, thresholds = precision_recall_curve(y_val, y_pred_proba)
    
    # F0.5 = (1 + 0.5^2) * (precision * recall) / (0.5^2 * precision + recall)
    f05_scores = (1.25 * precision * recall) / (0.25 * precision + recall + 1e-10)
    best_idx = np.argmax(f05_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f05 = f05_scores[best_idx]
    
    print(f"  Best threshold: {best_threshold:.4f}")
    print(f"  Best F0.5: {best_f05:.4f}")
    print(f"  Precision at best: {precision[best_idx]:.4f}")
    print(f"  Recall at best: {recall[best_idx]:.4f}")
    
    # Save model
    print(f"\nSaving model to {model_path}...")
    model_data = {
        'model': model,
        'feature_names': list(X_df.columns),
        'threshold': best_threshold,
        'f05_score': best_f05,
        'auc': auc
    }
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print("✅ Model saved")
    
    return model, list(X_df.columns), best_threshold


def generate_test_candidates(s1_df, s2_df, s3_df, checkpoint_dir):
    """Generate candidates for full test set."""
    
    print("\n" + "="*80)
    print("BUILDING TEST INDEX & GENERATING CANDIDATES")
    print("="*80)
    
    # Build blocker index
    blocker = CompactMultiPassBlocker(max_bucket_size=5000)
    index_start = time.time()
    blocker.build_indexes(s2_df, s3_df)
    index_time = time.time() - index_start
    
    print(f"\n✅ Index built in {index_time/60:.1f} minutes")
    print(f"   Total entities indexed: {blocker.id_mapper.size():,}")
    
    # Generate candidates
    streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
    
    candidates_start = time.time()
    candidates_df = streaming_blocker.generate_candidates_streaming(
        s1_df,
        chunk_size=20000,
        resume=True
    )
    candidates_time = time.time() - candidates_start
    
    print(f"\n✅ Candidates generated in {candidates_time/60:.1f} minutes")
    print(f"   Throughput: {len(candidates_df)/candidates_time:.1f} S1/sec")
    
    return candidates_df, blocker


def score_and_generate_matches(s1_df, s2_s3_df, candidates_df, model, feature_names, threshold):
    """Score all candidates and generate matching_results.tsv."""
    
    print("\n" + "="*80)
    print("SCORING CANDIDATES")
    print("="*80)
    
    print(f"\nScoring {len(candidates_df):,} S1 records...")
    print(f"Threshold: {threshold:.4f}")
    
    # Build lookups
    s2_s3_dict = {}
    for idx, row in s2_s3_df.iterrows():
        entity_id = row['entity_id']
        s2_s3_dict[entity_id] = row.to_dict()
    
    s1_dict = {}
    for idx, row in s1_df.iterrows():
        entity_id = row['entity_id']
        s1_dict[entity_id] = row.to_dict()
    
    feature_extractor = PairFeatureExtractor()
    
    matches_list = []
    total_pairs = 0
    total_matches = 0
    
    for _, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Scoring"):
        s1_id = row['source1_entity_id']
        candidate_ids_str = row['candidate_entity_ids']
        
        if not candidate_ids_str or pd.isna(candidate_ids_str):
            matches_list.append({
                'source1_entity_id': s1_id,
                'matched_entity_ids': ''
            })
            continue
        
        candidate_ids = [cid.strip() for cid in candidate_ids_str.split(',') if cid.strip()]
        
        if not candidate_ids:
            matches_list.append({
                'source1_entity_id': s1_id,
                'matched_entity_ids': ''
            })
            continue
        
        s1_record = s1_dict.get(s1_id, {})
        
        # Score each candidate
        matched_ids = []
        for candidate_id in candidate_ids:
            total_pairs += 1
            
            candidate_record = s2_s3_dict.get(candidate_id)
            if candidate_record is None:
                continue
            
            features = feature_extractor.extract_features(s1_record, candidate_record)
            feature_vector = np.array([[features.get(fn, 0) for fn in feature_names]])
            
            score = model.predict(feature_vector)[0]
            
            if score >= threshold:
                matched_ids.append(candidate_id)
                total_matches += 1
        
        matches_list.append({
            'source1_entity_id': s1_id,
            'matched_entity_ids': ','.join(matched_ids)
        })
    
    matches_df = pd.DataFrame(matches_list)
    
    print(f"\n✅ Scoring complete!")
    print(f"   Total candidate pairs: {total_pairs:,}")
    print(f"   Predicted matches: {total_matches:,}")
    print(f"   Match rate: {total_matches/total_pairs*100:.2f}%")
    
    return matches_df


def main():
    parser = argparse.ArgumentParser(description="Generate final submission files")
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip model training (use existing model)')
    parser.add_argument('--train-sample-size', type=int, default=50000,
                       help='Number of S1 records to sample for training (default: 50000)')
    
    args = parser.parse_args()
    
    # Paths
    base_dir = Path(__file__).parent.parent.parent.parent
    code_dir = base_dir / "code" / "business_entity_resolution"
    output_dir = base_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir_test = code_dir / "checkpoints_test"
    model_path = code_dir / "lightgbm_model.pkl"
    
    print("="*80)
    print("FINAL SUBMISSION GENERATION")
    print("="*80)
    print(f"\nTarget: High-precision matching (F0.5 >= 0.998)")
    print(f"Output: {output_dir}")
    
    overall_start = time.time()
    
    # Step 1: Train model (or load existing)
    train_blocker_path = code_dir / "train_blocker_index.pkl"
    
    if not args.skip_training or not model_path.exists():
        train_s1, train_s2, train_s3, train_gt = load_training_data(base_dir)
        
        # Build or load training index
        if train_blocker_path.exists():
            print(f"\nLoading existing training index from {train_blocker_path}...")
            with open(train_blocker_path, 'rb') as f:
                train_blocker = pickle.load(f)
            print("  ✅ Training index loaded")
        else:
            print("\nBuilding training index...")
            train_s2_s3 = pd.concat([train_s2, train_s3], ignore_index=True)
            train_blocker = CompactMultiPassBlocker(max_bucket_size=5000)
            train_blocker.build_indexes(train_s2, train_s3)
            
            # Save index for reuse
            print(f"\nSaving training index to {train_blocker_path}...")
            with open(train_blocker_path, 'wb') as f:
                pickle.dump(train_blocker, f)
            print("  ✅ Training index saved")
        
        train_s2_s3 = pd.concat([train_s2, train_s3], ignore_index=True)
        
        # Train model
        model, feature_names, threshold = train_model(
            train_s1, train_s2_s3, train_gt, train_blocker, model_path,
            sample_size=args.train_sample_size
        )
    else:
        print("\nLoading existing model...")
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        feature_names = model_data['feature_names']
        threshold = model_data['threshold']
        
        print(f"  ✅ Model loaded")
        print(f"  Threshold: {threshold:.4f}")
    
    # Step 2: Generate test candidates
    test_s1, test_s2, test_s3 = load_test_data(base_dir)
    test_s2_s3 = pd.concat([test_s2, test_s3], ignore_index=True)
    
    candidates_df, test_blocker = generate_test_candidates(
        test_s1, test_s2, test_s3, checkpoint_dir_test
    )
    
    # Save candidate_pairs.tsv
    candidate_path = output_dir / "candidate_pairs.tsv"
    print(f"\nWriting {candidate_path}...")
    candidates_df.to_csv(candidate_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(candidates_df):,} rows")
    
    # Step 3: Score and generate matches
    matches_df = score_and_generate_matches(
        test_s1, test_s2_s3, candidates_df, model, feature_names, threshold
    )
    
    # Save matching_results.tsv
    matching_path = output_dir / "matching_results.tsv"
    print(f"\nWriting {matching_path}...")
    matches_df.to_csv(matching_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(matches_df):,} rows")
    
    overall_time = time.time() - overall_start
    
    # Final summary
    print("\n" + "="*80)
    print("✅ SUBMISSION FILES GENERATED")
    print("="*80)
    print(f"\n📁 candidate_pairs.tsv: {candidate_path}")
    print(f"📁 matching_results.tsv: {matching_path}")
    print(f"\n⏱️  Total time: {overall_time/3600:.1f} hours ({overall_time/60:.0f} minutes)")
    
    # Statistics
    n_with_matches = (matches_df['matched_entity_ids'] != '').sum()
    total_matched_pairs = matches_df['matched_entity_ids'].str.split(',').str.len().sum()
    
    print(f"\nStatistics:")
    print(f"  Total S1 entities: {len(matches_df):,}")
    print(f"  S1 with matches: {n_with_matches:,} ({n_with_matches/len(matches_df)*100:.1f}%)")
    print(f"  Total matched pairs: {total_matched_pairs:,}")
    
    print("\n✅ Ready for submission!")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
