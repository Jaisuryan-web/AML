#!/usr/bin/env python3
"""
Disk-Backed LightGBM Training Pipeline
Uses disk-backed blocker to avoid memory issues with large datasets.
Implements PHASE 2-11 of the master prompt with disk-based candidate generation.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, Set, List, Tuple
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from disk_blocker import DiskBackedBlocker
from features import PairFeatureExtractor
from normalizer import normalizer


class DiskBackedTrainingPipeline:
    """
    Training pipeline using disk-backed blocker for memory efficiency.
    """
    
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.feature_extractor = PairFeatureExtractor()
        self.model = None
        self.threshold = 0.5
        self.stats = {}
        
    def load_data(self):
        """Load training data."""
        print("\n" + "="*80)
        print("LOADING TRAINING DATA")
        print("="*80)
        
        data_dir = self.base_dir / 'dataset' / 'train'
        
        s1_df = pd.read_csv(data_dir / 'train_source1.tsv', sep='\t', dtype=str, keep_default_na=False)
        s2_df = pd.read_csv(data_dir / 'train_source2.tsv', sep='\t', dtype=str, keep_default_na=False)
        s3_df = pd.read_csv(data_dir / 'train_source3.tsv', sep='\t', dtype=str, keep_default_na=False)
        gt_df = pd.read_csv(data_dir / 'train_ground_truth.tsv', sep='\t', dtype=str, keep_default_na=False)
        
        print(f"  Source-1: {len(s1_df):,} records")
        print(f"  Source-2: {len(s2_df):,} records")
        print(f"  Source-3: {len(s3_df):,} records")
        print(f"  Ground truth: {len(gt_df):,} records")
        
        return s1_df, s2_df, s3_df, gt_df
    
    def build_or_load_blocker(self, s2_df, s3_df, rebuild=False, sample_size=None):
        """Build or load disk-backed blocking index."""
        print("\n" + "="*80)
        print("BUILDING/LOADING DISK-BACKED BLOCKING INDEX")
        print("="*80)
        
        index_path = self.base_dir / 'code' / 'business_entity_resolution' / 'blocker_train.sqlite'
        
        if rebuild or not index_path.exists():
            print("\nBuilding disk-backed blocking indexes...")
            source_paths = [
                self.base_dir / 'dataset' / 'train' / 'train_source2.tsv',
                self.base_dir / 'dataset' / 'train' / 'train_source3.tsv',
            ]
            
            blocker = DiskBackedBlocker(index_path, max_bucket_size=5000)
            
            # Limit rows if sample_size specified
            row_limit = None
            if sample_size:
                row_limit = sample_size * 50  # Reasonable multiplier
            
            blocker.build_from_tsv(source_paths, row_limit_per_source=row_limit)
            print(f"  Index saved to {index_path}")
        else:
            print(f"\nLoading existing index from {index_path}...")
            blocker = DiskBackedBlocker(index_path, max_bucket_size=5000)
            print("  Index loaded successfully")
        
        return blocker
    
    def generate_candidates_disk(self, s1_df, blocker, sample_size=None):
        """Generate candidates using disk-backed blocker."""
        print("\n" + "="*80)
        print("GENERATING CANDIDATES (DISK-BACKED)")
        print("="*80)
        
        if sample_size and sample_size < len(s1_df):
            print(f"\nUsing sample of {sample_size:,} S1 records...")
            s1_df = s1_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        
        candidates_map = {}
        total_candidates = 0
        zero_candidate_count = 0
        
        for _, s1_row in tqdm(s1_df.iterrows(), total=len(s1_df), desc="Retrieving candidates"):
            s1_id = s1_row['entity_id']
            candidate_ids = blocker.retrieve_candidates(s1_row)
            candidates_map[s1_id] = set(candidate_ids)
            total_candidates += len(candidate_ids)
            if not candidate_ids:
                zero_candidate_count += 1
        
        print(f"  Generated candidates for {len(candidates_map):,} S1 entities")
        print(f"  Total candidates: {total_candidates:,}")
        print(f"  Avg candidates per S1: {total_candidates/len(candidates_map):.2f}")
        print(f"  Zero-candidate S1: {zero_candidate_count:,} ({zero_candidate_count/len(candidates_map)*100:.2f}%)")
        
        blocker.close()
        
        return candidates_map
    
    def evaluate_recall(self, s1_df, gt_df, candidates_map):
        """Evaluate candidate recall."""
        print("\n" + "="*80)
        print("EVALUATING CANDIDATE RECALL")
        print("="*80)
        
        total_true_matches = 0
        recovered_true_matches = 0
        s1_with_matches = 0
        s1_recovered = 0
        
        for _, gt_row in gt_df.iterrows():
            s1_id = gt_row['source1_entity_id']
            matched = gt_row['matched_entity_ids']
            if matched:
                true_matches = set(matched.split(','))
                total_true_matches += len(true_matches)
                s1_with_matches += 1
                
                candidates = candidates_map.get(s1_id, set())
                recovered = len(true_matches & candidates)
                recovered_true_matches += recovered
                if recovered == len(true_matches):
                    s1_recovered += 1
        
        pair_recall = recovered_true_matches / total_true_matches if total_true_matches > 0 else 0.0
        entity_recall = s1_recovered / s1_with_matches if s1_with_matches > 0 else 0.0
        
        print(f"  Pair-level recall: {pair_recall*100:.2f}% ({recovered_true_matches}/{total_true_matches})")
        print(f"  Entity-level recall: {entity_recall*100:.2f}% ({s1_recovered}/{s1_with_matches})")
        
        return {
            'pair_recall': pair_recall,
            'entity_recall': entity_recall,
            'total_matches': total_true_matches,
            'recovered_matches': recovered_true_matches
        }
    
    def generate_training_pairs_streaming(self, s1_df, s2_df, s3_df, gt_df, candidates_map, 
                                           hard_neg_ratio=3.0):
        """
        Generate training pairs with streaming to avoid memory issues.
        """
        print("\n" + "="*80)
        print("GENERATING TRAINING PAIRS (STREAMING)")
        print("="*80)
        
        # Parse ground truth
        gt_map = {}
        for _, row in gt_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            gt_map[s1_id] = set(matched.split(',')) if matched else set()
        
        # Combine candidate sources
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        s1_dict = s1_df.set_index('entity_id').to_dict('index')
        
        # Stream pairs to disk to avoid memory issues
        pairs_file = self.base_dir / 'code' / 'business_entity_resolution' / 'training_pairs.csv'
        
        total_positives = 0
        total_negatives = 0
        
        print("  Generating pair features with streaming...")
        with open(pairs_file, 'w', encoding='utf-8') as f:
            # Write header
            header_written = False
            
            for s1_id in tqdm(s1_df['entity_id'], desc="Processing S1 entities"):
                true_matches = gt_map.get(s1_id, set())
                candidates = candidates_map.get(s1_id, set())
                
                if not s1_id in s1_dict:
                    continue
                    
                s1_row = pd.Series(s1_dict[s1_id])
                s1_row['entity_id'] = s1_id
                
                # Generate positive pairs
                for match_id in true_matches:
                    if match_id in s2_s3_dict:
                        cand_row = pd.Series(s2_s3_dict[match_id])
                        cand_row['entity_id'] = match_id
                        features = self.feature_extractor.extract_features(s1_row, cand_row)
                        features['s1_entity_id'] = s1_id
                        features['cand_entity_id'] = match_id
                        features['label'] = 1
                        features['is_hard_negative'] = 0
                        
                        if not header_written:
                            f.write(','.join(features.keys()) + '\n')
                            header_written = True
                        f.write(','.join(str(v) for v in features.values()) + '\n')
                        total_positives += 1
                
                # Generate hard negative pairs
                negatives = candidates - true_matches
                max_negatives = max(int(len(true_matches) * hard_neg_ratio), 10)
                
                if len(negatives) > max_negatives:
                    negatives = set(list(negatives)[:max_negatives])
                
                for neg_id in negatives:
                    if neg_id in s2_s3_dict:
                        cand_row = pd.Series(s2_s3_dict[neg_id])
                        cand_row['entity_id'] = neg_id
                        features = self.feature_extractor.extract_features(s1_row, cand_row)
                        features['s1_entity_id'] = s1_id
                        features['cand_entity_id'] = neg_id
                        features['label'] = 0
                        features['is_hard_negative'] = 1
                        
                        if not header_written:
                            f.write(','.join(features.keys()) + '\n')
                            header_written = True
                        f.write(','.join(str(v) for v in features.values()) + '\n')
                        total_negatives += 1
        
        print(f"  Positive pairs: {total_positives:,}")
        print(f"  Negative pairs: {total_negatives:,}")
        print(f"  Total pairs: {total_positives + total_negatives:,}")
        print(f"  Pairs saved to {pairs_file}")
        
        # Load pairs as DataFrame for training
        print("\n  Loading pairs for training...")
        pairs_df = pd.read_csv(pairs_file)
        
        return pairs_df
    
    def entity_aware_split(self, s1_df, pairs_df, test_size=0.2, random_state=42):
        """Entity-aware validation split."""
        print("\n" + "="*80)
        print(f"ENTITY-AWARE VALIDATION SPLIT ({int((1-test_size)*100)}%/{int(test_size*100)}%)")
        print("="*80)
        
        unique_s1_ids = s1_df['entity_id'].unique()
        train_s1_ids, val_s1_ids = train_test_split(
            unique_s1_ids,
            test_size=test_size,
            random_state=random_state
        )
        
        print(f"  Train S1 entities: {len(train_s1_ids):,}")
        print(f"  Validation S1 entities: {len(val_s1_ids):,}")
        
        train_mask = pairs_df['s1_entity_id'].isin(train_s1_ids)
        val_mask = pairs_df['s1_entity_id'].isin(val_s1_ids)
        
        train_pairs = pairs_df[train_mask].reset_index(drop=True)
        val_pairs = pairs_df[val_mask].reset_index(drop=True)
        
        print(f"  Train pairs: {len(train_pairs):,}")
        print(f"  Validation pairs: {len(val_pairs):,}")
        
        return train_pairs, val_pairs, train_s1_ids, val_s1_ids
    
    def train_lightgbm(self, train_pairs, val_pairs):
        """Train LightGBM model."""
        print("\n" + "="*80)
        print("TRAINING LIGHTGBM MODEL")
        print("="*80)
        
        # Prepare features
        feature_cols = [col for col in train_pairs.columns 
                       if col not in ['s1_entity_id', 'cand_entity_id', 'label']]
        
        X_train = train_pairs[feature_cols]
        y_train = train_pairs['label']
        X_val = val_pairs[feature_cols]
        y_val = val_pairs['label']
        
        print(f"  Features: {len(feature_cols)}")
        print(f"  Train samples: {len(X_train):,}")
        print(f"  Validation samples: {len(X_val):,}")
        
        # Create datasets
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        # Parameters
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 63,
            'learning_rate': 0.03,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'min_data_in_leaf': 50,
            'verbose': -1,
            'seed': 42,
            'is_unbalance': True
        }
        
        print("\n  Training with early stopping...")
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=2000,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=100, verbose=False),
                lgb.log_evaluation(period=100)
            ]
        )
        
        print(f"\n  Best iteration: {self.model.best_iteration}")
        print(f"  Best AUC: {self.model.best_score['valid']['auc']:.4f}")
        
        self.feature_names = feature_cols
        return feature_cols
    
    def optimize_threshold_simple(self, val_pairs):
        """Simple threshold optimization on validation pairs."""
        print("\n" + "="*80)
        print("OPTIMIZING THRESHOLD")
        print("="*80)
        
        # Get predictions on validation set
        feature_cols = [col for col in val_pairs.columns 
                       if col not in ['s1_entity_id', 'cand_entity_id', 'label']]
        X_val = val_pairs[feature_cols]
        y_val = val_pairs['label']
        
        predictions = self.model.predict(X_val)
        
        # Test thresholds
        thresholds = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.97, 0.99]
        best_threshold = 0.5
        best_f05 = 0.0
        
        for threshold in thresholds:
            y_pred = (predictions >= threshold).astype(int)
            
            tp = ((y_pred == 1) & (y_val == 1)).sum()
            fp = ((y_pred == 1) & (y_val == 0)).sum()
            fn = ((y_pred == 0) & (y_val == 1)).sum()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            beta = 0.5
            f05 = (1 + beta**2) * precision * recall / (beta**2 * precision + recall) if (precision + recall) > 0 else 0.0
            
            print(f"  Threshold {threshold:.2f}: P={precision:.3f}, R={recall:.3f}, F0.5={f05:.4f}")
            
            if f05 > best_f05:
                best_f05 = f05
                best_threshold = threshold
        
        print(f"\n  Best threshold: {best_threshold:.2f}")
        print(f"  Best F0.5: {best_f05:.4f}")
        
        self.threshold = best_threshold
        self.stats['best_validation_f05'] = best_f05
        
        return best_threshold
    
    def save_model(self, output_path):
        """Save trained model."""
        print("\n" + "="*80)
        print("SAVING MODEL")
        print("="*80)
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': self.model,
            'threshold': self.threshold,
            'feature_names': self.feature_names,
            'stats': self.stats
        }
        
        with open(output_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"  Model saved to {output_path}")
        print(f"  File size: {output_path.stat().st_size / 1e6:.2f} MB")
    
    def run_full_pipeline(self, rebuild_blocker=False, sample_size=None):
        """Run complete training pipeline."""
        print("\n" + "="*80)
        print("DISK-BACKED LIGHTGBM TRAINING PIPELINE")
        print("="*80)
        
        # Load data
        s1_df, s2_df, s3_df, gt_df = self.load_data()
        
        # Build/load blocker
        blocker = self.build_or_load_blocker(s2_df, s3_df, rebuild=rebuild_blocker, sample_size=sample_size)
        
        # Generate candidates
        candidates_map = self.generate_candidates_disk(s1_df, blocker, sample_size=sample_size)
        
        # Evaluate recall
        recall_stats = self.evaluate_recall(s1_df, gt_df, candidates_map)
        self.stats['candidate_recall'] = recall_stats
        
        # Generate pairs
        pairs_df = self.generate_training_pairs_streaming(
            s1_df, s2_df, s3_df, gt_df, candidates_map, hard_neg_ratio=3.0
        )
        
        # Entity-aware split
        train_pairs, val_pairs, train_s1_ids, val_s1_ids = self.entity_aware_split(
            s1_df, pairs_df, test_size=0.2
        )
        
        # Train model
        feature_cols = self.train_lightgbm(train_pairs, val_pairs)
        
        # Optimize threshold
        self.optimize_threshold_simple(val_pairs)
        
        # Save model
        model_path = self.base_dir / 'code' / 'business_entity_resolution' / 'lightgbm_model.pkl'
        self.save_model(model_path)
        
        print("\n" + "="*80)
        print("TRAINING PIPELINE COMPLETE")
        print("="*80)
        print(f"\nFinal threshold: {self.threshold:.2f}")
        print(f"Validation F0.5: {self.stats['best_validation_f05']:.4f}")
        print(f"Candidate Recall: {recall_stats['pair_recall']*100:.2f}%")
        
        return self


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Disk-Backed LightGBM Training Pipeline')
    parser.add_argument('--base', type=Path, required=True, help='Base directory')
    parser.add_argument('--rebuild-blocker', action='store_true', 
                       help='Rebuild blocker index')
    parser.add_argument('--sample-size', type=int, default=None,
                       help='Sample size for faster iteration')
    args = parser.parse_args()
    
    pipeline = DiskBackedTrainingPipeline(args.base)
    pipeline.run_full_pipeline(rebuild_blocker=args.rebuild_blocker, sample_size=args.sample_size)
