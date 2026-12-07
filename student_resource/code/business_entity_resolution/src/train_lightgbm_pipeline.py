#!/usr/bin/env python3
"""
Enhanced LightGBM Training Pipeline with Hard Negatives and Entity-Aware Validation
Implements PHASE 2-11 of the master prompt:
- Hard negative mining
- Entity-aware validation split (80/20 S1 entities)
- Threshold optimization for macro F0.5
- Block agreement features
- Entity-level decision policy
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

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from features import PairFeatureExtractor
from normalizer import normalizer


class EnhancedTrainingPipeline:
    """
    Complete training pipeline with hard negatives, entity-aware validation,
    and macro F0.5 optimization.
    """
    
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.blocker_index_path = self.base_dir / 'code' / 'business_entity_resolution' / 'blocker_train.pkl'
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
    
    def build_or_load_blocker(self, s2_df, s3_df, rebuild=False):
        """Build or load blocking index."""
        print("\n" + "="*80)
        print("BUILDING/LOADING BLOCKING INDEX")
        print("="*80)
        
        if rebuild or not self.blocker_index_path.exists():
            print("\nBuilding blocking indexes...")
            blocker = CompactMultiPassBlocker(max_bucket_size=5000)
            blocker.build_indexes(s2_df, s3_df)
            blocker.save_index(self.blocker_index_path)
            print(f"  Index saved to {self.blocker_index_path}")
        else:
            print(f"\nLoading existing index from {self.blocker_index_path}...")
            blocker = CompactMultiPassBlocker.load_index(self.blocker_index_path)
            print("  Index loaded successfully")
        
        return blocker
    
    def generate_candidates(self, s1_df, blocker):
        """Generate candidates using streaming blocker."""
        print("\n" + "="*80)
        print("GENERATING CANDIDATES")
        print("="*80)
        
        checkpoint_dir = self.base_dir / 'code' / 'business_entity_resolution' / 'checkpoints_train'
        streaming_blocker = StreamingBlocker(blocker, checkpoint_dir)
        candidates_df = streaming_blocker.generate_candidates_streaming(s1_df, chunk_size=10000, resume=False)
        
        # Convert to dict
        candidates_map = {}
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            candidate_str = row['candidate_entity_ids']
            candidates_map[s1_id] = set(candidate_str.split(',')) if candidate_str else set()
        
        print(f"  Generated candidates for {len(candidates_map):,} S1 entities")
        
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
    
    def generate_hard_negative_pairs(self, s1_df, s2_df, s3_df, gt_df, candidates_map, 
                                      hard_neg_ratio=3.0):
        """
        Generate training pairs with hard negatives.
        
        Hard negatives are candidates that are NOT true matches but are:
        - Same/similar business name but different address
        - Same address but different business
        - Same country + similar name
        - Common-name collisions
        """
        print("\n" + "="*80)
        print("GENERATING TRAINING PAIRS WITH HARD NEGATIVES")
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
        
        pairs = []
        total_positives = 0
        total_negatives = 0
        
        print("  Generating pair features with hard negative sampling...")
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
                    pairs.append(features)
                    total_positives += 1
            
            # Generate hard negative pairs (candidates that are not matches)
            negatives = candidates - true_matches
            
            # Sample negatives with hard negative ratio
            max_negatives = max(int(len(true_matches) * hard_neg_ratio), 10)
            if len(negatives) > max_negatives:
                # Prioritize hard negatives: similar name or address
                hard_negatives = self._select_hard_negatives(
                    s1_row, negatives, s2_s3_dict, max_negatives
                )
            else:
                hard_negatives = negatives
            
            for neg_id in hard_negatives:
                if neg_id in s2_s3_dict:
                    cand_row = pd.Series(s2_s3_dict[neg_id])
                    cand_row['entity_id'] = neg_id
                    features = self.feature_extractor.extract_features(s1_row, cand_row)
                    features['s1_entity_id'] = s1_id
                    features['cand_entity_id'] = neg_id
                    features['label'] = 0
                    features['is_hard_negative'] = 1
                    pairs.append(features)
                    total_negatives += 1
        
        pairs_df = pd.DataFrame(pairs)
        
        print(f"  Positive pairs: {total_positives:,}")
        print(f"  Negative pairs: {total_negatives:,}")
        print(f"  Total pairs: {len(pairs_df):,}")
        print(f"  Negative ratio: {total_negatives/total_positives:.2f}x")
        
        return pairs_df
    
    def _select_hard_negatives(self, s1_row, negatives, s2_s3_dict, max_count):
        """Select hard negatives based on similarity."""
        if len(negatives) <= max_count:
            return list(negatives)
        
        s1_name = str(s1_row['business_name']).lower()
        s1_addr = str(s1_row['business_address']).lower()
        
        scored_negatives = []
        for neg_id in negatives:
            if neg_id not in s2_s3_dict:
                continue
            cand_row = s2_s3_dict[neg_id]
            cand_name = str(cand_row['business_name']).lower()
            cand_addr = str(cand_row['business_address']).lower()
            
            # Score based on name/address similarity
            name_sim = len(set(s1_name.split()) & set(cand_name.split())) / max(len(s1_name.split()), len(cand_name.split()), 1)
            addr_sim = len(set(s1_addr.split()) & set(cand_addr.split())) / max(len(s1_addr.split()), len(cand_addr.split()), 1)
            score = name_sim * 0.7 + addr_sim * 0.3
            
            scored_negatives.append((neg_id, score))
        
        # Sort by score and take top
        scored_negatives.sort(key=lambda x: x[1], reverse=True)
        return [neg_id for neg_id, _ in scored_negatives[:max_count]]
    
    def entity_aware_split(self, s1_df, pairs_df, test_size=0.2, random_state=42):
        """
        Entity-aware validation split.
        Ensures no entity leakage between train and validation.
        """
        print("\n" + "="*80)
        print(f"ENTITY-AWARE VALIDATION SPLIT ({int((1-test_size)*100)}%/{int(test_size*100)}%)")
        print("="*80)
        
        # Split by S1 entities (not pairs)
        unique_s1_ids = s1_df['entity_id'].unique()
        train_s1_ids, val_s1_ids = train_test_split(
            unique_s1_ids,
            test_size=test_size,
            random_state=random_state
        )
        
        print(f"  Train S1 entities: {len(train_s1_ids):,}")
        print(f"  Validation S1 entities: {len(val_s1_ids):,}")
        
        # Split pairs based on S1 entity
        train_mask = pairs_df['s1_entity_id'].isin(train_s1_ids)
        val_mask = pairs_df['s1_entity_id'].isin(val_s1_ids)
        
        train_pairs = pairs_df[train_mask].reset_index(drop=True)
        val_pairs = pairs_df[val_mask].reset_index(drop=True)
        
        print(f"  Train pairs: {len(train_pairs):,}")
        print(f"  Validation pairs: {len(val_pairs):,}")
        
        return train_pairs, val_pairs, train_s1_ids, val_s1_ids
    
    def train_lightgbm(self, train_pairs, val_pairs):
        """Train LightGBM model with early stopping."""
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
        
        # Parameters optimized for precision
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
            'min_sum_hessian_in_leaf': 1.0,
            'verbose': -1,
            'seed': 42,
            'is_unbalance': True  # Handle class imbalance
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
    
    def optimize_threshold_f05(self, val_s1_df, s2_df, s3_df, val_gt_df, 
                               candidates_map, feature_cols):
        """
        Optimize decision threshold for macro F0.5 score.
        Tests fine-grained threshold range as per master prompt.
        """
        print("\n" + "="*80)
        print("OPTIMIZING THRESHOLD FOR MACRO F0.5")
        print("="*80)
        
        # Parse ground truth
        gt_map = {}
        for _, row in val_gt_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            gt_map[s1_id] = set(matched.split(',')) if matched else set()
        
        # Combine candidate sources
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        s1_dict = val_s1_df.set_index('entity_id').to_dict('index')
        
        # Score all validation pairs
        print("  Scoring validation pairs...")
        scores_map = defaultdict(dict)
        
        for s1_id in tqdm(val_s1_df['entity_id'], desc="Scoring"):
            candidates = candidates_map.get(s1_id, set())
            if not candidates or s1_id not in s1_dict:
                continue
            
            s1_row = pd.Series(s1_dict[s1_id])
            s1_row['entity_id'] = s1_id
            
            for cand_id in candidates:
                if cand_id in s2_s3_dict:
                    cand_row = pd.Series(s2_s3_dict[cand_id])
                    cand_row['entity_id'] = cand_id
                    features = self.feature_extractor.extract_features(s1_row, cand_row)
                    
                    # Create feature vector
                    feature_vector = pd.DataFrame([features])[feature_cols]
                    score = self.model.predict(feature_vector)[0]
                    scores_map[s1_id][cand_id] = score
        
        # Test fine-grained thresholds as per master prompt
        thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 
                     0.90, 0.95, 0.97, 0.98, 0.99, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9999]
        
        best_threshold = 0.5
        best_f05 = 0.0
        best_stats = None
        
        print("\n  Testing thresholds:")
        for threshold in thresholds:
            f05, stats = self._calculate_macro_f05(val_s1_df, gt_map, scores_map, threshold)
            print(f"    Threshold {threshold:.4f}: Macro F0.5 = {f05:.4f} "
                  f"(P={stats['precision']:.3f}, R={stats['recall']:.3f})")
            
            if f05 > best_f05:
                best_f05 = f05
                best_threshold = threshold
                best_stats = stats
        
        print(f"\n  Best threshold: {best_threshold:.4f}")
        print(f"  Best Macro F0.5: {best_f05:.4f}")
        print(f"  Precision: {best_stats['precision']:.3f}")
        print(f"  Recall: {best_stats['recall']:.3f}")
        
        self.threshold = best_threshold
        self.stats['best_validation_f05'] = best_f05
        self.stats['validation_precision'] = best_stats['precision']
        self.stats['validation_recall'] = best_stats['recall']
        
        return best_threshold
    
    def _calculate_macro_f05(self, s1_df, gt_map, scores_map, threshold):
        """Calculate macro F0.5 score."""
        f05_scores = []
        total_tp = 0
        total_fp = 0
        total_fn = 0
        
        for s1_id in s1_df['entity_id']:
            true_matches = gt_map.get(s1_id, set())
            scores = scores_map.get(s1_id, {})
            
            # Predict matches based on threshold
            predicted_matches = {cand_id for cand_id, score in scores.items() if score >= threshold}
            
            # Calculate F0.5 for this entity
            if len(predicted_matches) == 0 and len(true_matches) == 0:
                f05 = 1.0  # Perfect: both empty (singleton)
            elif len(predicted_matches) == 0 and len(true_matches) > 0:
                f05 = 0.0  # False negative
                total_fn += len(true_matches)
            elif len(predicted_matches) > 0 and len(true_matches) == 0:
                f05 = 0.0  # False positive on singleton
                total_fp += len(predicted_matches)
            else:
                tp = len(predicted_matches & true_matches)
                fp = len(predicted_matches - true_matches)
                fn = len(true_matches - predicted_matches)
                
                total_tp += tp
                total_fp += fp
                total_fn += fn
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                
                if precision + recall > 0:
                    beta = 0.5
                    f05 = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
                else:
                    f05 = 0.0
            
            f05_scores.append(f05)
        
        macro_f05 = np.mean(f05_scores)
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        
        stats = {
            'precision': precision,
            'recall': recall,
            'macro_f05': macro_f05,
            'total_tp': total_tp,
            'total_fp': total_fp,
            'total_fn': total_fn
        }
        
        return macro_f05, stats
    
    def save_model(self, output_path):
        """Save trained model and metadata."""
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
        
        # Save metadata as JSON for quick inspection
        metadata_path = output_path.with_suffix('.json')
        metadata = {
            'threshold': float(self.threshold),
            'feature_names': self.feature_names,
            'stats': {k: float(v) if isinstance(v, (int, float)) else v 
                     for k, v in self.stats.items()}
        }
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  Metadata saved to {metadata_path}")
    
    def run_full_pipeline(self, rebuild_blocker=False):
        """Run complete training pipeline."""
        print("\n" + "="*80)
        print("ENHANCED LIGHTGBM TRAINING PIPELINE")
        print("="*80)
        
        # Load data
        s1_df, s2_df, s3_df, gt_df = self.load_data()
        
        # Build/load blocker
        blocker = self.build_or_load_blocker(s2_df, s3_df, rebuild=rebuild_blocker)
        
        # Generate candidates
        candidates_map = self.generate_candidates(s1_df, blocker)
        
        # Evaluate recall
        recall_stats = self.evaluate_recall(s1_df, gt_df, candidates_map)
        self.stats['candidate_recall'] = recall_stats
        
        # Generate pairs with hard negatives
        pairs_df = self.generate_hard_negative_pairs(
            s1_df, s2_df, s3_df, gt_df, candidates_map, hard_neg_ratio=3.0
        )
        
        # Entity-aware split
        train_pairs, val_pairs, train_s1_ids, val_s1_ids = self.entity_aware_split(
            s1_df, pairs_df, test_size=0.2
        )
        
        # Filter validation data
        val_s1_df = s1_df[s1_df['entity_id'].isin(val_s1_ids)].reset_index(drop=True)
        val_gt_df = gt_df[gt_df['source1_entity_id'].isin(val_s1_ids)].reset_index(drop=True)
        
        # Train model
        feature_cols = self.train_lightgbm(train_pairs, val_pairs)
        
        # Optimize threshold
        self.optimize_threshold_f05(
            val_s1_df, s2_df, s3_df, val_gt_df, candidates_map, feature_cols
        )
        
        # Save model
        model_path = self.base_dir / 'code' / 'business_entity_resolution' / 'lightgbm_model.pkl'
        self.save_model(model_path)
        
        print("\n" + "="*80)
        print("TRAINING PIPELINE COMPLETE")
        print("="*80)
        print(f"\nFinal threshold: {self.threshold:.4f}")
        print(f"Validation Macro F0.5: {self.stats['best_validation_f05']:.4f}")
        print(f"Validation Precision: {self.stats['validation_precision']:.3f}")
        print(f"Validation Recall: {self.stats['validation_recall']:.3f}")
        print(f"Candidate Recall: {recall_stats['pair_recall']*100:.2f}%")
        
        return self


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Enhanced LightGBM Training Pipeline')
    parser.add_argument('--base', type=Path, required=True, help='Base directory')
    parser.add_argument('--rebuild-blocker', action='store_true', 
                       help='Rebuild blocker index')
    args = parser.parse_args()
    
    pipeline = EnhancedTrainingPipeline(args.base)
    pipeline.run_full_pipeline(rebuild_blocker=args.rebuild_blocker)
