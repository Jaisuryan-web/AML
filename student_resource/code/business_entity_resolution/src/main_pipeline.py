#!/usr/bin/env python3
"""
Complete Entity Resolution Pipeline
Orchestrates all phases from data loading to final submission
"""

import pandas as pd
import numpy as np
import pickle
import json
import csv
import gc
import os
from pathlib import Path
from collections import defaultdict
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from features import PairFeatureExtractor
from normalizer import normalizer
from ollama_scorer import OllamaPairScorer


class EntityResolutionPipeline:
    """
    Complete pipeline for business entity resolution using CompactMultiPassBlocker.
    """
    
    def __init__(self, base_dir: str, blocker_index_path: Path = None, checkpoint_dir: Path = None):
        self.base_dir = Path(base_dir)
        self.blocker = None
        self.blocker_index_path = blocker_index_path or self.base_dir / 'code' / 'business_entity_resolution' / 'blocker_index.pkl'
        self.checkpoint_dir = checkpoint_dir or self.base_dir / 'code' / 'business_entity_resolution' / 'checkpoints'
        self.feature_extractor = PairFeatureExtractor()
        self.model = None
        self.threshold = 0.5
        self.scorer = None
        self.stats = {}
        
    def load_data(self, mode='train'):
        """Load training or test data."""
        print(f"\nLoading {mode} data...")
        
        data_dir = self.base_dir / 'dataset' / mode
        
        s1_df = pd.read_csv(data_dir / f'{mode}_source1.tsv', sep='\t')
        s2_df = pd.read_csv(data_dir / f'{mode}_source2.tsv', sep='\t')
        s3_df = pd.read_csv(data_dir / f'{mode}_source3.tsv', sep='\t')
        
        print(f"  Source-1: {len(s1_df):,} records")
        print(f"  Source-2: {len(s2_df):,} records")
        print(f"  Source-3: {len(s3_df):,} records")
        
        if mode == 'train':
            gt_df = pd.read_csv(data_dir / 'train_ground_truth.tsv', sep='\t')
            print(f"  Ground truth: {len(gt_df):,} records")
            return s1_df, s2_df, s3_df, gt_df
        
        return s1_df, s2_df, s3_df
    
    def train(self):
        """Persist zero-shot Ollama settings; no model fine-tuning is performed."""
        print("="*80)
        print("ZERO-SHOT LLAMA SCORER SETUP")
        print("="*80)

        self.scorer = OllamaPairScorer.from_config({})
        self.threshold = self.scorer.threshold
        self.stats = {
            "scoring_method": "ollama_zero_shot",
            "model": self.scorer.model,
            "threshold": self.threshold,
        }

        config_path = (
            self.base_dir
            / "code"
            / "business_entity_resolution"
            / "ollama_config.json"
        )
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as config_file:
            json.dump(self.scorer.to_config(), config_file, indent=2)

        print(f"Model: {self.scorer.model}")
        print(f"Match threshold: {self.threshold:.2f}")
        print(f"Scorer settings saved to {config_path}")
        print("No Llama fine-tuning or LightGBM training was performed.")
        return self

    def _train_lightgbm_legacy(self, sample_size=None, rebuild_index=False):
        """
        Legacy LightGBM training path retained for comparison; the CLI does not use it.

        Complete training pipeline:
        - Load data
        - Build blocking indexes
        - Generate candidates
        - Extract features
        - Train model
        - Optimize threshold
        """
        import lightgbm as lgb
        from sklearn.model_selection import train_test_split

        print("="*80)
        print("TRAINING PIPELINE")
        print("="*80)
        
        # Load data
        s1_df, s2_df, s3_df, gt_df = self.load_data('train')
        
        # Use sample for faster iteration if specified
        if sample_size and sample_size < len(s1_df):
            print(f"\nUsing sample of {sample_size:,} S1 records for training...")
            s1_df = s1_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
            # Filter ground truth to match
            gt_df = gt_df[gt_df['source1_entity_id'].isin(s1_df['entity_id'])].reset_index(drop=True)
        
        # Build or load blocking indexes
        if rebuild_index or not self.blocker_index_path.exists():
            print("\nBuilding blocking indexes...")
            self.blocker = CompactMultiPassBlocker(max_bucket_size=5000)
            self.blocker.build_indexes(s2_df, s3_df)
            # Save for future use
            self.blocker.save_index(self.blocker_index_path)
        else:
            print(f"\nLoading blocking indexes from {self.blocker_index_path}...")
            self.blocker = CompactMultiPassBlocker.load_index(self.blocker_index_path)
        
        # Generate candidates using streaming processor
        checkpoint_dir = self.base_dir / 'code' / 'business_entity_resolution' / 'checkpoints_train'
        streaming_blocker = StreamingBlocker(self.blocker, checkpoint_dir)
        candidates_df = streaming_blocker.generate_candidates_streaming(s1_df, chunk_size=10000, resume=False)
        
        # Convert candidates to dict for backward compatibility
        candidates_map = {}
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            candidate_str = row['candidate_entity_ids']
            candidates_map[s1_id] = set(candidate_str.split(',')) if candidate_str else set()
        
        # Evaluate candidate recall
        recall_stats = self._evaluate_recall(s1_df, gt_df, candidates_map)
        self.stats['candidate_recall'] = recall_stats
        
        # Generate training pairs
        print("\nGenerating training pairs...")
        train_pairs = self._generate_training_pairs(s1_df, s2_df, s3_df, gt_df, candidates_map)
        
        print(f"  Positive pairs: {sum(train_pairs['label']):,}")
        print(f"  Negative pairs: {sum(1 - train_pairs['label']):,}")
        print(f"  Total pairs: {len(train_pairs):,}")
        
        # Entity-level split
        print("\nSplitting by Source-1 entity...")
        train_s1_ids, val_s1_ids = train_test_split(
            s1_df['entity_id'].unique(),
            test_size=0.2,
            random_state=42
        )
        
        train_mask = train_pairs['s1_entity_id'].isin(train_s1_ids)
        val_mask = train_pairs['s1_entity_id'].isin(val_s1_ids)
        
        X_train = train_pairs[train_mask].drop(['s1_entity_id', 'cand_entity_id', 'label'], axis=1)
        y_train = train_pairs[train_mask]['label']
        
        X_val = train_pairs[val_mask].drop(['s1_entity_id', 'cand_entity_id', 'label'], axis=1)
        y_val = train_pairs[val_mask]['label']
        
        print(f"  Train pairs: {len(X_train):,}")
        print(f"  Validation pairs: {len(X_val):,}")
        
        # Train LightGBM model
        print("\nTraining LightGBM classifier...")
        
        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
        
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'seed': 42
        }
        
        self.model = lgb.train(
            params,
            train_data,
            num_boost_round=500,
            valid_sets=[train_data, val_data],
            valid_names=['train', 'valid'],
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=50)
            ]
        )
        
        print(f"\nBest iteration: {self.model.best_iteration}")
        print(f"Best score: {self.model.best_score}")
        
        # Optimize threshold on validation set
        print("\nOptimizing decision threshold...")
        val_s1_df = s1_df[s1_df['entity_id'].isin(val_s1_ids)].reset_index(drop=True)
        val_gt_df = gt_df[gt_df['source1_entity_id'].isin(val_s1_ids)].reset_index(drop=True)
        
        self.threshold = self._optimize_threshold(
            val_s1_df, s2_df, s3_df, val_gt_df, candidates_map
        )
        
        # Save model
        model_path = self.base_dir / 'code' / 'business_entity_resolution' / 'model.pkl'
        print(f"\nSaving model to {model_path}...")
        with open(model_path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'threshold': self.threshold,
                'feature_names': list(X_train.columns),
                'stats': self.stats
            }, f)
        
        print("\nTraining complete!")
        return self
    
    def _generate_training_pairs(self, s1_df, s2_df, s3_df, gt_df, candidates_map):
        """Generate training pairs with hard negatives."""
        
        # Parse ground truth
        gt_map = {}
        for _, row in gt_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            if pd.notna(matched) and matched:
                gt_map[s1_id] = set(matched.split(','))
            else:
                gt_map[s1_id] = set()
        
        # Combine candidate sources
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        s1_dict = s1_df.set_index('entity_id').to_dict('index')
        
        pairs = []
        
        print("  Generating pair features...")
        for s1_id in tqdm(s1_df['entity_id'], desc="Generating pairs"):
            true_matches = gt_map.get(s1_id, set())
            candidates = candidates_map.get(s1_id, set())
            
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
                    pairs.append(features)
            
            # Generate hard negative pairs (candidates that are not matches)
            negatives = candidates - true_matches
            # Sample negatives to balance (max 3x positives)
            max_negatives = max(len(true_matches) * 3, 10)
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
                    pairs.append(features)
        
        return pd.DataFrame(pairs)
    
    def _evaluate_recall(self, s1_df, gt_df, candidates_map):
        """Evaluate candidate recall against ground truth."""
        total_true_matches = 0
        recovered_true_matches = 0
        
        for _, gt_row in gt_df.iterrows():
            s1_id = gt_row['source1_entity_id']
            matched = gt_row['matched_entity_ids']
            if pd.notna(matched) and matched:
                true_matches = set(matched.split(','))
                total_true_matches += len(true_matches)
                
                candidates = candidates_map.get(s1_id, set())
                recovered = len(true_matches & candidates)
                recovered_true_matches += recovered
        
        recall = recovered_true_matches / total_true_matches if total_true_matches > 0 else 0.0
        print(f"\n  Candidate Recall: {recall*100:.2f}% ({recovered_true_matches}/{total_true_matches})")
        
        return {
            'total_matches': total_true_matches,
            'recovered_matches': recovered_true_matches,
            'recall': recall
        }
    
    def _optimize_threshold(self, val_s1_df, s2_df, s3_df, val_gt_df, candidates_map):
        """Optimize decision threshold for macro F0.5."""
        
        # Parse ground truth
        gt_map = {}
        for _, row in val_gt_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            if pd.notna(matched) and matched:
                gt_map[s1_id] = set(matched.split(','))
            else:
                gt_map[s1_id] = set()
        
        # Combine candidate sources
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        s1_dict = val_s1_df.set_index('entity_id').to_dict('index')
        
        # Score all validation pairs
        print("  Scoring validation pairs...")
        scores_map = defaultdict(dict)  # s1_id -> {cand_id: score}
        
        for s1_id in tqdm(val_s1_df['entity_id'], desc="Scoring"):
            candidates = candidates_map.get(s1_id, set())
            if not candidates:
                continue
            
            s1_row = pd.Series(s1_dict[s1_id])
            s1_row['entity_id'] = s1_id
            
            for cand_id in candidates:
                if cand_id in s2_s3_dict:
                    cand_row = pd.Series(s2_s3_dict[cand_id])
                    cand_row['entity_id'] = cand_id
                    features = self.feature_extractor.extract_features(s1_row, cand_row)
                    
                    # Create feature vector
                    feature_vector = pd.DataFrame([features])
                    score = self.model.predict(feature_vector)[0]
                    scores_map[s1_id][cand_id] = score
        
        # Try different thresholds
        print("  Testing thresholds...")
        thresholds = np.arange(0.3, 0.95, 0.05)
        best_threshold = 0.5
        best_f05 = 0.0
        
        for threshold in thresholds:
            f05 = self._calculate_macro_f05(val_s1_df, gt_map, scores_map, threshold)
            print(f"    Threshold {threshold:.2f}: Macro F0.5 = {f05:.4f}")
            
            if f05 > best_f05:
                best_f05 = f05
                best_threshold = threshold
        
        print(f"\n  Best threshold: {best_threshold:.2f} (Macro F0.5 = {best_f05:.4f})")
        self.stats['best_validation_f05'] = best_f05
        
        return best_threshold
    
    def _calculate_macro_f05(self, s1_df, gt_map, scores_map, threshold):
        """Calculate macro F0.5 score."""
        f05_scores = []
        
        for s1_id in s1_df['entity_id']:
            true_matches = gt_map.get(s1_id, set())
            scores = scores_map.get(s1_id, {})
            
            # Predict matches based on threshold
            predicted_matches = {cand_id for cand_id, score in scores.items() if score >= threshold}
            
            # Calculate F0.5 for this entity
            if len(predicted_matches) == 0 and len(true_matches) == 0:
                f05 = 1.0  # Perfect: both empty
            elif len(predicted_matches) == 0 and len(true_matches) > 0:
                f05 = 0.0  # False negative
            elif len(predicted_matches) > 0 and len(true_matches) == 0:
                f05 = 0.0  # False positive on singleton
            else:
                tp = len(predicted_matches & true_matches)
                fp = len(predicted_matches - true_matches)
                fn = len(true_matches - predicted_matches)
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                
                if precision + recall > 0:
                    beta = 0.5
                    f05 = (1 + beta**2) * precision * recall / (beta**2 * precision + recall)
                else:
                    f05 = 0.0
            
            f05_scores.append(f05)
        
        return np.mean(f05_scores)
    
    def predict_test(
        self,
        sample_size=None,
        rebuild_index=False,
        resume=True,
        chunk_size=20000,
        batch_size=4,
    ):
        """
        Complete test inference pipeline using CompactMultiPassBlocker and StreamingBlocker.
        
        Args:
            sample_size: Limit number of S1 records to process (None = all)
            rebuild_index: Force rebuild of blocker index even if it exists
            resume: Resume from last checkpoint if available
            chunk_size: Number of S1 records per checkpoint
            batch_size: Ollama batch size for scoring
        """
        print("="*80)
        print("TEST INFERENCE")
        print("="*80)
        
        # Load Ollama scorer configuration
        config_path = (
            self.base_dir
            / "code"
            / "business_entity_resolution"
            / "ollama_config.json"
        )
        scorer_config = {}
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as config_file:
                scorer_config = json.load(config_file)
        self.scorer = OllamaPairScorer.from_config(scorer_config)
        self.threshold = self.scorer.threshold
        self.scorer.check_model_available()
        
        # Load test data
        s1_df, s2_df, s3_df = self.load_data('test')
        
        # Use sample if specified
        if sample_size and sample_size < len(s1_df):
            print(f"\nUsing sample of {sample_size:,} S1 records for testing...")
            s1_df = s1_df.head(sample_size).reset_index(drop=True)
        
        # Build or load blocker index
        if rebuild_index or not self.blocker_index_path.exists():
            print("\nBuilding blocking indexes for test S2+S3...")
            self.blocker = CompactMultiPassBlocker(max_bucket_size=5000)
            self.blocker.build_indexes(s2_df, s3_df)
            # Save for future use
            self.blocker.save_index(self.blocker_index_path)
        else:
            print(f"\nLoading blocking indexes from {self.blocker_index_path}...")
            self.blocker = CompactMultiPassBlocker.load_index(self.blocker_index_path)
        
        # Generate candidates using streaming processor with checkpointing
        streaming_blocker = StreamingBlocker(self.blocker, self.checkpoint_dir)
        candidates_df = streaming_blocker.generate_candidates_streaming(
            s1_df, 
            chunk_size=chunk_size, 
            resume=resume
        )
        
        # Convert to dict for scoring
        print("\nConverting candidates to dictionary format...")
        candidates_map = {}
        s2_s3_df = pd.concat([s2_df, s3_df], ignore_index=True)
        s2_s3_dict = s2_s3_df.set_index('entity_id').to_dict('index')
        
        for _, row in candidates_df.iterrows():
            s1_id = row['source1_entity_id']
            candidate_str = row['candidate_entity_ids']
            candidates_map[s1_id] = candidate_str.split(',') if candidate_str else []
        
        # Score all candidates using Ollama
        print(f"\nScoring candidates with Ollama model {self.scorer.model}...")
        print(f"  Threshold: {self.threshold:.2f}")
        print(f"  Batch size: {batch_size}")
        
        predictions_map = {}
        s1_dict = s1_df.set_index('entity_id').to_dict('index')
        
        total_candidates = sum(len(cands) for cands in candidates_map.values())
        processed = 0
        
        for s1_id in tqdm(s1_df['entity_id'], desc="Scoring pairs"):
            candidate_ids = candidates_map.get(s1_id, [])
            
            if not candidate_ids:
                predictions_map[s1_id] = []
                continue
            
            # Prepare S1 and candidate rows for scoring
            s1_row = s1_dict[s1_id]
            s1_row['entity_id'] = s1_id
            
            candidate_rows = []
            valid_candidate_ids = []
            for cand_id in candidate_ids:
                if cand_id in s2_s3_dict:
                    cand_data = s2_s3_dict[cand_id].copy()
                    cand_data['entity_id'] = cand_id
                    candidate_rows.append(cand_data)
                    valid_candidate_ids.append(cand_id)
            
            # Score using Ollama
            if candidate_rows:
                scores = self.scorer.score_pairs(s1_row, candidate_rows, batch_size=batch_size)
                matches = [
                    cand_id 
                    for cand_id, score in zip(valid_candidate_ids, scores)
                    if score >= self.threshold
                ]
                predictions_map[s1_id] = matches
                processed += len(candidate_rows)
            else:
                predictions_map[s1_id] = []
        
        print(f"\n✓ Scored {processed:,} candidate pairs")
        
        # Write output files
        self._write_submission_files(s1_df, predictions_map, candidates_map)
        
        print("\nTest inference complete!")
        
        output_dir = self.base_dir / 'output'
        matching_path = output_dir / 'matching_results.tsv'
        candidate_path = output_dir / 'candidate_pairs.tsv'
        
        return matching_path, candidate_path
    
    def _write_submission_files(self, s1_df, predictions_map, candidates_map):
        """Write matching_results.tsv and candidate_pairs.tsv."""
        
        output_dir = self.base_dir / 'output'
        output_dir.mkdir(exist_ok=True)
        
        # matching_results.tsv
        print("\nWriting matching_results.tsv...")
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
        print(f"  Wrote {len(matching_df):,} rows to {matching_path}")
        
        # candidate_pairs.tsv
        print("\nWriting candidate_pairs.tsv...")
        candidate_results = []
        for s1_id in s1_df['entity_id']:
            # candidates_map contains lists, not sets
            candidates = candidates_map.get(s1_id, [])
            candidate_ids = ','.join(candidates) if candidates else ''
            candidate_results.append({
                'source1_entity_id': s1_id,
                'candidate_entity_ids': candidate_ids
            })
        
        candidate_df = pd.DataFrame(candidate_results)
        candidate_path = output_dir / 'candidate_pairs.tsv'
        candidate_df.to_csv(candidate_path, sep='\t', index=False)
        print(f"  Wrote {len(candidate_df):,} rows to {candidate_path}")
        
        # Statistics
        total_matches = sum(len(matches) for matches in predictions_map.values())
        total_candidates = sum(len(cands) for cands in candidates_map.values())
        singletons = sum(1 for matches in predictions_map.values() if len(matches) == 0)
        
        print(f"\nSubmission statistics:")
        print(f"  Total S1 entities: {len(s1_df):,}")
        print(f"  Predicted singletons: {singletons:,} ({singletons/len(s1_df)*100:.2f}%)")
        print(f"  Predicted with matches: {len(s1_df) - singletons:,}")
        print(f"  Total predicted matches: {total_matches:,}")
        print(f"  Total candidate pairs: {total_candidates:,}")
        print(f"  Avg matches/S1: {total_matches/len(s1_df):.2f}")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Entity Resolution Pipeline')
    parser.add_argument('--mode', choices=['train', 'predict', 'full'], default='full',
                       help='Run mode: train, predict, or full pipeline')
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Limit number of Source-1 rows to process (for testing/benchmarking)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Candidate pairs per Ollama request",
    )
    parser.add_argument(
        "--blocker-index",
        type=Path,
        default=None,
        help="Path to blocker index file (default: code/business_entity_resolution/blocker_index.pkl)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for checkpoint files (default: code/business_entity_resolution/checkpoints)",
    )
    parser.add_argument(
        "--resume",
        action='store_true',
        default=True,
        help="Resume from last checkpoint if available (default: True)",
    )
    parser.add_argument(
        "--no-resume",
        action='store_false',
        dest='resume',
        help="Start from beginning, ignore existing checkpoints",
    )
    parser.add_argument(
        "--rebuild-index",
        action='store_true',
        default=False,
        help="Force rebuild of blocker index even if it exists",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=20000,
        help="Number of S1 records per checkpoint (default: 20000)",
    )
    args = parser.parse_args()
    
    # Base directory
    base_dir = Path(__file__).parent.parent.parent.parent
    
    pipeline = EntityResolutionPipeline(
        base_dir,
        blocker_index_path=args.blocker_index,
        checkpoint_dir=args.checkpoint_dir
    )
    
    if args.mode in ['train', 'full']:
        pipeline.train()
    
    if args.mode in ['predict', 'full']:
        pipeline.predict_test(
            sample_size=args.sample_size,
            rebuild_index=args.rebuild_index,
            resume=args.resume,
            chunk_size=args.chunk_size,
            batch_size=args.batch_size,
        )
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
