#!/usr/bin/env python3
"""
Memory-efficient, optimized blocking with fast normalization.
Normalizes records once, caches views, streams candidates to disk.
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, Set, List, Optional
from tqdm import tqdm
import time
import pickle
import json
from pathlib import Path

from fast_normalizer import fast_normalizer


class CompactPostingListsV2:
    """
    Stores posting lists using sorted numpy arrays.
    Efficient memory usage with integer record IDs.
    """
    
    def __init__(self, max_posting_list_size: int = 100000):
        self.max_posting_list_size = max_posting_list_size
        self.posting_lists = {}  # key -> sorted numpy array of record IDs
        self.key_frequencies = {}  # Track frequency of each key
        
    def add_posting(self, key: str, record_id: int):
        """Add a record ID to a posting list."""
        if key not in self.posting_lists:
            self.posting_lists[key] = []
            self.key_frequencies[key] = 0
        self.posting_lists[key].append(record_id)
        self.key_frequencies[key] += 1
    
    def finalize(self):
        """Convert lists to sorted numpy arrays."""
        for key in self.posting_lists:
            arr = np.array(self.posting_lists[key], dtype=np.uint32)
            arr = np.unique(arr)  # Remove duplicates and sort
            self.posting_lists[key] = arr
    
    def get_posting(self, key: str) -> Optional[np.ndarray]:
        """Get posting array for a key, or None if not found."""
        return self.posting_lists.get(key)
    
    def get_frequency(self, key: str) -> int:
        """Get frequency of a key."""
        return self.key_frequencies.get(key, 0)
    
    def get_large_posting_keys(self, threshold: int) -> List[str]:
        """Get keys with posting lists larger than threshold."""
        return [k for k, freq in self.key_frequencies.items() if freq > threshold]


class OptimizedBlockerV2:
    """
    Optimized blocking with fast normalization and checkpointing.
    """
    
    def __init__(self, max_bucket_size: int = 5000, chunk_size: int = 5000):
        self.max_bucket_size = max_bucket_size
        self.chunk_size = chunk_size
        self.indexes = {}  # name -> CompactPostingListsV2
        self.stats = {}
        self.id_map = {}  # entity_id (string) -> integer ID
        self.reverse_id_map = {}  # integer ID -> entity_id
        
    def build_indexes_fast(self, s2_df: pd.DataFrame, s3_df: pd.DataFrame, checkpoint_dir: Optional[Path] = None):
        """
        Build indexes with optimized normalization (normalize once per record).
        """
        print("\nBuilding compact blocking indexes (optimized)...")
        start = time.time()
        
        # Combine S2 and S3
        candidates_df = pd.concat([s2_df, s3_df], ignore_index=True)
        print(f"Total candidate records: {len(candidates_df):,}")
        
        # Build ID mapping
        for i, entity_id in enumerate(candidates_df['entity_id'].unique()):
            self.id_map[entity_id] = i
            self.reverse_id_map[i] = entity_id
        
        # Initialize indexes
        self.indexes = {
            'exact_name': CompactPostingListsV2(self.max_bucket_size),
            'exact_address': CompactPostingListsV2(self.max_bucket_size),
            'name_country': CompactPostingListsV2(self.max_bucket_size),
            'address_country': CompactPostingListsV2(self.max_bucket_size),
            'name_prefix_3': CompactPostingListsV2(self.max_bucket_size),
            'name_suffix_3': CompactPostingListsV2(self.max_bucket_size),
            'addr_prefix_3': CompactPostingListsV2(self.max_bucket_size),
            'rare_name_token': CompactPostingListsV2(self.max_bucket_size),
            'rare_addr_token': CompactPostingListsV2(self.max_bucket_size),
            'name_digits': CompactPostingListsV2(self.max_bucket_size),
            'addr_digits': CompactPostingListsV2(self.max_bucket_size),
            'sorted_name_tokens': CompactPostingListsV2(self.max_bucket_size),
            'country': CompactPostingListsV2(self.max_bucket_size),
        }
        
        # Normalize ALL candidates ONCE using fast batch normalization
        print("Fast batch normalization of all candidates...")
        names = candidates_df['business_name'].tolist()
        addresses = candidates_df['business_address'].tolist()
        countries = candidates_df['country'].tolist()
        
        norm_names = fast_normalizer.normalize_batch(names, show_progress=True)
        norm_addresses = fast_normalizer.normalize_batch(addresses, show_progress=True)
        
        # Build indexes from pre-normalized views
        print("Indexing candidates with pre-normalized views...")
        for idx, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Indexing"):
            entity_id = row['entity_id']
            int_id = self.id_map[entity_id]
            country = countries[idx]
            
            name_views = norm_names[idx]
            addr_views = norm_addresses[idx]
            
            # 1. Exact normalized name
            if name_views['alphanumeric']:
                self.indexes['exact_name'].add_posting(name_views['alphanumeric'], int_id)
            
            # 2. Exact normalized address
            if addr_views['alphanumeric']:
                self.indexes['exact_address'].add_posting(addr_views['alphanumeric'], int_id)
            
            # 3. Name + Country
            if name_views['alphanumeric'] and country:
                key = f"{name_views['alphanumeric']}||{country}"
                self.indexes['name_country'].add_posting(key, int_id)
            
            # 4. Address + Country
            if addr_views['alphanumeric'] and country:
                key = f"{addr_views['alphanumeric']}||{country}"
                self.indexes['address_country'].add_posting(key, int_id)
            
            # 5. Name prefix/suffix
            if name_views['prefix_3']:
                self.indexes['name_prefix_3'].add_posting(name_views['prefix_3'], int_id)
            if name_views['suffix_3']:
                self.indexes['name_suffix_3'].add_posting(name_views['suffix_3'], int_id)
            
            # 6. Address prefix
            if addr_views['prefix_3']:
                self.indexes['addr_prefix_3'].add_posting(addr_views['prefix_3'], int_id)
            
            # 7. Rare name tokens
            for token in name_views['rare_tokens_6']:
                self.indexes['rare_name_token'].add_posting(token, int_id)
            
            # 8. Rare address tokens
            for token in addr_views['rare_tokens_6']:
                self.indexes['rare_addr_token'].add_posting(token, int_id)
            
            # 9. Name/address digits
            if name_views['digits']:
                self.indexes['name_digits'].add_posting(name_views['digits'], int_id)
            if addr_views['digits']:
                self.indexes['addr_digits'].add_posting(addr_views['digits'], int_id)
            
            # 10. Sorted name tokens
            if name_views['sorted_tokens']:
                self.indexes['sorted_name_tokens'].add_posting(name_views['sorted_tokens'], int_id)
            
            # 11. Country index
            if country:
                self.indexes['country'].add_posting(country, int_id)
        
        # Finalize indexes
        print("Finalizing indexes...")
        for idx in self.indexes.values():
            idx.finalize()
        
        elapsed = time.time() - start
        print(f"Indexing completed in {elapsed:.1f}s")
        
        # Report statistics
        print("\nIndex statistics:")
        for name, idx in self.indexes.items():
            num_keys = len(idx.posting_lists)
            large_keys = idx.get_large_posting_keys(self.max_bucket_size)
            print(f"  {name}: {num_keys:,} keys, {len(large_keys):,} keys > {self.max_bucket_size} size")
        
        # Store normalized views for candidate retrieval
        self._norm_names = norm_names
        self._norm_addresses = norm_addresses
        
        return self
    
    def generate_candidates_fast(self, s1_df: pd.DataFrame, checkpoint_dir: Optional[Path] = None) -> Dict[str, Set[str]]:
        """
        Generate candidates with streaming and checkpointing.
        """
        print("\nGenerating candidates with streaming...")
        start = time.time()
        
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Load/resume checkpoint
        candidates_map = {}
        start_idx = 0
        
        if checkpoint_dir:
            checkpoint_file = checkpoint_dir / 'candidates_v2_checkpoint.pkl'
            if checkpoint_file.exists():
                print(f"Loading checkpoint from {checkpoint_file}...")
                with open(checkpoint_file, 'rb') as f:
                    checkpoint_data = pickle.load(f)
                    candidates_map = checkpoint_data.get('candidates', {})
                    start_idx = checkpoint_data.get('last_idx', 0)
                print(f"Resumed from S1 index {start_idx}")
        
        # Normalize S1 records once
        print("Fast normalization of all S1 records...")
        s1_names = s1_df['business_name'].tolist()
        s1_addresses = s1_df['business_address'].tolist()
        s1_countries = s1_df['country'].tolist()
        
        s1_norm_names = fast_normalizer.normalize_batch(s1_names, show_progress=True)
        s1_norm_addresses = fast_normalizer.normalize_batch(s1_addresses, show_progress=True)
        
        # Process in chunks
        num_chunks = (len(s1_df) + self.chunk_size - 1) // self.chunk_size
        candidate_counts = []
        
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * self.chunk_size
            chunk_end = min(chunk_start + self.chunk_size, len(s1_df))
            
            if chunk_end <= start_idx:
                continue
            
            chunk_start = max(chunk_start, start_idx)
            
            print(f"\nProcessing S1 chunk {chunk_idx + 1}/{num_chunks} (rows {chunk_start}-{chunk_end})...")
            
            for s1_idx in range(chunk_start, chunk_end):
                s1_id = s1_df.iloc[s1_idx]['entity_id']
                
                # Use pre-normalized views
                s1_name_views = s1_norm_names[s1_idx]
                s1_addr_views = s1_norm_addresses[s1_idx]
                s1_country = s1_countries[s1_idx]
                
                # Retrieve candidates using integer arrays
                candidates_int = self._retrieve_candidates_integer_fast(
                    s1_name_views, s1_addr_views, s1_country
                )
                
                # Convert to string IDs
                str_candidates = {self.reverse_id_map[int_id] for int_id in candidates_int}
                candidates_map[s1_id] = str_candidates
                candidate_counts.append(len(str_candidates))
            
            # Checkpoint after chunk
            if checkpoint_dir:
                checkpoint_file = checkpoint_dir / 'candidates_v2_checkpoint.pkl'
                with open(checkpoint_file, 'wb') as f:
                    pickle.dump({
                        'candidates': candidates_map,
                        'last_idx': chunk_end
                    }, f)
                print(f"Checkpoint saved (processed up to S1 index {chunk_end})")
        
        elapsed = time.time() - start
        
        # Statistics
        self.stats = {
            'total_s1': len(s1_df),
            'total_candidates': sum(candidate_counts) if candidate_counts else 0,
            'mean_candidates': np.mean(candidate_counts) if candidate_counts else 0,
            'median_candidates': np.median(candidate_counts) if candidate_counts else 0,
            'p95_candidates': np.percentile(candidate_counts, 95) if candidate_counts else 0,
            'p99_candidates': np.percentile(candidate_counts, 99) if candidate_counts else 0,
            'max_candidates': np.max(candidate_counts) if candidate_counts else 0,
            'zero_candidates': sum(1 for c in candidate_counts if c == 0) if candidate_counts else 0,
            'time_seconds': elapsed
        }
        
        print(f"\nBlocking statistics:")
        print(f"  Total S1 entities: {self.stats['total_s1']:,}")
        print(f"  Total candidate pairs: {self.stats['total_candidates']:,}")
        print(f"  Mean candidates/S1: {self.stats['mean_candidates']:.1f}")
        print(f"  Median candidates/S1: {self.stats['median_candidates']:.1f}")
        print(f"  P95 candidates/S1: {self.stats['p95_candidates']:.1f}")
        print(f"  P99 candidates/S1: {self.stats['p99_candidates']:.1f}")
        print(f"  Max candidates/S1: {self.stats['max_candidates']:.0f}")
        print(f"  S1 with zero candidates: {self.stats['zero_candidates']:,}")
        print(f"  Time: {elapsed:.1f}s ({len(s1_df)/elapsed:.1f} S1/sec)")
        
        return candidates_map
    
    def _retrieve_candidates_integer_fast(self, s1_name_views: Dict, s1_addr_views: Dict, s1_country: str) -> np.ndarray:
        """
        Retrieve candidate integer IDs using pre-normalized views.
        No repeated normalization.
        """
        candidate_arrays = []
        
        # Block 1: Exact name
        if s1_name_views['alphanumeric']:
            posting = self.indexes['exact_name'].get_posting(s1_name_views['alphanumeric'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 2: Exact address
        if s1_addr_views['alphanumeric']:
            posting = self.indexes['exact_address'].get_posting(s1_addr_views['alphanumeric'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 3: Name + Country
        if s1_name_views['alphanumeric'] and s1_country:
            key = f"{s1_name_views['alphanumeric']}||{s1_country}"
            posting = self.indexes['name_country'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 4: Address + Country
        if s1_addr_views['alphanumeric'] and s1_country:
            key = f"{s1_addr_views['alphanumeric']}||{s1_country}"
            posting = self.indexes['address_country'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 5-6: Prefix/suffix
        for prefix in [s1_name_views['prefix_3'], s1_name_views['suffix_3']]:
            if prefix:
                posting1 = self.indexes['name_prefix_3'].get_posting(prefix)
                posting2 = self.indexes['name_suffix_3'].get_posting(prefix)
                if posting1 is not None and len(posting1) <= self.max_bucket_size:
                    candidate_arrays.append(posting1)
                if posting2 is not None and len(posting2) <= self.max_bucket_size:
                    candidate_arrays.append(posting2)
        
        # Block 7: Rare name tokens
        for token in s1_name_views['rare_tokens_6']:
            posting = self.indexes['rare_name_token'].get_posting(token)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 8: Rare address tokens
        for token in s1_addr_views['rare_tokens_6']:
            posting = self.indexes['rare_addr_token'].get_posting(token)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 9: Digits
        if s1_name_views['digits']:
            posting = self.indexes['name_digits'].get_posting(s1_name_views['digits'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        if s1_addr_views['digits']:
            posting = self.indexes['addr_digits'].get_posting(s1_addr_views['digits'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 10: Sorted tokens
        if s1_name_views['sorted_tokens']:
            posting = self.indexes['sorted_name_tokens'].get_posting(s1_name_views['sorted_tokens'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Fallback
        if not candidate_arrays and s1_country:
            posting = self.indexes['country'].get_posting(s1_country)
            if posting is not None and len(posting) <= 100000:
                candidate_arrays.append(posting[:1000])
        
        # Merge arrays
        if not candidate_arrays:
            return np.array([], dtype=np.uint32)
        
        merged = np.concatenate(candidate_arrays)
        return np.unique(merged)
    
    def evaluate_recall(self, s1_df: pd.DataFrame, ground_truth_df: pd.DataFrame, 
                       candidates_map: Dict[str, Set[str]]) -> Dict:
        """Evaluate candidate recall against ground truth."""
        print("\nEvaluating candidate recall...")
        
        # Parse ground truth
        gt_map = {}
        for _, row in ground_truth_df.iterrows():
            s1_id = row['source1_entity_id']
            matched = row['matched_entity_ids']
            if pd.notna(matched) and matched:
                gt_map[s1_id] = set(matched.split(','))
            else:
                gt_map[s1_id] = set()
        
        # Calculate recall
        total_true_matches = 0
        recovered_matches = 0
        
        for s1_id in s1_df['entity_id']:
            true_matches = gt_map.get(s1_id, set())
            candidates = candidates_map.get(s1_id, set())
            
            for true_match in true_matches:
                total_true_matches += 1
                if true_match in candidates:
                    recovered_matches += 1
        
        recall = recovered_matches / total_true_matches if total_true_matches > 0 else 0
        
        recall_stats = {
            'total_true_matches': total_true_matches,
            'recovered_matches': recovered_matches,
            'missed_matches': total_true_matches - recovered_matches,
            'candidate_recall': recall,
        }
        
        print(f"\nCandidate Recall:")
        print(f"  Total true matches: {recall_stats['total_true_matches']:,}")
        print(f"  Recovered: {recall_stats['recovered_matches']:,}")
        print(f"  Missed: {recall_stats['missed_matches']:,}")
        print(f"  Recall: {recall_stats['candidate_recall']:.4f} ({recall_stats['candidate_recall']*100:.2f}%)")
        
        return recall_stats
