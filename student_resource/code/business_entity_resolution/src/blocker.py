#!/usr/bin/env python3
"""
Memory-efficient multi-pass blocking with integer posting lists and streaming candidate generation.
Replaces set-heavy approach with compact integer arrays and checkpointing.
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, Set, List, Tuple, Optional
from tqdm import tqdm
import time
import pickle
from pathlib import Path

from normalizer import normalizer


class CompactPostingLists:
    """
    Stores posting lists using sorted numpy arrays instead of Python sets.
    Efficient for memory and supports fast membership queries.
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
        """Convert lists to sorted numpy arrays. Call once after all adds."""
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


class MultiPassBlocker:
    """
    Memory-efficient multi-pass blocking using compact integer posting lists.
    Processes S1 records in chunks with streaming candidate generation.
    """
    
    def __init__(self, max_bucket_size: int = 5000, chunk_size: int = 10000):
        self.max_bucket_size = max_bucket_size
        self.chunk_size = chunk_size
        self.indexes = {}  # name -> CompactPostingLists
        self.stats = {}
        self.id_map = {}  # Maps entity_id (string) to internal integer ID
        self.reverse_id_map = {}  # Integer ID back to entity_id
        
    def build_indexes(self, s2_df: pd.DataFrame, s3_df: pd.DataFrame):
        """
        Build compact integer posting list indexes from Source-2 and Source-3.
        Uses integer record IDs instead of strings to reduce memory.
        """
        print("\nBuilding compact blocking indexes...")
        start = time.time()
        
        # Combine S2 and S3
        candidates_df = pd.concat([s2_df, s3_df], ignore_index=True)
        print(f"Total candidate records: {len(candidates_df):,}")
        
        # Build ID mapping (string entity_id -> integer)
        for i, entity_id in enumerate(candidates_df['entity_id'].unique()):
            self.id_map[entity_id] = i
            self.reverse_id_map[i] = entity_id
        
        # Initialize indexes as CompactPostingLists
        self.indexes = {
            'exact_name': CompactPostingLists(self.max_bucket_size),
            'exact_address': CompactPostingLists(self.max_bucket_size),
            'name_country': CompactPostingLists(self.max_bucket_size),
            'address_country': CompactPostingLists(self.max_bucket_size),
            'name_prefix_3': CompactPostingLists(self.max_bucket_size),
            'name_suffix_3': CompactPostingLists(self.max_bucket_size),
            'addr_prefix_3': CompactPostingLists(self.max_bucket_size),
            'rare_name_token': CompactPostingLists(self.max_bucket_size),
            'rare_addr_token': CompactPostingLists(self.max_bucket_size),
            'name_digits': CompactPostingLists(self.max_bucket_size),
            'addr_digits': CompactPostingLists(self.max_bucket_size),
            'sorted_name_tokens': CompactPostingLists(self.max_bucket_size),
            'country': CompactPostingLists(self.max_bucket_size),
        }
        
        # Precompute normalized views for all candidates (ONCE)
        print("Precomputing normalized views for all candidates...")
        normalized_views = {}
        for idx, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Normalizing"):
            entity_id = row['entity_id']
            name = row['business_name']
            addr = row['business_address']
            country = row['country']
            
            name_views = normalizer.normalize(name)
            addr_views = normalizer.normalize(addr)
            
            normalized_views[entity_id] = {
                'name_views': name_views,
                'addr_views': addr_views,
                'country': country,
                'rare_name_tokens': normalizer.get_rare_tokens_from_views(name_views, min_length=6),
                'rare_addr_tokens': normalizer.get_rare_tokens_from_views(addr_views, min_length=6),
                'sorted_name_tokens': normalizer.get_sortable_tokens_from_views(name_views),
            }
        
        # Build indexes with integer IDs
        print("Indexing candidates with integer posting lists...")
        for idx, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Indexing"):
            entity_id = row['entity_id']
            int_id = self.id_map[entity_id]
            views = normalized_views[entity_id]
            
            name_views = views['name_views']
            addr_views = views['addr_views']
            country = views['country']
            
            # 1. Exact normalized name
            if name_views.get('alphanumeric'):
                self.indexes['exact_name'].add_posting(name_views['alphanumeric'], int_id)
            
            # 2. Exact normalized address
            if addr_views.get('alphanumeric'):
                self.indexes['exact_address'].add_posting(addr_views['alphanumeric'], int_id)
            
            # 3. Name + Country
            if name_views.get('alphanumeric') and country:
                key = f"{name_views['alphanumeric']}||{country}"
                self.indexes['name_country'].add_posting(key, int_id)
            
            # 4. Address + Country
            if addr_views.get('alphanumeric') and country:
                key = f"{addr_views['alphanumeric']}||{country}"
                self.indexes['address_country'].add_posting(key, int_id)
            
            # 5. Name prefix (3 chars)
            if name_views.get('prefix_3'):
                self.indexes['name_prefix_3'].add_posting(name_views['prefix_3'], int_id)
            
            # 6. Name suffix (3 chars)
            if name_views.get('suffix_3'):
                self.indexes['name_suffix_3'].add_posting(name_views['suffix_3'], int_id)
            
            # 7. Address prefix (3 chars)
            if addr_views.get('prefix_3'):
                self.indexes['addr_prefix_3'].add_posting(addr_views['prefix_3'], int_id)
            
            # 8. Rare name tokens (length >= 6)
            for token in views['rare_name_tokens']:
                self.indexes['rare_name_token'].add_posting(token, int_id)
            
            # 9. Rare address tokens (length >= 6)
            for token in views['rare_addr_tokens']:
                self.indexes['rare_addr_token'].add_posting(token, int_id)
            
            # 10. Name digits
            if name_views.get('digits'):
                self.indexes['name_digits'].add_posting(name_views['digits'], int_id)
            
            # 11. Address digits
            if addr_views.get('digits'):
                self.indexes['addr_digits'].add_posting(addr_views['digits'], int_id)
            
            # 12. Sorted name tokens
            if views['sorted_name_tokens']:
                self.indexes['sorted_name_tokens'].add_posting(views['sorted_name_tokens'], int_id)
            
            # 13. Country index
            if country:
                self.indexes['country'].add_posting(country, int_id)
        
        # Finalize all indexes
        print("Finalizing indexes...")
        for idx in self.indexes.values():
            idx.finalize()
        
        elapsed = time.time() - start
        print(f"Indexing completed in {elapsed:.1f}s")
        
        # Report index sizes and analyze frequency distribution
        print("\nIndex statistics:")
        for name, idx in self.indexes.items():
            num_keys = len(idx.posting_lists)
            large_keys = idx.get_large_posting_keys(self.max_bucket_size)
            print(f"  {name}: {num_keys:,} keys, {len(large_keys):,} keys > {self.max_bucket_size} size")
        
        # Save normalized views for later reuse
        self._normalized_views = normalized_views
        
        return self
    
    def _retrieve_candidates_streaming(self, s1_df: pd.DataFrame, checkpoint_dir: Optional[Path] = None) -> Dict[str, np.ndarray]:
        """
        Stream through S1 records in chunks, generating candidates.
        Supports checkpointing for restart capability.
        Returns dict of s1_entity_id -> sorted numpy array of integer candidate IDs.
        """
        if checkpoint_dir:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Check for existing checkpoint
        candidates_map = {}
        start_idx = 0
        
        if checkpoint_dir:
            checkpoint_file = checkpoint_dir / 'candidates_checkpoint.pkl'
            if checkpoint_file.exists():
                print(f"Loading checkpoint from {checkpoint_file}...")
                with open(checkpoint_file, 'rb') as f:
                    checkpoint_data = pickle.load(f)
                    candidates_map = checkpoint_data.get('candidates', {})
                    start_idx = checkpoint_data.get('last_idx', 0)
                print(f"Resumed from S1 index {start_idx}")
        
        # Process in chunks
        num_chunks = (len(s1_df) + self.chunk_size - 1) // self.chunk_size
        
        for chunk_idx in range(num_chunks):
            chunk_start = chunk_idx * self.chunk_size
            chunk_end = min(chunk_start + self.chunk_size, len(s1_df))
            
            if chunk_end <= start_idx:
                continue  # Skip completed chunks
            
            chunk_start = max(chunk_start, start_idx)
            chunk_df = s1_df.iloc[chunk_start:chunk_end]
            
            print(f"\nProcessing S1 chunk {chunk_idx + 1}/{num_chunks} (rows {chunk_start}-{chunk_end})...")
            
            for local_idx, (_, row) in enumerate(chunk_df.iterrows()):
                s1_entity_id = row['entity_id']
                candidates_int = self._retrieve_candidates_integer(row)
                candidates_map[s1_entity_id] = candidates_int
                
                # Show progress
                if (local_idx + 1) % 1000 == 0:
                    avg_cands = np.mean([len(c) for c in candidates_map.values()])
                    print(f"  Processed {local_idx + 1} records in chunk, avg candidates: {avg_cands:.1f}")
            
            # Save checkpoint after each chunk
            if checkpoint_dir:
                checkpoint_file = checkpoint_dir / 'candidates_checkpoint.pkl'
                with open(checkpoint_file, 'wb') as f:
                    pickle.dump({
                        'candidates': candidates_map,
                        'last_idx': chunk_end
                    }, f)
                print(f"Checkpoint saved (processed up to S1 index {chunk_end})")
        
        return candidates_map
    
    def _retrieve_candidates_integer(self, s1_row: pd.Series) -> np.ndarray:
        """
        Retrieve candidate integer IDs for a single S1 record.
        Uses direct array operations, no Python sets.
        """
        name = s1_row['business_name']
        addr = s1_row['business_address']
        country = s1_row['country']
        
        # Normalize once
        name_views = normalizer.normalize(name)
        addr_views = normalizer.normalize(addr)
        
        # Collect all candidate arrays (no unions yet)
        candidate_arrays = []
        
        # Block 1: Exact name
        key = name_views.get('alphanumeric', '')
        if key:
            posting = self.indexes['exact_name'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 2: Exact address
        key = addr_views.get('alphanumeric', '')
        if key:
            posting = self.indexes['exact_address'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 3: Name + Country
        if name_views.get('alphanumeric') and country:
            key = f"{name_views['alphanumeric']}||{country}"
            posting = self.indexes['name_country'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 4: Address + Country
        if addr_views.get('alphanumeric') and country:
            key = f"{addr_views['alphanumeric']}||{country}"
            posting = self.indexes['address_country'].get_posting(key)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 5-7: Prefix/suffix blocks (for typos)
        for prefix in [name_views.get('prefix_3', ''), name_views.get('suffix_3', '')]:
            if prefix:
                posting1 = self.indexes['name_prefix_3'].get_posting(prefix)
                posting2 = self.indexes['name_suffix_3'].get_posting(prefix)
                if posting1 is not None and len(posting1) <= self.max_bucket_size:
                    candidate_arrays.append(posting1)
                if posting2 is not None and len(posting2) <= self.max_bucket_size:
                    candidate_arrays.append(posting2)
        
        # Block 8: Rare name tokens
        rare_name_tokens = normalizer.get_rare_tokens_from_views(name_views, min_length=6)
        for token in rare_name_tokens:
            posting = self.indexes['rare_name_token'].get_posting(token)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 9: Rare address tokens
        if pd.notna(addr):
            rare_addr_tokens = normalizer.get_rare_tokens_from_views(addr_views, min_length=6)
            for token in rare_addr_tokens:
                posting = self.indexes['rare_addr_token'].get_posting(token)
                if posting is not None and len(posting) <= self.max_bucket_size:
                    candidate_arrays.append(posting)
        
        # Block 10: Name digits
        if name_views.get('digits'):
            posting = self.indexes['name_digits'].get_posting(name_views['digits'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 11: Address digits
        if addr_views.get('digits'):
            posting = self.indexes['addr_digits'].get_posting(addr_views['digits'])
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Block 12: Sorted name tokens
        sorted_tokens = normalizer.get_sortable_tokens_from_views(name_views)
        if sorted_tokens:
            posting = self.indexes['sorted_name_tokens'].get_posting(sorted_tokens)
            if posting is not None and len(posting) <= self.max_bucket_size:
                candidate_arrays.append(posting)
        
        # Fallback: If no candidates yet, use country + name prefix (limited)
        if not candidate_arrays and country:
            posting = self.indexes['country'].get_posting(country)
            if posting is not None and len(posting) <= 100000:
                # Take only first 1000 to avoid explosion
                candidate_arrays.append(posting[:1000])
        
        # Merge all arrays using efficient numpy union
        if not candidate_arrays:
            return np.array([], dtype=np.uint32)
        
        # Use numpy's unique on concatenated arrays (handles deduplication)
        merged = np.concatenate(candidate_arrays)
        candidates_unique = np.unique(merged)
        
        return candidates_unique
    
    def generate_candidates(self, s1_df: pd.DataFrame, checkpoint_dir: Optional[Path] = None) -> Dict[str, Set[str]]:
        """
        Generate candidate pairs for all Source-1 records with streaming/checkpointing.
        Returns dict mapping s1_entity_id (string) -> set of candidate entity_ids (strings).
        """
        print("\nGenerating candidates with streaming...")
        start = time.time()
        
        # Get candidates as integer arrays
        candidates_int_map = self._retrieve_candidates_streaming(s1_df, checkpoint_dir)
        
        # Convert integer IDs back to string entity IDs
        candidates_map = {}
        candidate_counts = []
        
        print("\nConverting integer candidates back to entity IDs...")
        for s1_id, int_candidates in tqdm(candidates_int_map.items(), desc="Converting"):
            # Convert integer array back to string entity IDs
            str_candidates = {self.reverse_id_map[int_id] for int_id in int_candidates}
            candidates_map[s1_id] = str_candidates
            candidate_counts.append(len(str_candidates))
        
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
        print(f"  Time: {elapsed:.1f}s ({len(s1_df)/elapsed:.1f} S1/sec if elapsed > 0 else 'N/A')")
        
        return candidates_map
    
    def evaluate_recall(self, s1_df: pd.DataFrame, ground_truth_df: pd.DataFrame, 
                       candidates_map: Dict[str, Set[str]]) -> Dict:
        """
        Evaluate candidate recall against ground truth.
        """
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
        missed_by_s1 = defaultdict(int)
        
        for s1_id in s1_df['entity_id']:
            true_matches = gt_map.get(s1_id, set())
            candidates = candidates_map.get(s1_id, set())
            
            for true_match in true_matches:
                total_true_matches += 1
                if true_match in candidates:
                    recovered_matches += 1
                else:
                    missed_by_s1[s1_id] += 1
        
        recall = recovered_matches / total_true_matches if total_true_matches > 0 else 0
        
        recall_stats = {
            'total_true_matches': total_true_matches,
            'recovered_matches': recovered_matches,
            'missed_matches': total_true_matches - recovered_matches,
            'candidate_recall': recall,
            's1_with_missed_matches': len(missed_by_s1),
        }
        
        print(f"\nCandidate Recall Statistics:")
        print(f"  Total true matches: {recall_stats['total_true_matches']:,}")
        print(f"  Recovered by blocking: {recall_stats['recovered_matches']:,}")
        print(f"  Missed by blocking: {recall_stats['missed_matches']:,}")
        print(f"  Candidate Recall: {recall_stats['candidate_recall']:.4f} ({recall_stats['candidate_recall']*100:.2f}%)")
        print(f"  S1 entities with missed matches: {recall_stats['s1_with_missed_matches']:,}")
        
        return recall_stats
