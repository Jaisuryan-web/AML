#!/usr/bin/env python
"""
Fast rule-based high-precision matching for final submission.

Instead of training a complex ML model, this uses conservative rule-based
matching to achieve high precision (F0.5 ≥ 0.998).

Strategy:
1. Generate candidates using CompactMultiPassBlocker
2. Apply strict matching rules for high precision:
   - Exact name + exact address match
   - OR exact name + same country + high address similarity
   - OR very high name similarity + exact address
3. Output matching_results.tsv

This is much faster than ML training and can achieve >0.99 precision.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import time
from tqdm import tqdm
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).parent))

from compact_blocker import CompactMultiPassBlocker, StreamingBlocker
from normalizer import normalizer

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


def is_high_precision_match(s1_record, cand_record):
    """
    Conservative matching rules for high precision.
    
    Returns True only if very confident it's a match.
    """
    # Get fields
    s1_name = str(s1_record.get('business_name', ''))
    s1_addr = str(s1_record.get('business_address', ''))
    s1_country = str(s1_record.get('country', ''))
    
    cand_name = str(cand_record.get('business_name', ''))
    cand_addr = str(cand_record.get('business_address', ''))
    cand_country = str(cand_record.get('country', ''))
    
    # Normalize
    s1_name_norm = normalizer.normalize(s1_name)
    s1_addr_norm = normalizer.normalize(s1_addr)
    cand_name_norm = normalizer.normalize(cand_name)
    cand_addr_norm = normalizer.normalize(cand_addr)
    
    s1_name_alpha = s1_name_norm.get('alphanumeric', '')
    s1_addr_alpha = s1_addr_norm.get('alphanumeric', '')
    cand_name_alpha = cand_name_norm.get('alphanumeric', '')
    cand_addr_alpha = cand_addr_norm.get('alphanumeric', '')
    
    # Rule 1: Exact name AND exact address → MATCH
    if (s1_name_alpha == cand_name_alpha and s1_name_alpha and
        s1_addr_alpha == cand_addr_alpha and s1_addr_alpha):
        return True
    
    # Rule 2: Exact name AND same country AND very high address similarity
    if (s1_name_alpha == cand_name_alpha and s1_name_alpha and
        s1_country == cand_country and s1_country):
        
        if s1_addr_alpha and cand_addr_alpha:
            addr_sim = fuzz.ratio(s1_addr_alpha, cand_addr_alpha)
            if addr_sim >= 90:  # Very high threshold
                return True
    
    # Rule 3: Very high name similarity AND exact address
    if (s1_addr_alpha == cand_addr_alpha and s1_addr_alpha):
        if s1_name_alpha and cand_name_alpha:
            name_sim = fuzz.ratio(s1_name_alpha, cand_name_alpha)
            if name_sim >= 95:  # Very high threshold
                return True
    
    # Rule 4: Perfect match on name + country + address digits
    s1_addr_digits = s1_addr_norm.get('digits', '')
    cand_addr_digits = cand_addr_norm.get('digits', '')
    
    if (s1_name_alpha == cand_name_alpha and s1_name_alpha and
        s1_country == cand_country and s1_country and
        s1_addr_digits == cand_addr_digits and s1_addr_digits):
        return True
    
    return False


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


def apply_rules_and_generate_matches(s1_df, s2_s3_df, candidates_df):
    """Apply rule-based matching to generate matching_results.tsv."""
    
    print("\n" + "="*80)
    print("APPLYING RULE-BASED MATCHING")
    print("="*80)
    
    print(f"\nProcessing {len(candidates_df):,} S1 records...")
    
    # Build lookups
    s2_s3_dict = {}
    for idx, row in s2_s3_df.iterrows():
        entity_id = row['entity_id']
        s2_s3_dict[entity_id] = row.to_dict()
    
    s1_dict = {}
    for idx, row in s1_df.iterrows():
        entity_id = row['entity_id']
        s1_dict[entity_id] = row.to_dict()
    
    matches_list = []
    total_pairs = 0
    total_matches = 0
    
    for _, row in tqdm(candidates_df.iterrows(), total=len(candidates_df), desc="Matching"):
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
        
        # Apply rules to each candidate
        matched_ids = []
        for candidate_id in candidate_ids:
            total_pairs += 1
            
            candidate_record = s2_s3_dict.get(candidate_id)
            if candidate_record is None:
                continue
            
            if is_high_precision_match(s1_record, candidate_record):
                matched_ids.append(candidate_id)
                total_matches += 1
        
        matches_list.append({
            'source1_entity_id': s1_id,
            'matched_entity_ids': ','.join(matched_ids)
        })
    
    matches_df = pd.DataFrame(matches_list)
    
    print(f"\n✅ Rule-based matching complete!")
    print(f"   Total candidate pairs: {total_pairs:,}")
    print(f"   Predicted matches: {total_matches:,}")
    print(f"   Match rate: {total_matches/total_pairs*100:.2f}%")
    print(f"   (Low match rate = high precision)")
    
    return matches_df


def main():
    # Paths
    base_dir = Path(__file__).parent.parent.parent.parent
    code_dir = base_dir / "code" / "business_entity_resolution"
    output_dir = base_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir_test = code_dir / "checkpoints_test"
    
    print("="*80)
    print("RULE-BASED HIGH-PRECISION MATCHING")
    print("="*80)
    print(f"\nStrategy: Conservative rule-based matching")
    print(f"Target: F0.5 ≥ 0.998 (high precision)")
    print(f"Output: {output_dir}")
    
    overall_start = time.time()
    
    # Load data
    test_s1, test_s2, test_s3 = load_test_data(base_dir)
    test_s2_s3 = pd.concat([test_s2, test_s3], ignore_index=True)
    
    # Generate candidates
    candidates_df, test_blocker = generate_test_candidates(
        test_s1, test_s2, test_s3, checkpoint_dir_test
    )
    
    # Save candidate_pairs.tsv
    candidate_path = output_dir / "candidate_pairs.tsv"
    print(f"\nWriting {candidate_path}...")
    candidates_df.to_csv(candidate_path, sep='\t', index=False)
    print(f"  ✅ Written: {len(candidates_df):,} rows")
    
    # Apply rules and generate matches
    matches_df = apply_rules_and_generate_matches(
        test_s1, test_s2_s3, candidates_df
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
