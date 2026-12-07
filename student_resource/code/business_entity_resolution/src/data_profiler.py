#!/usr/bin/env python3
"""
Data Profiler for Amazon ML Challenge 2026
Profiles all train/test datasets and generates comprehensive statistics
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from collections import Counter
import re


def profile_source_file(filepath, source_name):
    """Profile a single source TSV file."""
    print(f"\nProfiling {source_name}...")
    
    # Read file
    df = pd.read_csv(filepath, sep='\t')
    
    profile = {
        'source': source_name,
        'row_count': len(df),
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
    }
    
    # Missing value analysis
    if 'business_name' in df.columns:
        profile['missing_name_pct'] = (df['business_name'].isna().sum() / len(df) * 100)
        profile['missing_name_count'] = df['business_name'].isna().sum()
    
    if 'business_address' in df.columns:
        profile['missing_address_pct'] = (df['business_address'].isna().sum() / len(df) * 100)
        profile['missing_address_count'] = df['business_address'].isna().sum()
    
    if 'country' in df.columns:
        profile['missing_country_pct'] = (df['country'].isna().sum() / len(df) * 100)
        profile['missing_country_count'] = df['country'].isna().sum()
        profile['country_distribution'] = df['country'].value_counts().to_dict()
    
    # Uniqueness analysis
    if 'business_name' in df.columns:
        profile['unique_names'] = df['business_name'].nunique()
        profile['unique_names_pct'] = (profile['unique_names'] / len(df) * 100)
    
    if 'business_address' in df.columns:
        profile['unique_addresses'] = df['business_address'].nunique()
        profile['unique_addresses_pct'] = (profile['unique_addresses'] / len(df) * 100)
    
    # Length statistics for name
    if 'business_name' in df.columns:
        name_lengths = df['business_name'].dropna().str.len()
        profile['name_length_stats'] = {
            'mean': float(name_lengths.mean()),
            'median': float(name_lengths.median()),
            'min': int(name_lengths.min()),
            'max': int(name_lengths.max()),
            'std': float(name_lengths.std())
        }
        
        # Token count in names
        name_tokens = df['business_name'].dropna().str.split().str.len()
        profile['name_token_stats'] = {
            'mean': float(name_tokens.mean()),
            'median': float(name_tokens.median()),
            'min': int(name_tokens.min()),
            'max': int(name_tokens.max())
        }
        
        # Digit count in names
        name_digits = df['business_name'].dropna().apply(lambda x: len(re.findall(r'\d', str(x))))
        profile['name_digit_stats'] = {
            'mean': float(name_digits.mean()),
            'median': float(name_digits.median()),
            'max': int(name_digits.max()),
            'pct_with_digits': float((name_digits > 0).sum() / len(name_digits) * 100)
        }
    
    # Length statistics for address
    if 'business_address' in df.columns:
        addr_lengths = df['business_address'].dropna().str.len()
        profile['address_length_stats'] = {
            'mean': float(addr_lengths.mean()),
            'median': float(addr_lengths.median()),
            'min': int(addr_lengths.min()),
            'max': int(addr_lengths.max()),
            'std': float(addr_lengths.std())
        }
        
        # Token count in addresses
        addr_tokens = df['business_address'].dropna().str.split().str.len()
        profile['address_token_stats'] = {
            'mean': float(addr_tokens.mean()),
            'median': float(addr_tokens.median()),
            'min': int(addr_tokens.min()),
            'max': int(addr_tokens.max())
        }
        
        # Digit count in addresses
        addr_digits = df['business_address'].dropna().apply(lambda x: len(re.findall(r'\d', str(x))))
        profile['address_digit_stats'] = {
            'mean': float(addr_digits.mean()),
            'median': float(addr_digits.median()),
            'max': int(addr_digits.max()),
            'pct_with_digits': float((addr_digits > 0).sum() / len(addr_digits) * 100)
        }
    
    # Normalized duplicate analysis
    if 'business_name' in df.columns:
        normalized_names = df['business_name'].dropna().str.lower().str.strip()
        profile['duplicate_normalized_names'] = len(normalized_names) - normalized_names.nunique()
        
    if 'business_address' in df.columns:
        normalized_addrs = df['business_address'].dropna().str.lower().str.strip()
        profile['duplicate_normalized_addresses'] = len(normalized_addrs) - normalized_addrs.nunique()
    
    # Name + Address combinations
    if 'business_name' in df.columns and 'business_address' in df.columns:
        combined = df['business_name'].fillna('') + '|||' + df['business_address'].fillna('')
        normalized_combined = combined.str.lower().str.strip()
        profile['duplicate_normalized_name_address'] = len(normalized_combined) - normalized_combined.nunique()
    
    return profile


def profile_ground_truth(filepath):
    """Profile the ground truth file."""
    print("\nProfiling ground truth...")
    
    df = pd.read_csv(filepath, sep='\t')
    
    # Parse matched_entity_ids
    df['matched_ids_list'] = df['matched_entity_ids'].fillna('').apply(
        lambda x: x.split(',') if x else []
    )
    df['match_count'] = df['matched_ids_list'].apply(len)
    
    # Count by match type
    df['has_s2'] = df['matched_ids_list'].apply(lambda ids: any('S2-' in id for id in ids))
    df['has_s3'] = df['matched_ids_list'].apply(lambda ids: any('S3-' in id for id in ids))
    
    profile = {
        'total_source1_records': len(df),
        'records_with_zero_matches': (df['match_count'] == 0).sum(),
        'records_with_one_match': (df['match_count'] == 1).sum(),
        'records_with_multiple_matches': (df['match_count'] > 1).sum(),
        'singleton_percentage': float((df['match_count'] == 0).sum() / len(df) * 100),
        's2_only_matches': ((df['has_s2']) & (~df['has_s3'])).sum(),
        's3_only_matches': ((~df['has_s2']) & (df['has_s3'])).sum(),
        's2_and_s3_matches': ((df['has_s2']) & (df['has_s3'])).sum(),
        'match_count_distribution': df['match_count'].value_counts().sort_index().to_dict(),
        'max_matches_per_s1': int(df['match_count'].max()),
        'mean_matches_per_s1': float(df['match_count'].mean()),
        'median_matches_per_s1': float(df['match_count'].median())
    }
    
    return profile


def generate_full_profile(base_dir):
    """Generate complete dataset profile."""
    base_path = Path(base_dir)
    
    profiles = {
        'train': {},
        'test': {},
        'ground_truth': {}
    }
    
    # Profile training sources
    for source in ['source1', 'source2', 'source3']:
        filepath = base_path / 'dataset' / 'train' / f'train_{source}.tsv'
        profiles['train'][source] = profile_source_file(filepath, f'train_{source}')
    
    # Profile test sources
    for source in ['source1', 'source2', 'source3']:
        filepath = base_path / 'dataset' / 'test' / f'test_{source}.tsv'
        profiles['test'][source] = profile_source_file(filepath, f'test_{source}')
    
    # Profile ground truth
    gt_path = base_path / 'dataset' / 'train' / 'train_ground_truth.tsv'
    profiles['ground_truth'] = profile_ground_truth(gt_path)
    
    return profiles


def print_profile_report(profiles):
    """Print human-readable profile report."""
    print("\n" + "="*80)
    print("DATASET PROFILING REPORT")
    print("="*80)
    
    # Training data summary
    print("\n--- TRAINING DATA ---")
    for source, profile in profiles['train'].items():
        print(f"\n{source.upper()}:")
        print(f"  Rows: {profile['row_count']:,}")
        print(f"  Missing name: {profile.get('missing_name_count', 0):,} ({profile.get('missing_name_pct', 0):.2f}%)")
        print(f"  Missing address: {profile.get('missing_address_count', 0):,} ({profile.get('missing_address_pct', 0):.2f}%)")
        print(f"  Missing country: {profile.get('missing_country_count', 0):,} ({profile.get('missing_country_pct', 0):.2f}%)")
        print(f"  Unique names: {profile.get('unique_names', 0):,} ({profile.get('unique_names_pct', 0):.2f}%)")
        print(f"  Unique addresses: {profile.get('unique_addresses', 0):,} ({profile.get('unique_addresses_pct', 0):.2f}%)")
        print(f"  Country distribution: {profile.get('country_distribution', {})}")
        print(f"  Name length: {profile.get('name_length_stats', {})}")
        print(f"  Address length: {profile.get('address_length_stats', {})}")
        print(f"  Duplicate normalized names: {profile.get('duplicate_normalized_names', 0):,}")
        print(f"  Duplicate normalized addresses: {profile.get('duplicate_normalized_addresses', 0):,}")
    
    # Test data summary
    print("\n--- TEST DATA ---")
    for source, profile in profiles['test'].items():
        print(f"\n{source.upper()}:")
        print(f"  Rows: {profile['row_count']:,}")
        print(f"  Missing name: {profile.get('missing_name_count', 0):,} ({profile.get('missing_name_pct', 0):.2f}%)")
        print(f"  Missing address: {profile.get('missing_address_count', 0):,} ({profile.get('missing_address_pct', 0):.2f}%)")
        print(f"  Missing country: {profile.get('missing_country_count', 0):,} ({profile.get('missing_country_pct', 0):.2f}%)")
        print(f"  Unique names: {profile.get('unique_names', 0):,} ({profile.get('unique_names_pct', 0):.2f}%)")
        print(f"  Unique addresses: {profile.get('unique_addresses', 0):,} ({profile.get('unique_addresses_pct', 0):.2f}%)")
        print(f"  Country distribution: {profile.get('country_distribution', {})}")
    
    # Ground truth summary
    print("\n--- GROUND TRUTH ---")
    gt = profiles['ground_truth']
    print(f"  Total Source-1 records: {gt['total_source1_records']:,}")
    print(f"  Records with zero matches (singletons): {gt['records_with_zero_matches']:,} ({gt['singleton_percentage']:.2f}%)")
    print(f"  Records with one match: {gt['records_with_one_match']:,}")
    print(f"  Records with multiple matches: {gt['records_with_multiple_matches']:,}")
    print(f"  S2-only matches: {gt['s2_only_matches']:,}")
    print(f"  S3-only matches: {gt['s3_only_matches']:,}")
    print(f"  S2+S3 matches: {gt['s2_and_s3_matches']:,}")
    print(f"  Max matches per S1: {gt['max_matches_per_s1']}")
    print(f"  Mean matches per S1: {gt['mean_matches_per_s1']:.2f}")
    print(f"  Median matches per S1: {gt['median_matches_per_s1']:.2f}")
    print(f"  Match count distribution: {dict(sorted(gt['match_count_distribution'].items())[:10])}")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    # Run profiling - need to go up to student_resource directory
    base_dir = Path(__file__).parent.parent.parent.parent
    profiles = generate_full_profile(base_dir)
    
    # Print report
    print_profile_report(profiles)
    
    # Save to JSON (convert int64 to int for JSON serialization)
    output_path = base_dir / 'code' / 'business_entity_resolution' / 'data_profile.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    def convert_types(obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        return obj
    
    profiles_json = convert_types(profiles)
    
    with open(output_path, 'w') as f:
        json.dump(profiles_json, f, indent=2)
    
    print(f"\nProfile saved to: {output_path}")
