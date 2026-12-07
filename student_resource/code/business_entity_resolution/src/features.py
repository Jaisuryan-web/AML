#!/usr/bin/env python3
"""
Rich pair-level feature engineering
Implements PHASE 8: Comprehensive feature extraction
"""

import pandas as pd
import numpy as np
from rapidfuzz import fuzz
from Levenshtein import ratio as lev_ratio
from typing import Dict, List
from normalizer import normalizer


class PairFeatureExtractor:
    """
    Extract rich features for entity pairs.
    Features cover name similarity, address similarity, and cross-field patterns.
    """
    
    def __init__(self):
        self.feature_names = []
    
    def extract_features(self, s1_row: pd.Series, candidate_row: pd.Series) -> Dict[str, float]:
        """
        Extract all features for a single (S1, candidate) pair.
        """
        features = {}
        
        # Parse fields
        s1_name = str(s1_row['business_name']) if pd.notna(s1_row['business_name']) else ''
        s1_addr = str(s1_row['business_address']) if pd.notna(s1_row['business_address']) else ''
        s1_country = str(s1_row['country']) if pd.notna(s1_row['country']) else ''
        
        cand_name = str(candidate_row['business_name']) if pd.notna(candidate_row['business_name']) else ''
        cand_addr = str(candidate_row['business_address']) if pd.notna(candidate_row['business_address']) else ''
        cand_country = str(candidate_row['country']) if pd.notna(candidate_row['country']) else ''
        cand_id = candidate_row['entity_id']
        
        # Normalize
        s1_name_views = normalizer.normalize(s1_name)
        s1_addr_views = normalizer.normalize(s1_addr)
        cand_name_views = normalizer.normalize(cand_name)
        cand_addr_views = normalizer.normalize(cand_addr)
        
        # === NAME FEATURES ===
        
        # Exact equality
        features['name_exact_match'] = 1.0 if s1_name_views['alphanumeric'] == cand_name_views['alphanumeric'] else 0.0
        features['name_lowercase_match'] = 1.0 if s1_name_views['lowercase'] == cand_name_views['lowercase'] else 0.0
        
        # String similarity
        features['name_levenshtein'] = lev_ratio(s1_name_views['no_punctuation'], cand_name_views['no_punctuation'])
        features['name_ratio'] = fuzz.ratio(s1_name_views['no_punctuation'], cand_name_views['no_punctuation']) / 100.0
        features['name_partial_ratio'] = fuzz.partial_ratio(s1_name_views['no_punctuation'], cand_name_views['no_punctuation']) / 100.0
        features['name_token_sort_ratio'] = fuzz.token_sort_ratio(s1_name_views['no_punctuation'], cand_name_views['no_punctuation']) / 100.0
        features['name_token_set_ratio'] = fuzz.token_set_ratio(s1_name_views['no_punctuation'], cand_name_views['no_punctuation']) / 100.0
        
        # Token-based features
        s1_name_tokens = set(s1_name_views['tokens'])
        cand_name_tokens = set(cand_name_views['tokens'])
        
        if s1_name_tokens or cand_name_tokens:
            intersection = s1_name_tokens & cand_name_tokens
            union = s1_name_tokens | cand_name_tokens
            features['name_token_jaccard'] = len(intersection) / len(union) if union else 0.0
            features['name_token_overlap'] = len(intersection)
            features['name_token_dice'] = 2 * len(intersection) / (len(s1_name_tokens) + len(cand_name_tokens)) \
                                         if (s1_name_tokens or cand_name_tokens) else 0.0
        else:
            features['name_token_jaccard'] = 0.0
            features['name_token_overlap'] = 0.0
            features['name_token_dice'] = 0.0
        
        # Character n-gram similarity
        s1_name_3grams = normalizer.get_character_ngrams_from_views(s1_name_views, 3)
        cand_name_3grams = normalizer.get_character_ngrams_from_views(cand_name_views, 3)
        if s1_name_3grams or cand_name_3grams:
            intersection = s1_name_3grams & cand_name_3grams
            union = s1_name_3grams | cand_name_3grams
            features['name_3gram_jaccard'] = len(intersection) / len(union) if union else 0.0
        else:
            features['name_3gram_jaccard'] = 0.0
        
        # Length features
        features['name_length_diff'] = abs(len(s1_name) - len(cand_name))
        features['name_length_ratio'] = min(len(s1_name), len(cand_name)) / max(len(s1_name), len(cand_name), 1)
        
        # Digit overlap
        s1_name_digits = set(s1_name_views['digits'])
        cand_name_digits = set(cand_name_views['digits'])
        if s1_name_digits or cand_name_digits:
            features['name_digit_match'] = 1.0 if s1_name_digits == cand_name_digits else 0.0
            digit_intersection = s1_name_digits & cand_name_digits
            features['name_digit_overlap'] = len(digit_intersection)
        else:
            features['name_digit_match'] = 0.0
            features['name_digit_overlap'] = 0.0
        
        # Prefix/suffix similarity
        features['name_prefix_3_match'] = 1.0 if s1_name_views.get('prefix_3') == cand_name_views.get('prefix_3') else 0.0
        features['name_suffix_3_match'] = 1.0 if s1_name_views.get('suffix_3') == cand_name_views.get('suffix_3') else 0.0
        
        # Rare token overlap
        s1_rare_name = normalizer.get_rare_tokens_from_views(s1_name_views, min_length=6)
        cand_rare_name = normalizer.get_rare_tokens_from_views(cand_name_views, min_length=6)
        if s1_rare_name or cand_rare_name:
            rare_intersection = s1_rare_name & cand_rare_name
            features['name_rare_token_overlap'] = len(rare_intersection)
        else:
            features['name_rare_token_overlap'] = 0.0
        
        # === ADDRESS FEATURES ===
        
        # Exact equality
        features['addr_exact_match'] = 1.0 if s1_addr_views['alphanumeric'] == cand_addr_views['alphanumeric'] else 0.0
        features['addr_lowercase_match'] = 1.0 if s1_addr_views['lowercase'] == cand_addr_views['lowercase'] else 0.0
        
        # String similarity
        if s1_addr and cand_addr:
            features['addr_levenshtein'] = lev_ratio(s1_addr_views['no_punctuation'], cand_addr_views['no_punctuation'])
            features['addr_ratio'] = fuzz.ratio(s1_addr_views['no_punctuation'], cand_addr_views['no_punctuation']) / 100.0
            features['addr_partial_ratio'] = fuzz.partial_ratio(s1_addr_views['no_punctuation'], cand_addr_views['no_punctuation']) / 100.0
            features['addr_token_sort_ratio'] = fuzz.token_sort_ratio(s1_addr_views['no_punctuation'], cand_addr_views['no_punctuation']) / 100.0
            features['addr_token_set_ratio'] = fuzz.token_set_ratio(s1_addr_views['no_punctuation'], cand_addr_views['no_punctuation']) / 100.0
        else:
            features['addr_levenshtein'] = 0.0
            features['addr_ratio'] = 0.0
            features['addr_partial_ratio'] = 0.0
            features['addr_token_sort_ratio'] = 0.0
            features['addr_token_set_ratio'] = 0.0
        
        # Token-based features
        s1_addr_tokens = set(s1_addr_views['tokens'])
        cand_addr_tokens = set(cand_addr_views['tokens'])
        
        if s1_addr_tokens or cand_addr_tokens:
            intersection = s1_addr_tokens & cand_addr_tokens
            union = s1_addr_tokens | cand_addr_tokens
            features['addr_token_jaccard'] = len(intersection) / len(union) if union else 0.0
            features['addr_token_overlap'] = len(intersection)
            features['addr_token_dice'] = 2 * len(intersection) / (len(s1_addr_tokens) + len(cand_addr_tokens)) \
                                         if (s1_addr_tokens or cand_addr_tokens) else 0.0
        else:
            features['addr_token_jaccard'] = 0.0
            features['addr_token_overlap'] = 0.0
            features['addr_token_dice'] = 0.0
        
        # Character n-gram similarity
        s1_addr_3grams = normalizer.get_character_ngrams_from_views(s1_addr_views, 3)
        cand_addr_3grams = normalizer.get_character_ngrams_from_views(cand_addr_views, 3)
        if s1_addr_3grams or cand_addr_3grams:
            intersection = s1_addr_3grams & cand_addr_3grams
            union = s1_addr_3grams | cand_addr_3grams
            features['addr_3gram_jaccard'] = len(intersection) / len(union) if union else 0.0
        else:
            features['addr_3gram_jaccard'] = 0.0
        
        # Digit overlap (house number, PIN, ZIP)
        s1_addr_digits = s1_addr_views['digits']
        cand_addr_digits = cand_addr_views['digits']
        if s1_addr_digits or cand_addr_digits:
            features['addr_digit_match'] = 1.0 if s1_addr_digits == cand_addr_digits else 0.0
            # Partial digit match (for PIN codes)
            if len(s1_addr_digits) >= 3 and len(cand_addr_digits) >= 3:
                features['addr_digit_prefix_3'] = 1.0 if s1_addr_digits[:3] == cand_addr_digits[:3] else 0.0
            else:
                features['addr_digit_prefix_3'] = 0.0
        else:
            features['addr_digit_match'] = 0.0
            features['addr_digit_prefix_3'] = 0.0
        
        # Length features
        features['addr_length_diff'] = abs(len(s1_addr) - len(cand_addr))
        features['addr_length_ratio'] = min(len(s1_addr), len(cand_addr)) / max(len(s1_addr), len(cand_addr), 1)
        
        # Rare token overlap
        s1_rare_addr = normalizer.get_rare_tokens_from_views(s1_addr_views, min_length=6)
        cand_rare_addr = normalizer.get_rare_tokens_from_views(cand_addr_views, min_length=6)
        if s1_rare_addr or cand_rare_addr:
            rare_intersection = s1_rare_addr & cand_rare_addr
            features['addr_rare_token_overlap'] = len(rare_intersection)
        else:
            features['addr_rare_token_overlap'] = 0.0
        
        # === CROSS-FIELD FEATURES ===
        
        features['name_addr_product'] = features['name_levenshtein'] * features['addr_levenshtein']
        features['name_addr_sum'] = features['name_levenshtein'] + features['addr_levenshtein']
        features['name_addr_min'] = min(features['name_levenshtein'], features['addr_levenshtein'])
        features['name_addr_max'] = max(features['name_levenshtein'], features['addr_levenshtein'])
        
        # High name, high address
        features['high_name_high_addr'] = 1.0 if features['name_levenshtein'] > 0.8 and features['addr_levenshtein'] > 0.8 else 0.0
        features['high_name_low_addr'] = 1.0 if features['name_levenshtein'] > 0.8 and features['addr_levenshtein'] < 0.5 else 0.0
        features['low_name_high_addr'] = 1.0 if features['name_levenshtein'] < 0.5 and features['addr_levenshtein'] > 0.8 else 0.0
        
        # === OTHER FEATURES ===
        
        # Country equality
        features['country_match'] = 1.0 if s1_country == cand_country else 0.0
        
        # Source indicator (S2 vs S3)
        features['is_source2'] = 1.0 if cand_id.startswith('S2-') else 0.0
        features['is_source3'] = 1.0 if cand_id.startswith('S3-') else 0.0
        
        # Missingness indicators
        features['s1_addr_missing'] = 0.0 if s1_addr else 1.0
        features['cand_addr_missing'] = 0.0 if cand_addr else 1.0
        features['both_addr_present'] = 1.0 if s1_addr and cand_addr else 0.0
        
        return features
    
    def extract_batch_features(self, s1_rows: List[pd.Series], candidate_rows: List[pd.Series]) -> pd.DataFrame:
        """
        Extract features for a batch of pairs.
        """
        all_features = []
        for s1_row, cand_row in zip(s1_rows, candidate_rows):
            features = self.extract_features(s1_row, cand_row)
            all_features.append(features)
        
        return pd.DataFrame(all_features)
