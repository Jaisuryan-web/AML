#!/usr/bin/env python3
"""
Optimized normalizer with caching and batch processing.
Avoids redundant normalization and supports efficient index building.
"""

import re
import unicodedata
import pandas as pd
import numpy as np
from typing import Dict, List, Set, Optional, Tuple
from pathlib import Path


class FastNormalizer:
    """
    Fast normalizer with caching to avoid redundant normalization.
    Precomputes all needed views once per record.
    """
    
    def __init__(self):
        # Common business suffixes for abbreviation handling
        self.suffix_map = {
            'corporation': ['corp', 'co'],
            'incorporated': ['inc'],
            'limited': ['ltd', 'ltda', 'limitada'],
            'private': ['pvt', 'pte', 'priv'],
            'limited liability company': ['llc'],
            'company': ['co'],
            'and': ['&'],
            'brothers': ['bros'],
            'sisters': ['sis'],
            'hospital': ['hosp'],
            'medical': ['med'],
            'center': ['ctr', 'centre'],
            'street': ['st'],
            'road': ['rd'],
            'avenue': ['ave'],
            'boulevard': ['blvd'],
            'drive': ['dr'],
            'lane': ['ln'],
            'apartment': ['apt'],
            'suite': ['ste'],
            'building': ['bldg'],
            'floor': ['fl'],
        }
        
        # Build reverse map for normalization
        self.abbrev_to_full = {}
        for full, abbrevs in self.suffix_map.items():
            for abbrev in abbrevs:
                self.abbrev_to_full[abbrev] = full
        
        # Compile regex patterns once
        self._digits_pattern = re.compile(r'\d+')
        self._stopwords = {
            'the', 'and', 'for', 'with', 'from', 'this', 'that',
            'india', 'road', 'street', 'building', 'center', 'centre',
            'shop', 'store', 'house', 'near', 'next', 'opposite'
        }
    
    def normalize_batch(self, texts: List[str], show_progress: bool = True) -> List[Dict]:
        """
        Normalize a batch of texts efficiently.
        Returns list of normalized view dicts for each text.
        """
        from tqdm import tqdm
        
        results = []
        iterator = tqdm(texts, desc="Normalizing") if show_progress else texts
        for text in iterator:
            results.append(self._normalize_one(text))
        return results
    
    def _normalize_one(self, text: str) -> Dict:
        """
        Normalize a single text string.
        Returns all needed views in a single pass.
        """
        if text is None or pd.isna(text):
            return self._empty_views()

        text = str(text)
        if not text:
            return self._empty_views()
        
        # View 1: Unicode normalized (NFC form)
        unicode_norm = unicodedata.normalize('NFC', text)
        
        # View 2: Lowercase
        lowercase = unicode_norm.lower()
        
        # View 3: Lowercase + whitespace normalized
        whitespace_norm = ' '.join(lowercase.split())
        
        # View 4: Remove punctuation but keep spaces
        no_punct = ''.join(
            char if char.isalnum() or char.isspace()
            or unicodedata.category(char).startswith('M') else ' '
            for char in whitespace_norm
        )
        no_punct = ' '.join(no_punct.split())
        
        # View 5: Alphanumeric only (for exact matching)
        alphanumeric = ''.join(
            char for char in lowercase
            if char.isalnum() or unicodedata.category(char).startswith('M')
        )
        
        # View 6: Tokens (split on whitespace)
        tokens = no_punct.split()
        
        # View 7: Digits only
        digits_list = self._digits_pattern.findall(text)
        digits_str = ''.join(digits_list)
        
        # View 8: Prefixes and suffixes for blocking
        prefix_3 = alphanumeric[:3] if len(alphanumeric) >= 3 else alphanumeric
        suffix_3 = alphanumeric[-3:] if len(alphanumeric) >= 3 else alphanumeric
        
        # View 9: Rare tokens (length >= 6, excluding stopwords)
        rare_tokens_6 = {t for t in tokens if len(t) >= 6 and t not in self._stopwords}
        
        # View 10: Sorted tokens
        sorted_tokens = ' '.join(sorted(tokens))
        
        return {

            'raw': text,
            'unicode_normalized': unicode_norm,
            'lowercase': lowercase,
            'whitespace_normalized': whitespace_norm,
            'no_punctuation': no_punct,
            'alphanumeric': alphanumeric,
            'tokens': tokens,
            'tokens_set': set(tokens),
            'digits': digits_str,
            'no_digits': re.sub(r'\d+', '', no_punct).strip(),
            'prefix_3': prefix_3,
            'suffix_3': suffix_3,
            'rare_tokens_6': rare_tokens_6,
            'sorted_tokens': sorted_tokens,
        }
    
    def _empty_views(self) -> Dict:
        """Return empty normalized views for null/missing text."""
        return {
            'raw': '',
            'unicode_normalized': '',
            'lowercase': '',
            'whitespace_normalized': '',
            'no_punctuation': '',
            'alphanumeric': '',
            'tokens': [],
            'tokens_set': set(),
            'digits': '',
            'no_digits': '',
            'prefix_3': '',
            'suffix_3': '',
            'rare_tokens_6': set(),
            'sorted_tokens': '',
        }


# Global instance
fast_normalizer = FastNormalizer()
