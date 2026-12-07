#!/usr/bin/env python3
"""
Multi-view normalization module
Maintains multiple representations without destroying information
"""

import re
import unicodedata
import pandas as pd
from typing import Dict, List, Set


class MultiViewNormalizer:
    """
    Provides multiple normalized views of text without destroying information.
    Implements PHASE 4: Multi-view, non-destructive normalization
    """

    _digits_pattern = re.compile(r'\d+')
    _stopwords = {
        'the', 'and', 'for', 'with', 'from', 'this', 'that',
        'india', 'road', 'street', 'building', 'center', 'centre',
        'shop', 'store', 'house', 'near', 'next', 'opposite'
    }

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
    
    def normalize(self, text: str) -> Dict[str, object]:
        """
        Generate multiple normalized views of the text.
        Returns dictionary with different views.
        """
        text = '' if text is None or pd.isna(text) else str(text)
        if not text:
            return {
                'raw': '',
                'unicode_normalized': '',
                'lowercase': '',
                'alphanumeric': '',
                'tokens': [],
                'tokens_set': set(),
                'digits': '',
                'no_digits': '',
                'prefix_3': '',
                'suffix_3': ''
            }
        
        # View 1: Unicode normalized (NFC form - canonical composition)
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
        
        # Keep letters, numbers, and combining marks across writing systems.
        alphanumeric = ''.join(
            char for char in lowercase
            if char.isalnum() or unicodedata.category(char).startswith('M')
        )
        
        # View 6: Tokens (split on whitespace)
        tokens = no_punct.split()
        
        # View 7: Token set (for set-based matching)
        tokens_set = set(tokens)
        
        # View 8: Digits only
        digits = self._digits_pattern.findall(text)
        digits_str = ''.join(digits)
        
        # View 9: No digits (text only)
        no_digits = self._digits_pattern.sub('', no_punct).strip()
        
        # View 10: Prefixes and suffixes for blocking
        prefix_3 = alphanumeric[:3] if len(alphanumeric) >= 3 else alphanumeric
        suffix_3 = alphanumeric[-3:] if len(alphanumeric) >= 3 else alphanumeric
        
        # View 11: Abbreviation-expanded tokens
        expanded_tokens = []
        for token in tokens:
            if token in self.abbrev_to_full:
                expanded_tokens.append(self.abbrev_to_full[token])
            else:
                expanded_tokens.append(token)
        
        return {
            'raw': text,
            'unicode_normalized': unicode_norm,
            'lowercase': lowercase,
            'whitespace_normalized': whitespace_norm,
            'no_punctuation': no_punct,
            'alphanumeric': alphanumeric,
            'tokens': tokens,
            'tokens_set': tokens_set,
            'digits': digits_str,
            'no_digits': no_digits,
            'prefix_3': prefix_3,
            'suffix_3': suffix_3,
            'expanded_tokens': expanded_tokens,
            'expanded_text': ' '.join(expanded_tokens)
        }
    
    def get_sortable_tokens(self, text: str) -> str:
        """Get tokens in sorted order for token-order-invariant matching."""
        return self.get_sortable_tokens_from_views(self.normalize(text))

    @staticmethod
    def get_sortable_tokens_from_views(views: Dict[str, object]) -> str:
        """Sort tokens already produced by normalize()."""
        return ' '.join(sorted(views['tokens']))

    @classmethod
    def get_rare_tokens_from_views(
        cls, views: Dict[str, object], min_length: int = 4
    ) -> Set[str]:
        """Filter rare tokens from an existing normalized view."""
        return {
            token for token in views['tokens']
            if len(token) >= min_length and token not in cls._stopwords
        }
    
    def extract_numbers(self, text: str) -> List[str]:
        """Extract all numbers from text."""
        if not text or pd.isna(text):
            return []
        return re.findall(r'\d+', str(text))
    
    def get_rare_tokens(self, text: str, min_length: int = 4) -> Set[str]:
        """
        Get potentially rare/informative tokens.
        Filter out very short and common words.
        """
        return self.get_rare_tokens_from_views(self.normalize(text), min_length)

    def get_character_ngrams(self, text: str, n: int = 3) -> Set[str]:
        """Generate character n-grams for fuzzy matching."""
        return self.get_character_ngrams_from_views(self.normalize(text), n)

    @staticmethod
    def get_character_ngrams_from_views(
        views: Dict[str, object], n: int = 3
    ) -> Set[str]:
        """Generate character n-grams from an existing normalized view."""
        clean = views['alphanumeric']
        
        if len(clean) < n:
            return {clean} if clean else set()
        
        ngrams = set()
        for i in range(len(clean) - n + 1):
            ngrams.add(clean[i:i+n])
        
        return ngrams

# Global normalizer instance
normalizer = MultiViewNormalizer()
