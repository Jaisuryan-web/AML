import unittest

import pandas as pd

from fast_normalizer import fast_normalizer
from features import PairFeatureExtractor
from normalizer import normalizer


class NormalizerReuseTests(unittest.TestCase):
    def test_unicode_letters_survive_alphanumeric_normalization(self):
        examples = (
            ("École Française", "écolefrançaise"),
            ("मुंबई व्यापार", "मुंबईव्यापार"),
            ("商店 東京", "商店東京"),
        )
        for value, expected in examples:
            with self.subTest(value=value):
                normal_views = normalizer.normalize(value)
                fast_views = fast_normalizer._normalize_one(value)
                self.assertEqual(normal_views["alphanumeric"], expected)
                self.assertEqual(fast_views["alphanumeric"], expected)
                self.assertEqual(normal_views["no_punctuation"].replace(" ", ""), expected)
                self.assertEqual(fast_views["no_punctuation"].replace(" ", ""), expected)

    def test_view_helpers_match_public_helpers(self):
        value = "The École Française, 14 Main Street"
        views = normalizer.normalize(value)

        self.assertEqual(
            normalizer.get_rare_tokens_from_views(views, min_length=6),
            normalizer.get_rare_tokens(value, min_length=6),
        )
        self.assertEqual(
            normalizer.get_sortable_tokens_from_views(views),
            normalizer.get_sortable_tokens(value),
        )
        self.assertEqual(
            normalizer.get_character_ngrams_from_views(views, 3),
            normalizer.get_character_ngrams(value, 3),
        )

    def test_feature_extraction_with_unicode_and_missing_address(self):
        source = pd.Series({
            "entity_id": "S1-1",
            "business_name": "मुंबई व्यापार",
            "business_address": None,
            "country": "India",
        })
        candidate = pd.Series({
            "entity_id": "S2-1",
            "business_name": "मुंबई व्यापार",
            "business_address": None,
            "country": "India",
        })

        features = PairFeatureExtractor().extract_features(source, candidate)
        self.assertEqual(features["name_exact_match"], 1.0)
        self.assertEqual(features["addr_exact_match"], 1.0)
        self.assertEqual(features["country_match"], 1.0)


if __name__ == "__main__":
    unittest.main()
