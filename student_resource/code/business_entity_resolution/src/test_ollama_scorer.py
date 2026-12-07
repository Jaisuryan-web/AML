import json
import unittest
from unittest.mock import MagicMock, patch

from ollama_scorer import OllamaPairScorer


class OllamaPairScorerTests(unittest.TestCase):
    def _mock_response(self, payload):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode("utf-8")
        return response

    def test_score_pair_returns_match_confidence(self):
        scorer = OllamaPairScorer(model="llama3.1:8b", threshold=0.7)
        payload = {
            "message": {
                "content": json.dumps(
                    {
                        "match": True,
                        "confidence": 0.91,
                        "reason": "Name and address agree.",
                    }
                )
            }
        }

        with patch(
            "ollama_scorer.urlopen", return_value=self._mock_response(payload)
        ) as open_url:
            score = scorer.score_pair(
                {
                    "business_name": "Northwind Ltd",
                    "business_address": "1 Main Street",
                    "country": "US",
                },
                {
                    "business_name": "Northwind Limited",
                    "business_address": "1 Main St",
                    "country": "US",
                },
            )

        self.assertEqual(score, 0.91)
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost:11434/api/chat")
        request_payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request_payload["model"], "llama3.1:8b")
        self.assertEqual(request_payload["options"]["temperature"], 0)
        self.assertEqual(request_payload["options"]["num_ctx"], 2048)

    def test_score_pair_inverts_non_match_confidence(self):
        scorer = OllamaPairScorer()
        payload = {
            "message": {
                "content": json.dumps(
                    {
                        "match": False,
                        "confidence": 0.9,
                        "reason": "The addresses differ.",
                    }
                )
            }
        }
        with patch(
            "ollama_scorer.urlopen", return_value=self._mock_response(payload)
        ):
            self.assertAlmostEqual(
                scorer.score_pair({"business_name": "A"}, {"business_name": "B"}),
                0.1,
            )

    def test_score_pair_rejects_malformed_classification(self):
        scorer = OllamaPairScorer()
        payload = {
            "message": {
                "content": json.dumps({"match": "yes", "confidence": 0.9})
            }
        }
        with patch(
            "ollama_scorer.urlopen",
            return_value=self._mock_response(payload),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid field types"):
                scorer.score_pair({}, {})

    def test_threshold_must_be_between_zero_and_one(self):
        with self.assertRaisesRegex(ValueError, "threshold"):
            OllamaPairScorer(threshold=1.1)
        with self.assertRaisesRegex(ValueError, "num_ctx"):
            OllamaPairScorer(num_ctx=0)

    def test_model_availability_check_accepts_installed_model(self):
        scorer = OllamaPairScorer(model="llama3.1:8b")
        with patch(
            "ollama_scorer.urlopen",
            return_value=self._mock_response(
                {"models": [{"name": "llama3.1:8b"}, {"name": "llama3.2:latest"}]}
            ),
        ):
            scorer.check_model_available()

    def test_model_availability_check_rejects_missing_model(self):
        scorer = OllamaPairScorer(model="missing-model")
        with patch(
            "ollama_scorer.urlopen",
            return_value=self._mock_response({"models": [{"name": "llama3.1:8b"}]}),
        ):
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                scorer.check_model_available()

    def test_score_pairs_batches_requests_and_preserves_pair_order(self):
        scorer = OllamaPairScorer()
        first_batch = {
            "message": {
                "content": json.dumps(
                    {
                        "classifications": [
                            {"pair_index": 1, "match": False, "confidence": 0.8},
                            {"pair_index": 0, "match": True, "confidence": 0.95},
                        ]
                    }
                )
            }
        }
        second_batch = {
            "message": {
                "content": json.dumps(
                    {
                        "classifications": [
                            {"pair_index": 0, "match": False, "confidence": 0.7}
                        ]
                    }
                )
            }
        }
        candidates = [
            {"business_name": "A"},
            {"business_name": "B"},
            {"business_name": "C"},
        ]

        with patch(
            "ollama_scorer.urlopen",
            side_effect=[
                self._mock_response(first_batch),
                self._mock_response(second_batch),
            ],
        ) as open_url:
            scores = scorer.score_pairs(
                {"business_name": "Source"},
                candidates,
                batch_size=2,
            )

        for score, expected in zip(scores, [0.95, 0.2, 0.3]):
            self.assertAlmostEqual(score, expected)
        self.assertEqual(open_url.call_count, 2)
        first_request = json.loads(open_url.call_args_list[0].args[0].data)
        first_user_content = json.loads(first_request["messages"][1]["content"])
        self.assertEqual(len(first_user_content["pairs"]), 2)

    def test_score_pairs_rejects_missing_classifications(self):
        scorer = OllamaPairScorer()
        response = {
            "message": {
                "content": json.dumps(
                    {"classifications": [{"pair_index": 0, "match": True, "confidence": 0.9}]}
                )
            }
        }
        with patch(
            "ollama_scorer.urlopen",
            return_value=self._mock_response(response),
        ):
            with self.assertRaisesRegex(RuntimeError, "classify every candidate"):
                scorer.score_pairs(
                    {"business_name": "Source"},
                    [{"business_name": "A"}, {"business_name": "B"}],
                    batch_size=2,
                )


if __name__ == "__main__":
    unittest.main()
