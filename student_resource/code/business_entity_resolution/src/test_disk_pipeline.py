import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from main_pipeline import EntityResolutionPipeline
from ollama_scorer import OllamaPairScorer


class DiskPipelineTests(unittest.TestCase):
    def _write_tsv(self, path, columns, rows):
        with open(path, "w", encoding="utf-8", newline="") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=columns,
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_sample_inference_streams_candidates_and_matches(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            test_dir = root / "dataset" / "test"
            test_dir.mkdir(parents=True)
            (root / "code" / "business_entity_resolution").mkdir(parents=True)
            columns = [
                "entity_id",
                "business_name",
                "business_address",
                "country",
            ]
            self._write_tsv(
                test_dir / "test_source1.tsv",
                columns,
                [
                    {
                        "entity_id": "S1-1",
                        "business_name": "Acme Hospital",
                        "business_address": "12 Oak Road",
                        "country": "US",
                    },
                    {
                        "entity_id": "S1-2",
                        "business_name": "Zeta No Match",
                        "business_address": "90 Hill Road",
                        "country": "CA",
                    },
                ],
            )
            self._write_tsv(
                test_dir / "test_source2.tsv",
                columns,
                [
                    {
                        "entity_id": "S2-1",
                        "business_name": "Acme Hospital",
                        "business_address": "12 Oak Road",
                        "country": "US",
                    },
                    {
                        "entity_id": "S2-2",
                        "business_name": "Other Company",
                        "business_address": "50 Pine Street",
                        "country": "MX",
                    },
                ],
            )
            self._write_tsv(
                test_dir / "test_source3.tsv",
                columns,
                [
                    {
                        "entity_id": "S3-1",
                        "business_name": "Acme Hosp",
                        "business_address": "12 Oak Rd",
                        "country": "US",
                    }
                ],
            )

            pipeline = EntityResolutionPipeline(str(root))
            pipeline.scorer = OllamaPairScorer()
            pipeline.threshold = 0.7

            def score_candidates(source, candidates, batch_size):
                return [
                    0.95 if candidate["entity_id"] == "S2-1" else 0.1
                    for candidate in candidates
                ]

            with patch.object(
                OllamaPairScorer,
                "check_model_available",
                return_value=None,
            ), patch(
                "main_pipeline.OllamaPairScorer.from_config",
                return_value=pipeline.scorer,
            ), patch.object(
                OllamaPairScorer,
                "score_pairs",
                side_effect=score_candidates,
            ):
                matching_path, candidate_path = pipeline.predict_test(
                    sample_size=2,
                    source_limit=3,
                    batch_size=2,
                    disk_index_path=root / "sample.sqlite",
                )

            with open(matching_path, "r", encoding="utf-8", newline="") as result_file:
                matching_rows = list(csv.DictReader(result_file, delimiter="\t"))
            with open(candidate_path, "r", encoding="utf-8", newline="") as result_file:
                candidate_rows = list(csv.DictReader(result_file, delimiter="\t"))

            self.assertEqual(
                [row["source1_entity_id"] for row in matching_rows],
                ["S1-1", "S1-2"],
            )
            self.assertEqual(matching_rows[0]["matched_entity_ids"], "S2-1")
            self.assertEqual(matching_rows[1]["matched_entity_ids"], "")
            self.assertEqual(
                candidate_rows[0]["candidate_entity_ids"].split(","),
                ["S2-1", "S3-1"],
            )
            self.assertEqual(candidate_rows[1]["candidate_entity_ids"], "")


if __name__ == "__main__":
    unittest.main()
