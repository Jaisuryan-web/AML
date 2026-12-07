import csv
import tempfile
import unittest
from pathlib import Path

from disk_blocker import DiskBackedBlocker


class DiskBackedBlockerTests(unittest.TestCase):
    def _write_source(self, path, rows):
        with open(path, "w", encoding="utf-8", newline="") as source_file:
            writer = csv.DictWriter(
                source_file,
                fieldnames=[
                    "entity_id",
                    "business_name",
                    "business_address",
                    "country",
                ],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_build_retrieve_and_fetch_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source2 = root / "source2.tsv"
            source3 = root / "source3.tsv"
            self._write_source(
                source2,
                [
                    {
                        "entity_id": "S2-1",
                        "business_name": "Acme Hospital",
                        "business_address": "12 Oak Road",
                        "country": "US",
                    },
                    {
                        "entity_id": "S2-2",
                        "business_name": "Beta Market",
                        "business_address": "50 Pine Street",
                        "country": "CA",
                    },
                ],
            )
            self._write_source(
                source3,
                [
                    {
                        "entity_id": "S3-1",
                        "business_name": "Acme Hosp",
                        "business_address": "12 Oak Rd",
                        "country": "US",
                    }
                ],
            )

            blocker = DiskBackedBlocker(root / "index.sqlite")
            blocker.build_from_tsv([source2, source3], chunk_rows=1)
            try:
                candidates = blocker.retrieve_candidates(
                    {
                        "business_name": "Acme Hospital",
                        "business_address": "12 Oak Road",
                        "country": "US",
                    }
                )
                self.assertEqual(candidates, ["S2-1", "S3-1"])
                records = blocker.get_records(candidates)
                self.assertEqual(records["S3-1"]["business_name"], "Acme Hosp")
                self.assertIsNotNone(blocker.index_hash)
            finally:
                blocker.close()

            reused = DiskBackedBlocker(root / "index.sqlite")
            reused.build_from_tsv([source2, source3], chunk_rows=2)
            try:
                self.assertEqual(reused.retrieve_candidates({"business_name": "Acme Hospital"}), candidates)
            finally:
                reused.close()

    def test_source_limit_is_applied_to_each_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.tsv"
            self._write_source(
                source,
                [
                    {
                        "entity_id": f"S2-{index}",
                        "business_name": f"Business {index}",
                        "business_address": f"{index} Main Road",
                        "country": "US",
                    }
                    for index in range(3)
                ],
            )
            blocker = DiskBackedBlocker(root / "sample.sqlite")
            blocker.build_from_tsv([source], row_limit_per_source=2)
            try:
                rows = blocker.connection.execute(
                    "SELECT COUNT(*) FROM records"
                ).fetchone()
                self.assertEqual(rows[0], 2)
            finally:
                blocker.close()

    def test_stale_index_is_not_silently_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.tsv"
            self._write_source(
                source,
                [{
                    "entity_id": "S2-1",
                    "business_name": "First",
                    "business_address": "1 Road",
                    "country": "US",
                }],
            )
            index_path = root / "index.sqlite"
            blocker = DiskBackedBlocker(index_path)
            blocker.build_from_tsv([source])
            blocker.close()
            self._write_source(
                source,
                [{
                    "entity_id": "S2-2",
                    "business_name": "Second",
                    "business_address": "2 Road",
                    "country": "US",
                }],
            )
            with self.assertRaisesRegex(RuntimeError, "different source files"):
                DiskBackedBlocker(index_path).build_from_tsv([source])


if __name__ == "__main__":
    unittest.main()
