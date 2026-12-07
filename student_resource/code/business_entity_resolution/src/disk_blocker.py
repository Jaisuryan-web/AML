"""Disk-backed multi-pass blocking for datasets that exceed available RAM."""

import csv
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from normalizer import normalizer


class DiskBackedBlocker:
    """Store blocking postings and candidate records in a SQLite database."""

    _schema_version = 1

    def __init__(self, database_path: Path, max_bucket_size: int = 5000):
        if max_bucket_size < 1:
            raise ValueError("max_bucket_size must be positive")
        self.database_path = Path(database_path)
        self.max_bucket_size = max_bucket_size
        self.index_hash: Optional[str] = None
        self.connection: Optional[sqlite3.Connection] = None

    @staticmethod
    def _source_fingerprint(
        source_paths: Sequence[Path],
        row_limit_per_source: Optional[int],
    ) -> str:
        files = []
        for source_path in source_paths:
            path = Path(source_path).resolve()
            stat = path.stat()
            files.append({
                "path": str(path),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            })
        fingerprint = json.dumps(
            {
                "files": files,
                "row_limit_per_source": row_limit_per_source,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()

    def build_from_tsv(
        self,
        source_paths: Sequence[Path],
        chunk_rows: int = 5000,
        row_limit_per_source: Optional[int] = None,
    ) -> "DiskBackedBlocker":
        """Stream source TSVs into a temporary SQLite index, then publish it."""
        if chunk_rows < 1:
            raise ValueError("chunk_rows must be positive")
        if row_limit_per_source is not None and row_limit_per_source < 1:
            raise ValueError("row_limit_per_source must be positive")
        source_paths = [Path(path) for path in source_paths]
        if not source_paths:
            raise ValueError("at least one source TSV is required")

        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        fingerprint = self._source_fingerprint(source_paths, row_limit_per_source)
        staging_path = self.database_path.with_name(
            self.database_path.name + ".building"
        )

        if self.database_path.exists():
            self._open_existing(fingerprint)
            return self
        if staging_path.exists():
            raise RuntimeError(
                f"Incomplete staging index exists at {staging_path}; "
                "remove or move that specific file before rebuilding."
            )

        connection = sqlite3.connect(str(staging_path))
        self.connection = connection
        try:
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-65536")
            connection.executescript(
                """
                CREATE TABLE metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE records (
                    entity_id TEXT PRIMARY KEY,
                    business_name TEXT NOT NULL,
                    business_address TEXT NOT NULL,
                    country TEXT NOT NULL
                ) WITHOUT ROWID;
                CREATE TABLE postings (
                    strategy TEXT NOT NULL,
                    block_key TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    PRIMARY KEY (strategy, block_key, entity_id)
                ) WITHOUT ROWID;
                CREATE TABLE block_sizes (
                    strategy TEXT NOT NULL,
                    block_key TEXT NOT NULL,
                    record_count INTEGER NOT NULL,
                    PRIMARY KEY (strategy, block_key)
                ) WITHOUT ROWID;
                """
            )

            connection.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)",
                [
                    ("source_fingerprint", fingerprint),
                    ("max_bucket_size", str(self.max_bucket_size)),
                    ("schema_version", str(self._schema_version)),
                    ("status", "building"),
                ],
            )

            record_rows = []
            posting_rows = []
            indexed = 0
            for source_path in source_paths:
                print(f"Indexing {source_path.name} into SQLite...")
                with open(source_path, "r", encoding="utf-8", newline="") as source_file:
                    reader = csv.DictReader(source_file, delimiter="\t")
                    required_columns = {
                        "entity_id",
                        "business_name",
                        "business_address",
                        "country",
                    }
                    if not required_columns.issubset(reader.fieldnames or []):
                        raise ValueError(
                            f"{source_path} must contain columns "
                            f"{sorted(required_columns)}"
                        )

                    for source_row, row in enumerate(reader, start=1):
                        if (
                            row_limit_per_source is not None
                            and source_row > row_limit_per_source
                        ):
                            break
                        entity_id = self._text(row.get("entity_id"))
                        if not entity_id:
                            raise ValueError(
                                f"Blank entity_id in {source_path} at data row {source_row}"
                            )
                        name = self._text(row.get("business_name"))
                        address = self._text(row.get("business_address"))
                        country = self._text(row.get("country"))
                        record_rows.append((entity_id, name, address, country))
                        posting_rows.extend(
                            (strategy, key, entity_id)
                            for strategy, key in self._record_keys(name, address, country)
                        )
                        indexed += 1

                        if len(record_rows) >= chunk_rows:
                            self._flush(connection, record_rows, posting_rows)
                            record_rows.clear()
                            posting_rows.clear()

            self._flush(connection, record_rows, posting_rows)
            connection.execute(
                """
                INSERT INTO block_sizes(strategy, block_key, record_count)
                SELECT strategy, block_key, COUNT(*)
                FROM postings
                GROUP BY strategy, block_key
                """
            )
            connection.execute(
                "UPDATE metadata SET value = 'complete' WHERE key = 'status'"
            )
            connection.commit()
            self.index_hash = hashlib.sha256(
                f"{fingerprint}:{self.max_bucket_size}:{self._schema_version}".encode("utf-8")
            ).hexdigest()
            connection.execute(
                "INSERT INTO metadata(key, value) VALUES ('index_hash', ?)",
                (self.index_hash,),
            )
            connection.commit()
            connection.close()
            self.connection = None
            os.replace(staging_path, self.database_path)
        except Exception:
            connection.close()
            self.connection = None
            raise

        self._open_existing(fingerprint)
        print(f"Indexed {indexed:,} source records into {self.database_path}")
        return self

    @staticmethod
    def _flush(connection, record_rows, posting_rows):
        if record_rows:
            connection.executemany(
                """
                INSERT INTO records(entity_id, business_name, business_address, country)
                VALUES (?, ?, ?, ?)
                """,
                record_rows,
            )
        if posting_rows:
            connection.executemany(
                """
                INSERT OR IGNORE INTO postings(strategy, block_key, entity_id)
                VALUES (?, ?, ?)
                """,
                posting_rows,
            )
        connection.commit()

    def _open_existing(self, expected_fingerprint: str):
        connection = sqlite3.connect(str(self.database_path))
        try:
            metadata = dict(connection.execute("SELECT key, value FROM metadata"))
        except sqlite3.Error as error:
            connection.close()
            raise RuntimeError(
                f"Index at {self.database_path} is not a valid disk blocker database"
            ) from error

        if metadata.get("status") != "complete":
            connection.close()
            raise RuntimeError(f"Index at {self.database_path} is incomplete")
        if metadata.get("schema_version") != str(self._schema_version):
            connection.close()
            raise RuntimeError(f"Index at {self.database_path} has an unsupported schema")
        if metadata.get("source_fingerprint") != expected_fingerprint:
            connection.close()
            raise RuntimeError(
                f"Index at {self.database_path} was built from different source files"
            )
        if metadata.get("max_bucket_size") != str(self.max_bucket_size):
            connection.close()
            raise RuntimeError(
                f"Index at {self.database_path} uses a different max_bucket_size"
            )
        self.connection = connection
        self.index_hash = metadata["index_hash"]

    @staticmethod
    def _text(value) -> str:
        return "" if value is None else str(value).strip()

    @staticmethod
    def _record_keys(name: str, address: str, country: str):
        name_views = normalizer.normalize(name)
        address_views = normalizer.normalize(address)
        keys = set()

        def add(strategy, key):
            if key:
                keys.add((strategy, key))

        add("exact_name", name_views["alphanumeric"])
        add("exact_address", address_views["alphanumeric"])
        add(
            "name_country",
            f"{name_views['alphanumeric']}#{country}"
            if name_views["alphanumeric"] and country
            else "",
        )
        add(
            "address_country",
            f"{address_views['alphanumeric']}#{country}"
            if address_views["alphanumeric"] and country
            else "",
        )
        add("name_prefix_3", name_views["prefix_3"])
        add("name_suffix_3", name_views["suffix_3"])
        add("addr_prefix_3", address_views["prefix_3"])
        for token in normalizer.get_rare_tokens_from_views(name_views, min_length=6):
            add("rare_name_token", f"name_token:{token}")
        for token in normalizer.get_rare_tokens_from_views(address_views, min_length=6):
            add("rare_addr_token", f"addr_token:{token}")
        add("name_digits", name_views["digits"])
        add("addr_digits", address_views["digits"])
        add("sorted_name_tokens", " ".join(sorted(name_views["tokens"])))
        add("country", country)
        return keys

    def _require_connection(self) -> sqlite3.Connection:
        if self.connection is None:
            raise RuntimeError("Disk blocker index has not been built or loaded")
        return self.connection

    def retrieve_candidates(self, record: Mapping) -> List[str]:
        """Return sorted candidate IDs using the same bucket rules as the in-memory blocker."""
        name = self._text(record.get("business_name"))
        address = self._text(record.get("business_address"))
        country = self._text(record.get("country"))
        candidate_ids = set()

        for strategy, key in self._record_keys(name, address, country):
            if strategy == "country":
                continue
            candidate_ids.update(self._lookup(strategy, key))

        if not candidate_ids and country:
            candidate_ids.update(self._lookup("country", country))
        return sorted(candidate_ids)

    def _lookup(self, strategy: str, key: str) -> List[str]:
        connection = self._require_connection()
        size = connection.execute(
            """
            SELECT record_count FROM block_sizes
            WHERE strategy = ? AND block_key = ?
            """,
            (strategy, key),
        ).fetchone()
        if size is None or size[0] > self.max_bucket_size:
            return []
        rows = connection.execute(
            """
            SELECT entity_id FROM postings
            WHERE strategy = ? AND block_key = ?
            ORDER BY entity_id
            """,
            (strategy, key),
        )
        return [row[0] for row in rows]

    def get_records(self, entity_ids: Iterable[str]) -> Dict[str, Dict[str, str]]:
        """Fetch original candidate fields in bounded SQL parameter batches."""
        connection = self._require_connection()
        result = {}
        ids = list(entity_ids)
        for start in range(0, len(ids), 900):
            batch = ids[start : start + 900]
            placeholders = ",".join("?" for _ in batch)
            rows = connection.execute(
                f"""
                SELECT entity_id, business_name, business_address, country
                FROM records WHERE entity_id IN ({placeholders})
                """,
                batch,
            )
            result.update(
                (
                    entity_id,
                    {
                        "entity_id": entity_id,
                        "business_name": name,
                        "business_address": address,
                        "country": country,
                    },
                )
                for entity_id, name, address, country in rows
            )
        return result

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
