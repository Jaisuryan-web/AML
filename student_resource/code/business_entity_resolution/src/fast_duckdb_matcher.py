#!/usr/bin/env python3
"""Two-hour, local-only entity-resolution baseline.

This uses DuckDB's out-of-core TSV scans, safe exact normalized blocks, and
string similarity on just those blocks.  It intentionally never sends records
outside the machine and produces one row for every Source-1 ID.
"""
import argparse
from pathlib import Path
import duckdb


def q(path: Path) -> str:
    return str(path).replace("'", "''")


def run(base: Path, split: str, output: Path, validate: bool = False) -> None:
    data = base / "dataset" / split
    db_path = output / f"fast_{split}.duckdb"
    output.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    con.execute("PRAGMA threads=16")
    con.execute("PRAGMA memory_limit='5GB'")
    con.execute(f"PRAGMA temp_directory='{q(output / 'duckdb_tmp')}'")
    con.execute("PRAGMA enable_progress_bar")
    # The dataset contains no embedded tabs/newlines, so DuckDB can stream it.
    for source in ("source1", "source2", "source3"):
        table = source
        file = data / f"{split}_{source}.tsv"
        con.execute(f"DROP TABLE IF EXISTS {table}")
        con.execute(
            f"CREATE TABLE {table} AS SELECT * FROM read_csv('{q(file)}', "
            "delim='\\t', header=true, all_varchar=true)"
        )
    con.execute("DROP TABLE IF EXISTS candidates")
    # Normalization removes case, whitespace and punctuation.  We block on an
    # exact normalized name or address, then score both raw fields; this keeps
    # the candidate volume tractable on a laptop.
    con.execute("""
        CREATE TABLE candidates AS
        WITH s1n AS (
          SELECT entity_id AS s1, business_name AS n1, business_address AS a1, country,
            regexp_replace(lower(business_name), '[^[:alnum:]]', '', 'g') AS nn1,
            regexp_replace(lower(business_address), '[^[:alnum:]]', '', 'g') AS aa1
          FROM source1
        ), cn AS (
          SELECT entity_id AS candidate_id, business_name AS n2, business_address AS a2, country,
            regexp_replace(lower(business_name), '[^[:alnum:]]', '', 'g') AS nn2,
            regexp_replace(lower(business_address), '[^[:alnum:]]', '', 'g') AS aa2
          FROM source2 UNION ALL
          SELECT entity_id, business_name, business_address, country,
            regexp_replace(lower(business_name), '[^[:alnum:]]', '', 'g'),
            regexp_replace(lower(business_address), '[^[:alnum:]]', '', 'g')
          FROM source3
        )
        SELECT s1, candidate_id,
          nn1 = nn2 AS name_exact, aa1 <> '' AND aa1 = aa2 AS address_exact,
          jaro_winkler_similarity(n1, n2) AS name_sim,
          jaro_winkler_similarity(a1, a2) AS address_sim
        FROM s1n JOIN cn USING (country)
        WHERE (nn1 <> '' AND nn1 = nn2) OR (aa1 <> '' AND aa1 = aa2)
    """)
    # Precision-first rule.  An exact normalized field must be corroborated by
    # strong similarity in the other field, except for near-identical names.
    con.execute("DROP TABLE IF EXISTS predictions")
    con.execute("""
        CREATE TABLE predictions AS
        SELECT s1, candidate_id FROM candidates
        WHERE (name_exact AND (address_sim >= 0.70 OR name_sim >= 0.965))
           OR (address_exact AND (name_sim >= 0.78 OR address_sim >= 0.985))
    """)
    match_file = output / ("validation_matching_results.tsv" if validate else "matching_results.tsv")
    cand_file = output / ("validation_candidate_pairs.tsv" if validate else "candidate_pairs.tsv")
    con.execute(f"COPY (SELECT entity_id AS source1_entity_id, coalesce(string_agg(candidate_id, ',' ORDER BY candidate_id), '') AS matched_entity_ids FROM source1 LEFT JOIN predictions ON entity_id=s1 GROUP BY entity_id) TO '{q(match_file)}' (HEADER, DELIMITER '\\t')")
    con.execute(f"COPY (SELECT entity_id AS source1_entity_id, coalesce(string_agg(candidate_id, ',' ORDER BY candidate_id), '') AS candidate_entity_ids FROM source1 LEFT JOIN candidates ON entity_id=s1 GROUP BY entity_id) TO '{q(cand_file)}' (HEADER, DELIMITER '\\t')")
    print(con.execute("SELECT count(*) AS pairs, count(DISTINCT s1) AS covered FROM candidates").fetchall())
    print(con.execute("SELECT count(*) AS matches, count(DISTINCT s1) AS matched_s1 FROM predictions").fetchall())
    print(f"Wrote {match_file} and {cand_file}")
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.base, args.split, args.output, args.split == "train")


if __name__ == "__main__":
    main()
