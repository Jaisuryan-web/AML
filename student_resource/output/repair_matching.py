from pathlib import Path
import re
import csv

src = Path("matching_results.tsv")
dst = Path("matching_results_fixed.tsv")

# Every legitimate S1 ID starts with S1- followed by digits.
s1_pattern = re.compile(r"S1-\d+")

rows = []
duplicates = []
seen = set()

with src.open("r", encoding="utf-8", errors="replace", newline="") as f:
    raw = f.read()

# Remove BOM if present.
raw = raw.lstrip("\ufeff")

lines = raw.splitlines()

if not lines:
    raise RuntimeError("matching_results.tsv is empty")

# Detect whether there is a header.
first = lines[0].strip()
has_header = first.startswith("source1_entity_id")

if has_header:
    data_lines = lines[1:]
else:
    data_lines = lines

for physical_line, line in enumerate(data_lines, start=2 if has_header else 1):
    if not line.strip():
        continue

    # A newline corruption can concatenate multiple S1 records.
    positions = list(s1_pattern.finditer(line))

    if not positions:
        print(f"WARNING: no S1 ID at physical line {physical_line}: {line[:150]}")
        continue

    for j, match in enumerate(positions):
        start = match.start()
        end = positions[j + 1].start() if j + 1 < len(positions) else len(line)

        piece = line[start:end].strip()

        # First TAB is the logical column separator.
        if "\t" in piece:
            s1_id, matched = piece.split("\t", 1)
        else:
            # Handle whitespace-corrupted rows.
            parts = re.split(r"\s+", piece, maxsplit=1)
            s1_id = parts[0]
            matched = parts[1] if len(parts) > 1 else ""

        s1_id = s1_id.strip()
        matched = matched.strip()

        # Remove accidental trailing/leading whitespace.
        if s1_id in seen:
            duplicates.append((s1_id, physical_line, matched))
            continue

        seen.add(s1_id)
        rows.append((s1_id, matched))

with dst.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f, delimiter="\t", lineterminator="\n")
    writer.writerow(["source1_entity_id", "matched_entity_ids"])

    for s1_id, matched in rows:
        writer.writerow([s1_id, matched])

print()
print("=" * 70)
print("REPAIR COMPLETE")
print("=" * 70)
print(f"Input physical lines : {len(lines):,}")
print(f"Output rows          : {len(rows):,}")
print(f"Unique S1 IDs        : {len(seen):,}")
print(f"Duplicates removed   : {len(duplicates):,}")
print(f"Output               : {dst.resolve()}")

if duplicates:
    print()
    print("DUPLICATES:")
    for x in duplicates[:20]:
        print(x)
