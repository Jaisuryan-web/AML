# Business Entity Resolution - Amazon ML Challenge 2026

This repository contains a complete entity resolution pipeline for matching business records across multiple data sources.

## System Overview

The solution implements a multi-stage pipeline:

1. **Multi-view Normalization**: Preserves multiple text representations without destroying non-ASCII information
2. **Multi-pass Blocking**: Uses 12+ complementary blocking strategies to achieve high candidate recall
3. **Zero-shot Pair Scoring**: A local Ollama model compares blocked candidate pairs
4. **Thresholding**: Configurable confidence threshold for predicted matches

## Requirements

- Python 3.8+
- See `requirements.txt` for dependencies

## Installation

```bash
cd code/business_entity_resolution
pip install -r requirements.txt
```

## Usage

### Full Pipeline (Train + Predict)

```bash
python src/main_pipeline.py --mode full
```

### Training Only

```bash
python src/main_pipeline.py --mode train
```

### Prediction Only

```bash
python src/main_pipeline.py --mode predict
```

`--mode train` saves the zero-shot scorer settings; it does not fine-tune Llama or
train the former LightGBM classifier. `--mode full` saves those settings and then
runs test inference.

The default model is `llama3.1:8b` and Ollama must be running locally. Override its
settings with `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_MATCH_THRESHOLD` (default `0.7`),
`OLLAMA_TIMEOUT_SECONDS` (default `120`), and `OLLAMA_NUM_CTX` (default `2048`).
For example, in PowerShell:

```bash
$env:OLLAMA_MODEL = "llama3.1:8b"
$env:OLLAMA_MATCH_THRESHOLD = "0.7"
$env:OLLAMA_NUM_CTX = "2048"
python src/main_pipeline.py --mode full
```

The blocker now builds a disk-backed SQLite index from the Source-2/3 TSVs rather
than loading the full sources and posting lists into RAM. Candidate pairs are sent
to Ollama in batches (4 by default), but total inference may still be slow. Try a
bounded run first:

```bash
python src/main_pipeline.py --mode predict --sample-size 10 --source-limit 100 --batch-size 4
```

This indexes only the first 100 records of each candidate source and processes 10
Source-1 records. It writes to a separate sample output folder and is not a
submission. To benchmark blocking on real training data without loading Llama:

```bash
python src/benchmark_disk_blocker.py --source-limit 10000 --s1-limit 1000
```

The recall reported by this benchmark is conditional on true target IDs present in
the sampled index, not full-dataset recall. Omit `--sample-size` and `--source-limit`
only for full inference.
Ollama's self-reported confidence is not statistically calibrated, so validate the
threshold on labeled data before relying on predictions.

### Profile Normalization

Compare repeated normalization with normalized-view reuse on a bounded sample of
training Source-2/Source-3 records:

```bash
python src/profile_normalization.py --limit 100000 --chunk-size 5000
```

The profile reads the TSV inputs in chunks and reports elapsed time, throughput,
and process peak working set. It does not build candidate indexes or generate a
submission.

## Output Files

The pipeline generates two submission files in `../../output/`:

1. **matching_results.tsv**: Final entity matches (scored on leaderboard)
2. **candidate_pairs.tsv**: Candidate set from blocking stage

## Validation

Validate submission files before uploading:

```bash
python ../../utils/validate_submission.py \
    --matching ../../output/matching_results.tsv \
    --candidate ../../output/candidate_pairs.tsv \
    --test-dir ../../dataset/test
```

### Recovering an interrupted run

Do not upload a partially written inference file.  If a run stopped after it
wrote some rows, complete the required Source-1 coverage first.  The recovery
tool preserves its existing predictions and writes a blank (singleton)
prediction for every missing test Source-1 ID:

```bash
python src/repair_submission.py \
  --test-source1 ../../dataset/test/test_source1.tsv \
  --matching-input ../../output/matching_results.partial.tsv \
  --matching-output ../../output/matching_results.tsv \
  --candidate-input ../../output/candidate_pairs.partial.tsv \
  --candidate-output ../../output/candidate_pairs.tsv

python ../../utils/validate_submission.py \
  --matching ../../output/matching_results.tsv \
  --candidate ../../output/candidate_pairs.tsv \
  --test-dir ../../dataset/test
```

This fixes submission *format* only.  It does not infer matches for rows that
the scoring job did not process, so resume/complete inference when score quality
matters.

## Architecture Details

### Normalization (normalizer.py)

Generates multiple views of each text field:
- Unicode normalized (NFC)
- Lowercase normalized
- Alphanumeric only
- Token representation
- Digit extraction
- Character n-grams
- Abbreviation expansion

### Blocking (blocker.py)

Multi-pass blocking strategies:
1. Exact normalized name
2. Exact normalized address
3. Name + country
4. Address + country
5. Name prefix/suffix (3-char)
6. Rare name tokens (length ≥ 6)
7. Rare address tokens (length ≥ 6)
8. Name digits
9. Address digits (house numbers, PIN/ZIP)
10. Sorted name tokens (order-invariant)
11. Country-based fallback

**Bucket Control**: Blocks with >5000 members are skipped to prevent explosions while preserving rare high-quality blocks.

### Pair Scoring (ollama_scorer.py)

Each blocker-generated pair is sent to the local Ollama chat API with the business
name, address, and country. The response uses a constrained JSON schema containing a
match decision and its confidence. Confidence in a non-match is inverted to produce
a 0-1 match score; scores at or above the configured threshold are emitted as matches.
This is zero-shot inference: no Llama fine-tuning or LightGBM training is performed.

### Inference

Test inference processes Source-1 records sequentially:
1. Retrieve candidates from blocking indexes
2. Score every candidate pair with Ollama
3. Apply the configured threshold to predict matches
4. Write both output files

## Performance Characteristics

**Scorer setup**: Saves configuration only; no model training or threshold
calibration occurs.

**Test Inference** (1.7M S1 entities):
- Blocking: in-memory index build and streaming candidate generation
- Scoring: one local Ollama request per candidate pair; runtime depends on candidate
  volume and hardware and may be substantially longer than the former LightGBM flow

**Memory**: The blocker index is disk-backed. The loaded Ollama model uses GPU and/or
system memory; inference throughput may be low if it does not fit in available GPU
memory.

## Key Design Decisions

### Why Multi-pass Blocking?
Single blocking keys miss many true matches due to typos, abbreviations, and reordering. Multiple independent blocks achieve >99% candidate recall.

### Why zero-shot Ollama?
It uses the locally available Llama model without fine-tuning or sending records to a
remote service. The trade-off is inference speed and uncalibrated confidence; validate
quality and threshold behavior on labeled training records before relying on scores.

## Reproducibility

Pair-scoring generation uses temperature 0. This does not guarantee identical
outputs across Ollama or model versions.

## Future Improvements

Potential enhancements not implemented due to time/complexity tradeoffs:

1. **Advanced blocking**: TF-IDF/BM25 retrieval, learned embeddings
2. **Cross-validation**: Multiple entity-level folds for robust threshold selection
3. **Ensemble**: Multiple models with different hyperparameters
4. **Score margin logic**: Adaptive thresholds based on top-2 score gap
5. **Country-specific models**: Separate models for US/India/France
6. **Confidence calibration**: Validate the zero-shot confidence threshold on labeled
   records before using it for submissions

## License

This code is provided for the Amazon ML Challenge 2026. Model components use MIT/Apache 2.0 licensed libraries.
