# Master Prompt Implementation Guide

## Overview

This document describes the implementation of the 25-phase master prompt for the Amazon ML Challenge 2026 Business Entity Resolution task.

## Current Status

### In Progress
- **PHASE 1**: Building `blocker_test.pkl` for test S2+S3 (9.97M records)
  - Status: Running (~8% complete, 780K/9.97M records indexed)
  - Estimated time: ~15-20 minutes total
  - The previous build was interrupted during "Converting to sorted NumPy arrays"

### Completed (New Scripts Created)

1. **Enhanced Training Pipeline** (`src/train_lightgbm_pipeline.py`)
   - Implements PHASE 2-11 of master prompt
   - Features:
     - Hard negative mining (3:1 negative ratio)
     - Entity-aware validation split (80/20 S1 entities)
     - Threshold optimization for macro F0.5
     - Fine-grained threshold search (0.50 to 0.9999)
     - LightGBM model with precision-optimized parameters
     - Comprehensive feature extraction (existing `features.py`)

2. **Chunked Inference Pipeline** (`src/chunked_inference.py`)
   - Implements PHASE 11-17 of master prompt
   - Features:
     - Chunked processing (configurable chunk size)
     - Checkpoint-based crash recovery
     - Entity-level decision policy:
       - Score margin analysis
       - Block agreement consideration
       - Multi-match support for high-confidence pairs
       - Singleton handling
     - Output completeness validation
     - Performance report generation

3. **Diagnostic Test Script** (`src/run_diagnostic.py`)
   - Implements PHASE 24 of master prompt
   - Features:
     - 10K diagnostic test
     - 100K diagnostic test
     - Output completeness validation
     - Statistics reporting
     - Support for both disk-backed and in-memory blockers

4. **Master Pipeline Orchestration** (`src/run_master_pipeline.py`)
   - Orchestrates all 25 phases in sequence
   - Features:
     - Automatic phase execution
     - Skip options for completed phases
     - Progress tracking
     - Results summary
     - Error handling

## Implementation Details

### Hard Negative Mining (PHASE 9)

The training pipeline implements hard negative mining by:
- Selecting candidates that are NOT true matches
- Prioritizing negatives with similar names or addresses
- Using a 3:1 negative-to-positive ratio
- Scoring negatives based on name/address similarity

### Entity-Aware Validation Split (PHASE 2)

The pipeline ensures no entity leakage by:
- Splitting at the S1 entity level (not pair level)
- Using 80/20 train/validation split on unique S1 IDs
- All pairs from a given S1 entity stay in the same split

### Threshold Optimization (PHASE 10)

The optimizer tests fine-grained thresholds:
- Range: 0.50, 0.55, 0.60, ..., 0.99, 0.995, 0.997, 0.998, 0.999, 0.9995, 0.9999
- Metric: Macro F0.5 (precision-weighted)
- Reports precision, recall, and F0.5 for each threshold

### Entity-Level Decision Policy (PHASE 11)

The decision policy handles multiple cases:
- **CASE A**: Very high-confidence (>=0.999) → accept
- **CASE B**: High confidence with good margin (>=threshold, margin>=0.1) → accept
- **CASE C**: Moderate scores with block support (>=threshold, blocks>=2) → accept
- **CASE D**: Multiple high-scoring candidates (margin<0.05) → conservative
- **CASE E**: Low maximum score → singleton/no-match
- **Multi-match**: Multiple candidates with score>=0.999 → accept all

### Chunked Inference (PHASE 15-16)

The inference pipeline:
- Processes S1 in configurable chunks (default: 10,000)
- Saves checkpoint after each chunk
- Can resume from last checkpoint if interrupted
- Merges chunk results into final output files

## Usage

### 1. Build Test Blocker (PHASE 1)

```bash
cd c:\Users\admin\OneDrive\Documents\MLC\student_resource\code\business_entity_resolution
python src\build_saved_index.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource" --split test --max-bucket-size 5000
```

This is currently running in the background.

### 2. Train LightGBM Model (PHASE 2-11)

```bash
python src\train_lightgbm_pipeline.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource"
```

This will:
- Build/load training blocker
- Generate candidates
- Evaluate recall
- Generate hard negative pairs
- Entity-aware split
- Train LightGBM
- Optimize threshold for F0.5
- Save model to `lightgbm_model.pkl`

### 3. Run 10K Diagnostic (PHASE 24a)

```bash
python src\run_diagnostic.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource" --sample-size 10000 --model lightgbm_model.pkl --blocker blocker_test.pkl
```

### 4. Run 100K Diagnostic (PHASE 24b)

```bash
python src\run_diagnostic.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource" --sample-size 100000 --model lightgbm_model.pkl --blocker blocker_test.pkl
```

### 5. Run Full Inference (PHASE 25)

```bash
python src\chunked_inference.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource" --model lightgbm_model.pkl --blocker blocker_test.pkl --chunk-size 10000
```

### 6. Run Official Validator (PHASE 21)

```bash
python ..\..\utils\validate_submission.py --matching ..\..\output\matching_results.tsv --candidate ..\..\output\candidate_pairs.tsv --test-dir ..\..\dataset\test
```

### Or Run Complete Pipeline (All Phases)

```bash
python src\run_master_pipeline.py --base "c:\Users\admin\OneDrive\Documents\MLC\student_resource" --run-full
```

Skip options:
- `--skip-blocker`: Skip blocker build if already exists
- `--skip-training`: Skip training if model already exists
- `--skip-10k`: Skip 10K diagnostic
- `--skip-100k`: Skip 100K diagnostic
- `--run-full`: Run full inference (requires all previous steps)

## File Structure

```
code/business_entity_resolution/
├── src/
│   ├── train_lightgbm_pipeline.py      # NEW: Enhanced training with hard negatives
│   ├── chunked_inference.py            # NEW: Chunked inference with checkpointing
│   ├── run_diagnostic.py               # NEW: Diagnostic tests (10K/100K)
│   ├── run_master_pipeline.py          # NEW: Master orchestration script
│   ├── build_saved_index.py            # Blocker build script
│   ├── compact_blocker.py              # In-memory blocker implementation
│   ├── disk_blocker.py                 # Disk-backed blocker
│   ├── features.py                     # Feature extraction
│   ├── normalizer.py                   # Text normalization
│   └── main_pipeline.py                # Legacy pipeline (Ollama-based)
├── blocker_test.pkl                   # Will be created (9.97M records)
├── blocker_train.pkl                   # Will be created (training index)
├── lightgbm_model.pkl                  # Will be created (trained model)
└── IMPLEMENTATION_GUIDE.md            # This file
```

## Key Differences from Legacy Pipeline

The new implementation differs from the existing `main_pipeline.py` in several key ways:

1. **Model Type**: Uses LightGBM instead of zero-shot Ollama
   - Much faster inference
   - Calibrated scores
   - Better precision/recall tradeoff

2. **Training**: Includes hard negative mining
   - Legacy: Random negative sampling
   - New: Strategic hard negatives (similar name/different address, etc.)

3. **Validation**: Entity-aware split
   - Legacy: Random pair split (potential leakage)
   - New: Entity-level split (no leakage)

4. **Threshold Optimization**: Fine-grained search for F0.5
   - Legacy: Coarse threshold search
   - New: 19 thresholds from 0.50 to 0.9999

5. **Decision Policy**: Entity-level with multiple factors
   - Legacy: Simple threshold
   - New: Score margins, block agreement, multi-match support

6. **Inference**: Chunked with checkpointing
   - Legacy: Monolithic (no resume capability)
   - New: Chunked with crash recovery

## Next Steps

1. **Wait for blocker build to complete** (~15-20 minutes)
2. **Run training pipeline** to create LightGBM model
3. **Run 10K diagnostic** to validate setup
4. **Run 100K diagnostic** to validate at scale
5. **Run full inference** with checkpointing
6. **Validate output** with official validator
7. **Review performance report**

## Monitoring Progress

- Blocker build: Check terminal output (currently running)
- Training: Monitor console output for AUC, F0.5 scores
- Diagnostics: Check output statistics and completeness
- Full inference: Check checkpoint files and progress
- Validation: Run validator to verify output format

## Troubleshooting

### Blocker Build Fails
- Delete `blocker_test.pkl.tmp` and restart
- Check available RAM (need ~16GB+)
- Reduce chunk size if memory constrained

### Training Fails
- Check that training data exists in `dataset/train/`
- Verify LightGBM is installed (`pip install lightgbm`)
- Reduce sample size for faster iteration

### Diagnostic Fails
- Verify blocker and model paths are correct
- Check that output directory is writable
- Review error messages for specific issues

### Full Inference Fails
- Use `--resume` flag to continue from checkpoint
- Check available disk space for output files
- Reduce chunk size if memory constrained

## Expected Outputs

1. **blocker_test.pkl** (~5-7 GB): Test blocking index
2. **lightgbm_model.pkl** (~50-200 MB): Trained model
3. **matching_results.tsv** (~50-100 MB): Final predictions
4. **candidate_pairs.tsv** (~100-200 MB): Candidate sets
5. **final_inference_report.txt**: Performance statistics
6. **pipeline_results.json**: Pipeline execution summary

## Success Criteria

The implementation is complete when:
- [x] Enhanced training pipeline script created
- [x] Chunked inference script created
- [x] Diagnostic test script created
- [x] Master orchestration script created
- [ ] blocker_test.pkl successfully built
- [ ] LightGBM model trained with hard negatives
- [ ] Entity-aware validation split implemented
- [ ] Threshold optimized for macro F0.5
- [ ] 10K diagnostic passes
- [ ] 100K diagnostic passes
- [ ] Full inference completes
- [ ] Official validator passes
- [ ] Performance report generated
