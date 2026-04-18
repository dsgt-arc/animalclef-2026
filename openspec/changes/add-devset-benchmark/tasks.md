## 1. Dev root construction
- [x] 1.1 Add deterministic identity-stratified dev split builder for labeled species.
- [x] 1.2 Add deterministic TexasHornedLizards image-sampling fallback.
- [x] 1.3 Materialize metadata.csv, sample_submission.csv, dev_truth.csv, and manifest.json in a derived root.

## 2. Profiling instrumentation
- [x] 2.1 Add optional timing JSONL writer for heavy pipeline operations.
- [x] 2.2 Instrument feature extraction, retrieval, local matching, pair-model fitting/scoring, clustering, and submission stages.

## 3. SLURM benchmark jobs
- [x] 3.1 Add sbatch dev benchmark job that creates the dev root, runs Luigi merge, and reports ARI.
- [x] 3.2 Add sbatch full-profile job that measures 100% timing splits.
- [x] 3.3 Add autoresearch harness files that submit with sbatch --wait and compare dev-vs-full timing shares.

## 4. Validation
- [x] 4.1 Add unit tests for deterministic dev split logic.
- [x] 4.2 Add unit tests for timing summarization.
