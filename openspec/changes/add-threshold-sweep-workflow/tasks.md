## 1. Cached threshold evaluator
- [x] 1.1 Add helper(s) to load cached dev artifacts and reevaluate clustering / attachment candidates.
- [x] 1.2 Reuse existing submission + ARI logic so threshold sweeps stay faithful to production behaviour.
- [x] 1.3 Support append-only JSONL/CSV result tables with config values, ARI, and runtime.

## 2. CLI and sbatch orchestration
- [x] 2.1 Add a CLI entrypoint for cached threshold sweeps.
- [x] 2.2 Add a CPU sbatch job wrapper for running sweeps off the login node.
- [x] 2.3 Wire the autoresearch harness to submit sweeps via `sbatch --wait`.

## 3. Validation
- [x] 3.1 Add unit tests for candidate loading / config merging / result serialization.
- [x] 3.2 Reproduce the tracked production-config dev ARI from cached artifacts as the baseline.
