## Why

Issue #7 needs a cheap, honest inner loop for tuning clustering / attachment thresholds on the principled dev benchmark without rerunning the full feature-extraction and matching pipeline for every candidate.

## What Changes

- Add a cached threshold-sweep evaluator that reuses fixed dev-root `scored_pairs.parquet` artifacts and reruns only clustering, known-identity attachment, and submission/ARI evaluation.
- Add a CPU sbatch job wrapper so experiments run on compute nodes instead of the login node.
- Record sweep results in an append-only machine-readable table (JSONL or CSV), including config values, ARI, and sweep runtime.

## Success Criteria

- A baseline production-config candidate can be reevaluated from cached dev artifacts with the same ARI as the tracked anchor.
- The workflow is invokable through `sbatch --wait` and emits structured `METRIC` lines for autoresearch.
- Sweep outputs persist under the tracking area for easy comparison over time.
- The workflow keeps the benchmark honest by using a fixed dev root and unchanged clustering/submission logic.
