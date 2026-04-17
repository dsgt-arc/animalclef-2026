## Why

The full AnimalCLEF pipeline is too slow for tight iteration, but the existing smoke jobs are intentionally tiny and no longer tell us enough about the runtime mix of the real pipeline. We need a principled dev benchmark that is small enough to iterate on, still supports ARI-based evaluation for the labeled species, and is anchored against measured 100% timing splits so we do not overfit to a toy workload.

## What Changes

- Add a principled dev-root builder that derives a labeled dev test split from the original train identities for the three known-ID species and includes a deterministic Texas fallback sample for discovery-only runtime coverage.
- Add optional low-overhead timing instrumentation for computationally heavy pipeline operations.
- Add sbatch jobs for dev profiling and full 100% profiling.
- Add autoresearch harness files for benchmarking this workflow through SLURM.

## Success Criteria

- A derived dev root can be created reproducibly from the competition data root.
- The dev benchmark runs through the full Luigi merge path via sbatch and reports ARI on labeled held-out species.
- A full 100% sbatch benchmark records timing splits for heavy operations.
- The benchmark exposes enough metadata to compare dev-vs-full timing shares without cheating on the objective.
