# Change: Add dataset selection for WildFusion baselines

## Why

Giraffes and Zebras (GZGC) and WhaleSharkID are part of the WildFusion benchmark suite, but the current pipeline hard-codes WhaleSharkID and writes shared outputs under a single processed directory. We need dataset selection and dataset-scoped outputs to run baselines across multiple datasets reliably.

## What Changes

- Add dataset resolution/alias support for wildlife_datasets (Giraffes and Zebras/GZGC, WhaleSharkID).
- Propagate dataset selection through CLI and Luigi tasks.
- Write processed outputs under a dataset-scoped path.
- Update documentation with new dataset options and download requirements/links.

## Impact

- Affected specs: wildfusion-baseline
- Affected code: users/evan/src/wildfusion_baseline/*, users/evan/wildfusion-baseline-checklist.md
