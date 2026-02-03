# Change: Replace Giraffes dataset with Giraffes and Zebras (GZGC) in WildFusion baseline

## Why

The WildFusion baseline currently references the standalone Giraffes dataset, but we now standardize on the Giraffes and Zebras (Great Zebra and Giraffe Count and ID, GZGC) dataset stored under `data/gzgc/`. Updating dataset selection and documentation avoids confusion and keeps baseline runs aligned with the available COCO data.

## What Changes

- Swap dataset alias resolution from Giraffes to Giraffes and Zebras (GiraffeZebraID/GZGC), including `gzgc`-style aliases.
- Update CLI help text, example commands, and baseline docs/templates to reference Giraffes and Zebras (GZGC) instead of Giraffes.
- Point dataset guidance to the GZGC reference document for download and structure details.

## Impact

- Affected specs: wildfusion-baseline
- Affected code: `users/evan/src/wildfusion_baseline/dataset_registry.py`, `users/evan/src/wildfusion_baseline/cli/*.py`, `users/evan/src/wildfusion_baseline/__main__.py`
- Affected docs/templates: `users/evan/README.md`, `users/evan/wildfusion-baseline-checklist.md`, `users/evan/experiments/000-template/*`
