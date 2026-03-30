# Ensemble Experiments

This folder tracks experiments that combine multiple runs, folds, models, or species-specific decisions into a final submission.

## Scope

- fold and seed ensembles
- model and preprocessing ensembles
- consensus clustering and submission merging
- per-species best-run routing
- public-LB sanity checks for final candidates

## Typical Questions

- Does ensembling improve ARI enough to justify complexity?
- Which runs are complementary rather than redundant?
- What is the most stable final submission recipe?

## Current Materialized Proposal

- `001-salamander-baseline-row-merge`: workflow and script for swapping only the `SalamanderID2025` rows from a Salamander-only submission into the fixed full `001-baseline-megadescriptor` submission before Kaggle upload.

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and store merge logic or consensus scripts inside the experiment folder.
