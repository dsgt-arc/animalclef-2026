# Change: Add Local Cross-Validation System

## Why

Need local CV that correlates with competition leaderboard to enable model development without relying on public LB. The 2025 competition showed 31%/69% public/private split and species-level variance (especially salamanders) significantly impact final rankings.

## What Changes

- Add `users/anthony/animalclef/` package with CV infrastructure
- Wrap wildlife-datasets BAKS/BAUS metrics and OpenSetSplit
- Create k-fold wrapper for individual-level cross-validation
- Add MegaDescriptor + KNN baseline predictor

## Impact

- Affected specs: None (new capability)
- Affected code: Creates new package in `users/anthony/animalclef/`
