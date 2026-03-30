# Lookup + Discovery Experiments

This folder tracks hybrid AnimalCLEF 2026 experiments that first match known identities and then cluster the residual unknown pool.
/
## Scope

- gallery-to-test matching for species with training identities
- known-vs-unknown thresholding
- residual clustering for unmatched images
- merge-back or label propagation from gallery matches
- per-species lookup policies

## Typical Questions

- Does gallery-first assignment beat pure clustering?
- Which species benefit from lookup most?
- How should matched known IDs and discovered clusters be combined?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and separate metrics for known-ID assignment and unknown discovery behavior.
