# Clustering Experiments

This folder tracks experiments on the final graph-to-cluster conversion stage.

## Scope

- backend sweeps: components, agglo, HDBSCAN, Leiden
- threshold, resolution, and density parameter tuning
- singleton and noise handling policy
- merge-vs-split diagnostics
- species-specific clustering defaults

## Typical Questions

- Are ARI losses coming from over-splitting or over-merging?
- Which backend handles each species best?
- Can one backend work for all species, or should routing be per species?

## New Experiment

Copy `../000-template` into a new `NNN-name/` folder and report merge/split diagnostics alongside ARI.
