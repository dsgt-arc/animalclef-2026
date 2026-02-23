# Proposal: 007-calibration-density-sweep

**Status**: proposed
**Created**: 2026-02-21
**Author**: evan

## Hypothesis

Increasing calibration supervision density (`positive_pairs_per_id` and calibration subset size) will stabilize isotonic calibration and improve recall-heavy metrics.

## Background

This sweep checks whether denser calibration improves already-strong SeaTurtle signal and fusion stability. This sweep tests denser calibration settings.

## Method

### Sweep Settings

1. `p08-c420` (baseline)
2. `p16-c420`
3. `p16-c600`
4. `p24-c800`

Where `pXX` is `calibration.positive_pairs_per_id` and `cYYY` is `dataset_caps.SeaTurtleID2022.calib_max_total`.

## Evaluation

Primary: ARI, pairwise recall, singleton count.

Secondary: channel weight entropy and run-to-run stability.
