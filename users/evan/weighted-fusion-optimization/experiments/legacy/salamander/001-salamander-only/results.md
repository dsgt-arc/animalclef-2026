# Results: 001-salamander-only

**Date Completed**: 2026-02-20
**Author**: evan

## Executive Summary

This experiment now has two successful full runs on `SalamanderID2025` (`jobs 26365` and `26368`) and one failed rerun (`job 26366`, `AF_UNIX path too long`). The latest successful artifacts in this folder come from `job 26368`.

Quality is still dominated by **over-segmentation** (many singleton clusters), but the pipeline path itself is operational with the shorter temporary-directory setup.

**Verdict**: confirmed (with quality caveats)

## What Was Tested

Hypothesis from `proposal.md`: run the default pipeline on salamanders only to get stable calibration/tuning with lower runtime vs all-dataset runs.

- Dataset: `SalamanderID2025` only.
- Successful runs: `26365`, `26368`.
- Failed rerun: `26366`.

## Quantitative Results (Latest Successful Run: 26368)

### Core Validation Metrics

| Metric | Baseline | Result | Delta |
|--------|----------|--------|-------|
| ARI (selected backend) | N/A (all-dataset baseline is not directly comparable) | 0.3974 | N/A |
| Pairwise F1 | N/A | 0.3978 | N/A |
| B-cubed F1 | N/A | 0.8653 | N/A |
| Pairwise Precision | N/A | 0.8780 | N/A |
| Pairwise Recall | N/A | 0.2571 | N/A |

### Selected Backend / Thresholds

- Selected backend: `agglo`.
- `agglo_threshold=0.10`.
- `cw_edge_threshold=0.70`.
- `ari_cw=0.0218` (Chinese Whispers clearly underperformed here).

### Test Clustering Shape (Diagnostics)

- Test samples: `689`.
- Predicted clusters: `613`.
- Singleton clusters: `560`.
- Clusters with size >= 2: `53`.
- Max cluster size: `5`.

Interpretation: the model is very conservative; most images are isolated into tiny clusters.

## Runtime and Channel Diagnostics

### Runtime Breakdown (26368)

- Calibration stage: `278.5s`.
- Validation stage: `331.7s`.
- Test stage: `386.8s`.
- Local matching (wildlife-tools + Kornia across stages) remains the dominant cost.

### Channel Behavior (26368 diagnostics)

- All configured local channels completed under `use_ransac_collector=false`.
- Fusion heavily collapsed to a single channel (`wt_superpoint_lg ~= 1.0`), with near-zero weights on the others.
- This collapse pattern is consistent with singleton-heavy predictions and is now addressed in code via fusion regularization/bounds.

### Calibration Behavior

- Global isotonic calibration appears highly quantized in validation/test KNN scores (large mass at few values).
- This likely compresses score dynamic range and can make graph construction/thresholding brittle.

## Failure Analysis (Rerun 26366)

`job 26366` failed early in calibration with:

- `OSError: AF_UNIX path too long`

Root cause: `TMPDIR` was set to a long project-local path in `train.sbatch`, and Python multiprocessing resource sharing hit UNIX socket path-length limits.

Additional warnings seen in `26365`:

- frequent `OSError: [Errno 16] Device or resource busy` during multiprocessing temp cleanup.
- these were noisy but non-fatal for the successful run.

## Web-Based Diagnosis vs AnimalCLEF 2025 Winner

Reference: `https://ceur-ws.org/Vol-4038/paper_251.pdf` ("Individual Wildlife Recognition via Hybrid Global-Local Matching and Segmentation-Aware Filtering").

Key points from the winner paper relevant to this experiment:

1. Candidate pruning with top-`B` global shortlist (`B=50`) before expensive local matching.
2. Segmentation-aware preprocessing (especially for salamanders) to suppress background/hand artifacts.
3. Multiple local matcher channels with weighted fusion optimization.
4. Open-set calibration/thresholding tuned per species.

Reported results in that paper reinforce these design choices:

- Salamander GeoMean: `0.735` (Table 4).
- Segmentation contributed a visible gain in their ablation (`0.624` -> `0.639`, Table 3).

What our current pipeline already matches:

- Multi-channel local matching + weighted fusion + isotonic calibration.
- `miewid-msv3` global descriptor.

Main gaps for clustering adaptation:

- No salamander segmentation pipeline is implemented.
- `retrieval.b` and graph density still need objective-aware tuning for clustering (not only ARI).
- Local-channel reliability is sensitive to collector choice (`use_ransac_collector=true` can still fail on salamanders).
- Fusion optimization remains primarily ARI-driven; this can still favor conservative cluster structure with low pairwise recall.

## Potential Changes

### Experiment-Level Changes (Immediate)

- [x] Shorten `TMPDIR` in `experiments/salamander/001-salamander-only/train.sbatch`.
- [ ] Run an ablation with `wt_superpoint_lg` disabled vs enabled to quantify instability cost.
- [x] Set `local.use_ransac_collector=false` in `001-salamander-only` for immediate stability.
- [ ] Increase calibration data density (`positive_pairs_per_id`, `calib_max_total`) and inspect score quantization changes.
- [ ] Run a `retrieval.b` sweep now that top-`B` pruning is active.

### Source-Level Changes (Suggested)

- [x] `src/animalclef_pipeline/retrieval.py` + `src/animalclef_pipeline/main.py`:
      implement use of `cfg.retrieval.b` for top-`B` candidate pruning before local matching (winner-style stage 1).
- [x] `src/animalclef_pipeline/data.py`:
      enforce pair-rich validation subsets by removing identities with fewer than 2 images after calibration exclusion.
- [ ] `src/animalclef_pipeline/local_wildlife_tools.py`:
      replace hard skip on empty RANSAC with fallback path (non-RANSAC collector or alternate matcher) and channel-health diagnostics.
- [ ] `src/animalclef_pipeline/main.py`:
      add fail-fast/alert when critical local channels are absent in all stages.
- [ ] `src/animalclef_pipeline/data.py` (or new preprocessing module):
      add optional dataset-specific segmentation/masking for salamanders before embedding and local matching.
- [x] `src/animalclef_pipeline/fusion.py`:
      add anti-collapse safeguards (alpha bounds, local weight floor, entropy regularization, multi-start Powell).
- [x] `src/animalclef_pipeline/local_kornia.py`:
      enforce DISK keypoint budget by passing `n=kornia_max_kp` to the DISK extractor.
- [ ] `src/animalclef_pipeline/calibration.py`:
      add calibration-collapse checks (too few unique calibrated values) and fallback strategy.

## Artifacts

| Type | Location |
|------|----------|
| Successful run logs | `experiments/salamander/001-salamander-only/artifacts/slurm-26365.out`, `experiments/salamander/001-salamander-only/artifacts/run-26365.log` |
| Latest successful run logs | `experiments/salamander/001-salamander-only/artifacts/slurm-26368.out`, `experiments/salamander/001-salamander-only/artifacts/run-26368.log` |
| Failed rerun logs | `experiments/salamander/001-salamander-only/artifacts/slurm-26366.out`, `experiments/salamander/001-salamander-only/artifacts/run-26366.log` |
| Diagnostics | `experiments/salamander/001-salamander-only/artifacts/SalamanderID2025/diagnostics.json` |
| Cluster assignments | `experiments/salamander/001-salamander-only/artifacts/SalamanderID2025/clusters.csv` |
| Submission | `experiments/salamander/001-salamander-only/artifacts/submission.csv` |
| Job IDs | `26365` (successful), `26368` (latest successful), `26366` (failed rerun) |

## Next Steps

- [ ] Re-run to verify reproducibility after the `TMPDIR` fix.
- [ ] Prioritize salamander segmentation + `retrieval.b` shortlist integration (closest to winner design).
- [ ] Re-run and evaluate not only ARI, but also singleton rate and pairwise recall as first-class diagnostics.

**Leads to**: a focused follow-up experiment for (1) robustness fixes, (2) winner-style preprocessing/shortlisting, and (3) recall-aware clustering optimization.
