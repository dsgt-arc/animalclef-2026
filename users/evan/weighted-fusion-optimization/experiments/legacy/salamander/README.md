# Salamander Experiments

This directory groups salamander-focused runs.

- `001-salamander-only`: baseline salamander-only pipeline run.
- `002-b-sweep`: sweep over shortlist size `retrieval.b` with RANSAC collector disabled.
- `003-kornia-ablation`: ablation to test whether Kornia channels improve clustering/re-identification.
- `004-fusion-ablation`: compare learned bagging fusion vs WildFusion-style averaging.
- `005-retrieval-graph-sweep`: retrieval coverage sweep over `b`, `k`, and mutual vs union KNN.
- `006-keypoint-sweep`: local matcher keypoint-budget sweep.
- `007-calibration-density-sweep`: isotonic calibration density sweep.
- `008-channel-dependence-ablation`: channel-family ablation and dependence checks.
- `009-global-ensemble-sweep`: global-model diversity sweep (`miew`, `mega`, `miew+mega`).
- `010-tta-hflip-sweep`: global horizontal-flip TTA sweep.
- `011-agglo-only-fast-run`: single quick salamander run with `agglo` only and reduced budgets.

## Quick start

- Single run: `sbatch experiments/salamander/001-salamander-only/train.sbatch`
- B sweep: `sbatch experiments/salamander/002-b-sweep/train.sbatch`
- Kornia ablation sweep: `sbatch experiments/salamander/003-kornia-ablation/train.sbatch`
- Fusion ablation sweep: `sbatch experiments/salamander/004-fusion-ablation/train.sbatch`
- Retrieval graph sweep: `sbatch experiments/salamander/005-retrieval-graph-sweep/train.sbatch`
- Keypoint sweep: `sbatch experiments/salamander/006-keypoint-sweep/train.sbatch`
- Calibration density sweep: `sbatch experiments/salamander/007-calibration-density-sweep/train.sbatch`
- Channel dependence sweep: `sbatch experiments/salamander/008-channel-dependence-ablation/train.sbatch`
- Global ensemble sweep: `sbatch experiments/salamander/009-global-ensemble-sweep/train.sbatch`
- TTA hflip sweep: `sbatch experiments/salamander/010-tta-hflip-sweep/train.sbatch`
- Agglo-only fast run: `sbatch experiments/salamander/011-agglo-only-fast-run/train.sbatch`

## Connectivity-aware clustering (plain English)

- The cluster step only merges images that are connected in the retrieval KNN graph.
- Before this, agglomerative clustering could compare all image pairs, including pairs we never shortlisted or locally verified.
- This keeps clustering decisions aligned with retrieval/local evidence and usually reduces unstable random merges.
