# SeaTurtle Experiments

This directory groups SeaTurtle-focused runs.

- `001-seaturtle-only`: baseline SeaTurtle-only pipeline run.
- `002-b-sweep`: sweep over shortlist size `retrieval.b` with RANSAC collector disabled.
- `003-kornia-ablation`: ablation to test whether Kornia channels improve clustering/re-identification.
- `004-fusion-ablation`: compare learned bagging fusion vs WildFusion-style averaging.
- `005-retrieval-graph-sweep`: retrieval coverage sweep over `b`, `k`, and mutual vs union KNN.
- `006-keypoint-sweep`: local matcher keypoint-budget sweep.
- `007-calibration-density-sweep`: isotonic calibration density sweep.
- `008-channel-dependence-ablation`: channel-family ablation and dependence checks.
- `009-global-ensemble-sweep`: global-model diversity sweep (`miew`, `mega`, `miew+mega`).
- `010-tta-hflip-sweep`: global horizontal-flip TTA sweep.

## Quick start

- Single run: `sbatch experiments/seaturtle/001-seaturtle-only/train.sbatch`
- B sweep: `sbatch experiments/seaturtle/002-b-sweep/train.sbatch`
- Kornia ablation sweep: `sbatch experiments/seaturtle/003-kornia-ablation/train.sbatch`
- Fusion ablation sweep: `sbatch experiments/seaturtle/004-fusion-ablation/train.sbatch`
- Retrieval graph sweep: `sbatch experiments/seaturtle/005-retrieval-graph-sweep/train.sbatch`
- Keypoint sweep: `sbatch experiments/seaturtle/006-keypoint-sweep/train.sbatch`
- Calibration density sweep: `sbatch experiments/seaturtle/007-calibration-density-sweep/train.sbatch`
- Channel dependence sweep: `sbatch experiments/seaturtle/008-channel-dependence-ablation/train.sbatch`
- Global ensemble sweep: `sbatch experiments/seaturtle/009-global-ensemble-sweep/train.sbatch`
- TTA hflip sweep: `sbatch experiments/seaturtle/010-tta-hflip-sweep/train.sbatch`
