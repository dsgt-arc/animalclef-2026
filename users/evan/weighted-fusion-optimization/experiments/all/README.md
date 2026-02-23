# All-Dataset Presentation Experiments

This directory contains ten experiment groups for presentation comparisons and targeted follow-up sweeps for AnimalCLEF 2026.

## Experiment Groups

- `001-descriptor-matcher-ari`: descriptor + matcher ablation (wildlife-tools and Kornia channels).
- `002-fusion-wildfusion-vs-weighted`: WildFusion-style averaging vs weighted fusion.
- `003-budget-sweep`: shortlist budget sweep (`retrieval.b` in `5, 10, 20, 50, 100, 300`).
- `004-powell-connectivity-objective-ablation`: compare connectivity-aware vs connectivity-agnostic Powell objective.
- `005-b050-threshold-grid-expansion`: extended agglomerative threshold grid at fixed `b=50`.
- `006-k-vs-all-neighbors-sweep`: evaluate whether `k` adds value beyond `b` and test effective all-neighbor retrieval.
- `007-keypoint-budget-sweep`: 3x3 grid over LightGlue (`local_max_kp`) and Kornia (`kornia_max_kp`) keypoint budgets on top of b300 baseline settings.
- `008-calibration-parameter-sweep`: dataset-specific calibration sweeps over `positive_pairs_per_id`, `hard_negative_ratio`, and `min_pairs_per_channel`.
- `009-kb-upper-coverage-sweep`: high-coverage retrieval tests for `(k,b)=(400,400),(500,300),(500,500)` with `mutual_knn=true`.
- `010-alpha-cap-and-restarts`: fusion cap/restart sweep (`alpha_max=1.0`, optional `num_restarts=8`) with control.

## Run Commands

```bash
sbatch experiments/all/001-descriptor-matcher-ari/train.sbatch
sbatch experiments/all/002-fusion-wildfusion-vs-weighted/train.sbatch
sbatch experiments/all/003-budget-sweep/train.sbatch
sbatch experiments/all/004-powell-connectivity-objective-ablation/train.sbatch
sbatch experiments/all/005-b050-threshold-grid-expansion/train.sbatch
sbatch experiments/all/006-k-vs-all-neighbors-sweep/train.sbatch
sbatch experiments/all/007-keypoint-budget-sweep/train.sbatch
sbatch experiments/all/008-calibration-parameter-sweep/train.sbatch
sbatch experiments/all/009-kb-upper-coverage-sweep/train.sbatch
sbatch experiments/all/010-alpha-cap-and-restarts/train.sbatch
```

## Notes

- These jobs keep `use_ransac_collector: false` for salamander stability.
- Lynx preprocessing keeps `crop_black` enabled.
- `TexasHornedLizards` has no labeled train split, so calibration/validation ARI is expected to be unavailable.
- Most groups run with `data.datasets: []`; `008-calibration-parameter-sweep` intentionally uses dataset-specific single-dataset configs.

## Build a Presentation Table

After runs finish:

```bash
python experiments/all/collect_ari_table.py --root experiments/all --format md
```

For CSV export:

```bash
python experiments/all/collect_ari_table.py --root experiments/all --format csv --output experiments/all/ari_summary.csv
```
