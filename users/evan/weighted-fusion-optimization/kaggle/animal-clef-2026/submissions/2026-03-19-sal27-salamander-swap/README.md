# SAL-27 Salamander Row Swap

Date: `2026-03-19`

This batch keeps non-Salamander rows fixed and swaps only the `SalamanderID2025` predictions with the reviewed `SAL-27` fold-0 winner:

- Species source: `experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/artifacts/fold_0/005-sal27-squarepad-allkeypoints-geom-agglo-linear-random-dirichlet-1024-sparse/submission.csv`
- Species source metric: fold-0 `ari_selected=0.6145`

## Merged Outputs

| Output | Base submission | Kaggle description |
|------|-----------------|--------------------|
| `baseline-megadescriptor-plus-sal27-rd1024/submission.csv` | `experiments/01-baseline/001-baseline-megadescriptor/artifacts/submission.csv` | `baseline-mega + SAL27 salamander rd1024-sparse (2026-03-19)` |
| `legacy-best-b300-plus-sal27-rd1024/submission.csv` | `experiments/_legacy/kaggle-submission-best-b300/submission.csv` | `best-b300 + SAL27 salamander rd1024-sparse (2026-03-19)` |
| `legacy-best-b300-plus-sal27-powell/submission.csv` | `experiments/_legacy/kaggle-submission-best-b300/submission.csv` | `best-b300 + SAL27 salamander powell (2026-03-19)` |

## Public LB Results

| Base submission | Previous public LB | New public LB | Delta |
|----------------|-------------------:|--------------:|------:|
| `001-baseline-megadescriptor` | `0.13270` | `0.23253` | `+0.09983` |
| `legacy best-b300 dataset-wise merge` | `0.35151` | `0.37995` | `+0.02844` |
| `legacy best-b300 dataset-wise merge` with `SAL-27` Powell | `0.35151` | `0.37579` | `+0.02428` |

## Notes

- Both merged files are full `2409`-row submissions with no `cluster_error_0` placeholders.
- The row swap replaced only the `689` Salamander rows.
- On the stronger `best-b300` base, `rd1024-sparse` beat Powell by `+0.00416` public LB (`0.37995` vs `0.37579`).
- These public-LB gains are useful external evidence, but they do not replace grouped-CV confirmation for working-knowledge updates.
