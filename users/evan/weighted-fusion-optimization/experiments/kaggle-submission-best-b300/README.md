# Kaggle Submission: Best Params (b300)

This directory pins the best full-dataset configuration from `experiments/all/` and includes a ready-to-upload Kaggle file.

## Selected Configuration

- Source run: `experiments/all/003-budget-sweep/artifacts/b300`
- Source config: `experiments/all/003-budget-sweep/configs/b300.yaml`
- Pinned config here: `experiments/kaggle-submission-best-b300/config.yaml`

Key params:

- `global.primary_model: miewid-msv3`
- `retrieval.k: 300`
- `retrieval.b: 300`
- `retrieval.mutual_knn: true`
- `local.wildlife_tools_channels: [wt_superpoint_lg, wt_aliked_lg, wt_disk_lg]`
- `local.kornia_channels: [kornia_keynet_adalam, kornia_disk_adalam]`
- `fusion.method: powell_linear`
- `local.use_ransac_collector: false`

## Validation Summary (from source run)

- Macro ARI (Lynx + Salamander + SeaTurtle): `0.4988`
- Lynx ARI: `0.3624`
- Salamander ARI: `0.3888`
- SeaTurtle ARI: `0.7452`

## Kaggle Upload File

- `experiments/kaggle-submission-best-b300/submission.csv`

## Re-run Command

```bash
uv run python -m animalclef_pipeline.main \
  --config experiments/kaggle-submission-best-b300/config.yaml \
  --output-dir experiments/kaggle-submission-best-b300/artifacts
```
