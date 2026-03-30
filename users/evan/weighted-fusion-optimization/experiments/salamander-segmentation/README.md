# Salamander Segmentation

This experiment directory contains a self-contained workflow for:

1. unpacking the provided Roboflow YOLO26 salamander segmentation export,
2. normalizing it into a clean single-class YOLO segmentation dataset,
3. training and validating a YOLO26 segmentation model, and
4. running that checkpoint on AnimalCLEF 2026 `SalamanderID2025` images with visual QA outputs.

The provided zip export (`My First Project.v1i.yolo26.zip`) contains 874 labeled images:

- `train`: 655 images
- `valid`: 219 images

The raw export declares two classes (`background`, `salamander`), but almost every polygon is labeled as class `1`, with one class `0` polygon. `prepare_dataset.py` collapses all labels to a proper single class:

- class `0`: `salamander`

## Files

- `prepare_dataset.py`: unzip + normalize the Roboflow export
- `train_yolo26.py`: train YOLO26 segmentation and write train/val summaries
- `predict_animalclef.py`: run the trained checkpoint on AnimalCLEF salamander images and build a QA grid
- `train.sbatch`: cluster job for prep + train + val
- `predict_animalclef.sbatch`: cluster job for AnimalCLEF inference
- `proposal.md`: experiment plan
- `results.md`: record metrics, checkpoints, and observations

## Environment

Run from the repo root and keep caches on scratch:

```bash
export UV_PROJECT_ENVIRONMENT=/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv
export UV_CACHE_DIR="${SCRATCH:-$HOME/scratch}/animalclef-2026/.uv-cache"
export XDG_CACHE_HOME="$HOME/scratch/.cache"
export UV_LINK_MODE=clone
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
```

## 1. Prepare The Dataset

This extracts the zip into `data/roboflow_export/` and builds a normalized single-class dataset in `data/yolo26_single_class/`.

```bash
python experiments/salamander-segmentation/prepare_dataset.py
```

Outputs:

- `experiments/salamander-segmentation/data/roboflow_export/`
- `experiments/salamander-segmentation/data/yolo26_single_class/dataset.yaml`
- `experiments/salamander-segmentation/artifacts/dataset_summary.json`

## 2. Train And Validate YOLO26 Segmentation

Default base checkpoint is `weights/yolo26s-seg.pt`, which is symlinked to the repo-level checkpoint during setup when available.

```bash
python experiments/salamander-segmentation/train_yolo26.py \
  --device 0 \
  --epochs 100 \
  --batch 16
```

Key outputs:

- `experiments/salamander-segmentation/artifacts/runs/<run-name>/`
- `experiments/salamander-segmentation/artifacts/runs/<run-name>/weights/best.pt`
- `experiments/salamander-segmentation/artifacts/runs/<run-name>/train_summary.json`
- `experiments/salamander-segmentation/artifacts/latest_train_run.json`

If you want a smaller smoke test first:

```bash
python experiments/salamander-segmentation/train_yolo26.py \
  --device 0 \
  --epochs 3 \
  --batch 8 \
  --name yolo26s-seg-smoke
```

## 3. Predict On AnimalCLEF Salamander Images

This reads `~/scratch/animalclef2026/metadata.csv`, filters `dataset == SalamanderID2025`, and by default predicts on the `test` split (`689` images in local metadata as of 2026-03-10).

```bash
python experiments/salamander-segmentation/predict_animalclef.py \
  --device 0 \
  --split test \
  --qa-sample-size 12
```

Key outputs:

- `experiments/salamander-segmentation/artifacts/animalclef_predictions/<run-name>/`
- `experiments/salamander-segmentation/artifacts/animalclef_predictions/<run-name>/prediction_summary.json`
- `experiments/salamander-segmentation/artifacts/animalclef_predictions/<run-name>/per_image_predictions.csv`
- `experiments/salamander-segmentation/artifacts/animalclef_predictions/<run-name>/qa_grid.jpg`

For a quick smoke test on a small random subset:

```bash
python experiments/salamander-segmentation/predict_animalclef.py \
  --device 0 \
  --split test \
  --limit 24 \
  --qa-sample-size 12
```

## Cluster Runs

Train:

```bash
sbatch experiments/salamander-segmentation/train.sbatch
```

Predict:

```bash
sbatch experiments/salamander-segmentation/predict_animalclef.sbatch
```

## Validation Metrics

`train_yolo26.py` runs an explicit post-train validation pass unless `--skip-val` is set. The saved summary includes the Ultralytics metrics dictionary when available, typically including mask mAP fields such as:

- `metrics/precision(B)`
- `metrics/recall(B)`
- `metrics/mAP50(B)`
- `metrics/mAP50-95(B)`
- `metrics/precision(M)`
- `metrics/recall(M)`
- `metrics/mAP50(M)`
- `metrics/mAP50-95(M)`

Use `results.md` to record the final best checkpoint and the validation numbers you decide to compare.
