# Salamander Segmentation

One script for the full pipeline: SAM3 prompt → masks → cleanup → YOLO labels.

## Usage

```bash
# Full pipeline (one command)
python scripts/segmentation/segment_salamanders.py \
  --root-dir ~/scratch/animalclef2026 \
  --output-dir experiments/salamander-seg/output \
  --device 0 \
  --positive-prompts salamander "salamander legs" "salamander tail" \
  --negative-prompts background hands grass dirt ground soil

# Quick test (4 images)
python scripts/segmentation/segment_salamanders.py \
  --root-dir ~/scratch/animalclef2026 --limit 4

# SeaTurtle visual QA (offline-friendly if SAM3 is already cached locally)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/segmentation/visualize_dataset_segmentation.py \
  ~/scratch/animalclef2026 \
  --dataset SeaTurtleID2022 \
  --mode sam3_masked_rgb_square_pad_fullframe \
  --n 4 \
  --seg-device 0 \
  --sam3-model-id /home/esmit61/scratch/.cache/huggingface/hub/models--facebook--sam3/snapshots/3c879f39826c281e95690f02c7821c4de09afae7
```

## What it does

1. **Build manifests** — reads `metadata.csv`, filters `SalamanderID2025`, identity-splits train into seg_train/seg_val (80/20)
2. **SAM3 inference** — unions masks from positive prompts and subtracts masks from negative prompts
3. **Clean masks** — morphological open(5) → largest component → close(7) → gaussian blur(σ=3) → re-threshold
4. **Export YOLO** — largest contour → polygon approximation → normalized YOLO `.txt` labels + symlinked images + `salamander_seg.yaml`

## Output structure

```
{output_dir}/
  manifests/
    train_all.csv, test_all.csv, train_seg_train.csv, train_seg_val.csv
  masks/
    train/{image_id}.png
    test/{image_id}.png
  yolo_dataset/
    salamander_seg.yaml
    images/{train,val}/
    labels/{train,val}/
```

## Other scripts

- `run_yolo_train.py` — train YOLO segmentation model from exported dataset
- `predict_yolo_from_results.py` — run YOLO prediction using best checkpoint
- `compare_salamander_ari.py` — ARI comparison across segmentation views
- `visualize_dataset_segmentation.py` — dataset-agnostic visual QA for preprocessing masks; works with the new dataset-aware SAM3 prompt defaults, including `SeaTurtleID2022`
