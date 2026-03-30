# Preprocessing Experiments

This folder tracks preprocessing focused ablations.

## Active Experiments

- `001-megadescriptor-tta-hflip-sweep`: tests embedding TTA variants (`tta-off`, `tta-hflip`, `tta-hflip-vflip`) using the A0 MegaDescriptor global-only setup.
- `002-lynx-crop-black-ablation`: tests Lynx-only `crop_black` preprocessing against a raw control while holding the same A0 MegaDescriptor global-only setup.
- `003-salamander-sam3-mask-crop-ablation`: tests Salamander-only SAM3 masked preprocessing across raw, direct masked resize, crop-to-mask square-pad, and full-frame square-pad variants.
- `004-salamander-sam3-text-box-ablation`: tests Salamander-only SAM3 preprocessing (`sam3_mask_crop`) using the fixed `salamander-seg/01-masks` prompt/cleanup profile against a raw control.
- `005-salamander-spot-baseline-comparison`: tests raw vs body vs spot local-mask variants for salamander local matching, anchored to the A0 MegaDescriptor Salamander baseline.
- `006-salamander-aliked-body-score-ablation`: tests whether ALIKED body masking is being under-rewarded by raw match-count scoring by comparing raw/body x count/ratio variants.
- `007-salamander-squarepad-local-ari-search`: tests the best non-TTA Salamander local variants on top of the winning `003` square-pad preprocessing base; the reviewed 5-fold non-TTA winner is `squarepad-body-aliked-ratio`.
- `008-salamander-squarepad-tta-sweep`: tests `tta-off`, `tta-hflip`, `tta-vflip`, and `tta-hflip-vflip` on top of the `007` raw-ratio discovery branch; `007` later confirmed `squarepad-body-aliked-ratio` as the better non-TTA mean-ARI default.
- `009-salamander-squarepad-body-tta-sweep`: tests `tta-off`, `tta-vflip`, and `tta-hflip` on top of the confirmed `007` body-ratio winner so the workspace can answer whether body-base TTA can beat the reviewed raw-base `008` `tta-vflip` default.

Submit the SAM3 salamander ablation sweep with the current legacy path:

```bash
sbatch experiments/02-preprocessing/004-lizard-sam3-text-box-ablation/train.sbatch
```

## Visualization Utility

For quick visual QA of `crop_black` on Lynx images:

```bash
python experiments/02-preprocessing/002-lynx-crop-black-ablation/visualize_lynx_crop_black.py
```

Optional dataset root override:

```bash
python experiments/02-preprocessing/002-lynx-crop-black-ablation/visualize_lynx_crop_black.py /path/to/animalclef2026
```

Outputs are overwritten each run under:

- `experiments/02-preprocessing/002-lynx-crop-black-ablation/visualizations/lynx_before_crop_black_grid.png`
- `experiments/02-preprocessing/002-lynx-crop-black-ablation/visualizations/lynx_after_crop_black_grid.png`

For quick visual QA of Salamander SAM3 segmentation:

```bash
python experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualize_salamander_segmentation.py
```

Optional dataset root override:

```bash
python experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualize_salamander_segmentation.py /path/to/animalclef2026
```

The script renders three variants in one run:

- `masked_rgb` (mask + black background, direct downstream square resize)
- `masked_rgb_square_pad` (mask + black background + crop-to-mask + square pad)
- `masked_rgb_square_pad_fullframe` (mask + black background + full-frame square pad)

Default is GPU 0. Explicit GPU command:

```bash
python experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualize_salamander_segmentation.py \
  ~/scratch/animalclef2026 \
  --seg-device 0
```

Run on CPU (slower):

```bash
python experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualize_salamander_segmentation.py \
  ~/scratch/animalclef2026 \
  --seg-device cpu
```

Outputs are overwritten each run under:

- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualizations/salamander_before_segmentation_grid.png`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualizations/salamander_after_sam3_masked_rgb_grid.png`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualizations/salamander_after_sam3_masked_rgb_square_pad_grid.png`
- `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/visualizations/salamander_after_sam3_masked_rgb_square_pad_fullframe_grid.png`
