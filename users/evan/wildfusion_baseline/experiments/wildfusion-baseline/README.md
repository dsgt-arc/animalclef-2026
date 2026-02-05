# WildFusion Baselines

This folder groups baseline experiments that reproduce or extend the WildFusion paper.

## Naming Convention

- Path: `wildfusion-baseline/<stage>/<NNN>-<dataset>-<extractor>-<variant>`
- Stage: `global`, `local`, `fusion`, `sam3`
- Dataset codes: `ws` (WhaleSharkID), `gzgc` (GiraffeZebraID)
- Variant: `pooling` for token pooling sweeps, `locals` for local matcher sweeps, etc.

## Global Experiment Index

- `global/001-ws-megadescriptor-l`
- `global/002-ws-dinov2-vitb14-pooling`
- `global/003-ws-dinov3-vitb16-pooling`
- `global/004-gzgc-megadescriptor-l`
- `global/005-gzgc-dinov2-vitb14-pooling`
- `global/006-gzgc-dinov3-vitb16-pooling`

Local, fusion, and SAM3 runs will be added under their respective folders.

## SAM3 Masking

Precompute SAM3 masks with text+box prompts before running baselines. Prompts are fixed per dataset:

- WhaleSharkID: `"whale shark"`
- GiraffeZebraID (GZGC): `"giraffe"`, `"zebra"` (multi-prompt text list per image)

Requires a transformers build that includes `Sam3Model` (install from the transformers main branch if needed).

### Precompute masks

```bash
python users/evan/tools/sam3_precompute_masks.py \
  --dataset WhaleSharkID \
  --data-root ~/scratch/animalclef \
  --mask-prompt auto

# GZGC with multi-prompt text list
python users/evan/tools/sam3_precompute_masks.py \
  --dataset GiraffeZebraID \
  --data-root ~/scratch/animalclef \
  --mask-prompt giraffe,zebra

# Smoke test (first 50 images)
python users/evan/tools/sam3_precompute_masks.py \
  --dataset GiraffeZebraID \
  --data-root ~/scratch/animalclef \
  --mask-prompt auto \
  --limit 50
```

Masks are written to:

```
<data_root>/processed/<dataset_slug>/masks/sam3/<mask_prompt>/<relative_image_path>.png
```

Overlay previews are written to:

```
<data_root>/scratch/sam3_overlays/<dataset_slug>/<mask_prompt>/<relative_image_path>.png
```

Prompt score logs are written to:

```
<data_root>/processed/<dataset_slug>/masks/sam3/<mask_prompt>/scores.jsonl
```

## SAM3 Experiment Index

- `sam3/001-ws-sam3-masks`
- `sam3/002-ws-megadescriptor-l-mask-vs-bbox`
