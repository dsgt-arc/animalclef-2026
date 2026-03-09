# Experiment 006: Results

## Segmentation

### V1: Automatic SAM (pick largest mask)
- 268/274 masks generated
- Problem: "largest mask" often selects background instead of lizard
- Mask for `016f` included background corners; `025b` mask let fingers/table through

### V2: Grounded SAM (GroundingDINO + SAM2 box-prompted)
- **268/268 detected, 0 fallbacks** — GroundingDINO found a lizard in every image
- Runtime: 3m 36s on RTX 6000 (~1.24 it/s)
- Much tighter masks — excludes hands, background, text overlays
- Models: `IDEA-Research/grounding-dino-base` + `facebook/sam2.1-hiera-small`

## Scale Detection (V1 masks, 3-image smoke test)

| Image | Watershed Regions | After Median Filter | Final Lattice |
|-------|-------------------|--------------------|----|
| `016f0f31` | 124 | 46 | **21 scales, 24 edges** |
| `025bbd05` | 1,320 | 621 | **307 scales, 516 edges** |
| `046b5411` | 6,457 | 4,143 | **3,475 scales, 6,536 edges** |

### Observations
- Huge variance in scale counts (21 to 3,475) — partly due to bad V1 masks
- `016f`: Under-detecting. Lattice only in upper-right corner, misses most belly
- `025b`: Over-detecting on background (fingers, table). Lattice mostly off-lizard
- `046b`: Best result — dense coverage on lizard body, dark/light classification visible

### Expected scale counts
- Biologically, Texas horned lizard bellies have ~100–300 countable scales
- Distinctive dark spots (used for re-ID) are a subset: ~30–80 prominent marks
- 3,475 (image `046b`) is likely over-segmenting (watershed splitting real scales)
- 21 (image `016f`) is clearly under-detecting

### Parameters to tune
- `min_area=20`, `max_area=5000` — fixed pixel thresholds don't adapt to lizard size in frame
- `min_distance=5` — may be too small, creating too many watershed markers
- Could scale thresholds relative to mask area for consistency across images

## Full Detection Run (V2 masks)
- Job 4700980 running — 268 images with Grounded SAM masks
- Results pending
