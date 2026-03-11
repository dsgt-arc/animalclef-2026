# AnimalCLEF 2026 — Baseline Experiment Results
**Date:** March 11, 2026  
**Evaluation:** 5-fold GroupKFold CV by identity, DBSCAN clustering (cosine distance, eps tuned via nested 3-fold inner CV), ARI as primary metric.  
**Data:** `/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/` — train split only (TexasHornedLizards excluded: all images are test-split with no identity labels).

---

## Models

| Key | Model | HuggingFace ID | Input | Embedding |
|---|---|---|---|---|
| `mega` | MegaDescriptor-L-384 | `hf-hub:BVRA/MegaDescriptor-L-384` | 384×384, mean/std=0.5 | 1024-dim |
| `miew` | MiewID-msv3 | `conservationxlabs/miewid-msv3` | 440×440, ImageNet norm | variable |

---

## Experiment Definitions

| ID | Model | TTA | Crop | Notes |
|---|---|---|---|---|
| E0 | MegaDescriptor | none | none | Baseline |
| E1 | MiewID | none | none | |
| E2 | MegaDescriptor | hflip | none | |
| E3 | MegaDescriptor | hflip+vflip | none | *(skipped — E2 showed negligible gain)* |
| E4 | MegaDescriptor | TTA4 | none | *(skipped — same reason)* |
| E5 | MiewID | hflip | none | |
| E6 | MiewID | hflip+vflip | none | *(pending)* |
| E7 | MiewID | TTA4 | none | *(pending)* |
| E8 | Mixed (best-per-species) | none | none | Mega→turtle, MiewID→lynx+salamander |
| E0_crop | MegaDescriptor | none | orientation (lynx-only) | Flank crop: rows 20–80%, cols 15–85% for left/right views |
| E1_crop | MiewID | none | orientation (lynx-only) | Same flank crop with MiewID |
| E_torso | MiewID | none | torso (lynx-only) | Centre 60%×60% crop |
| E_multicrop | MiewID | none | multicrop ensemble (lynx-only) | Average of full + torso + orientation embeddings *(pending — submit after E_torso)* |

**Crop modes (lynx-only — passthrough for all other species):**
- `orientation`: rows 20–80%, cols 15–85% for left/right views; full image for front/back/unknown
- `torso`: centre 60%×60% of full image regardless of orientation
- `multicrop`: L2-normalised average of embeddings from `none` + `torso` + `orientation`

---

## Results (ARI mean ± std, 5-fold CV)

### Lynx

| Experiment | Model | TTA | Crop | ARI (mean ± std) | vs E0 |
|---|---|---|---|---|---|
| E0 | Mega | none | none | 0.0860 ± 0.0237 | baseline |
| E2 | Mega | hflip | none | 0.1384 ± 0.1372 | +61% (noisy) |
| E0_crop | Mega | none | orientation | 0.1138 ± 0.0529 | +32% |
| E5 | MiewID | hflip | none | 0.1752 ± 0.0890 | +104% |
| E1 | MiewID | none | none | 0.2536 ± 0.1022 | +195% |
| E1_crop | MiewID | none | orientation | 0.3045 ± 0.1485 | +254% |
| **E_torso** | **MiewID** | **none** | **torso (60%)** | **0.3114 ± 0.1130** | **+262% (new best, lower std)** |

### Loggerhead Turtle

| Experiment | Model | TTA | Crop | ARI (mean ± std) | vs E0 |
|---|---|---|---|---|---|
| E5 | MiewID | hflip | none | 0.7200 ± 0.1106 | -16% |
| E1 / E1_crop | MiewID | none | none | 0.7180 ± 0.1004 | -16% |
| E2 | Mega | hflip | none | 0.8487 ± 0.0208 | -1% |
| **E0** | **Mega** | **none** | **none** | **0.8556 ± 0.0067** | **baseline (best)** |

### SalamanderID2025

| Experiment | Model | TTA | Crop | ARI (mean ± std) | vs E0 |
|---|---|---|---|---|---|
| E2 | Mega | hflip | none | 0.0860 ± 0.0306 | -3% |
| E0 / E8 | Mega | none | none | 0.0883 ± 0.0261 | baseline |
| E1 / E1_crop / E_torso / E8 | MiewID | none | none | 0.1030 ± 0.0271 | +17% |
| **E5** | **MiewID** | **hflip** | **none** | **0.1251 ± 0.0364** | **+42% (best)** |

---

## Key Findings

1. **MiewID dominates for lynx.** MiewID (E1) outperforms MegaDescriptor (E0) by 195% on ARI for lynx. This is consistent with MiewID being purpose-built for terrestrial wildlife with visible coat patterns.

2. **Orientation-conditioned flank crop further boosts lynx (best overall: 0.3045).** Cropping to rows 20–80%, cols 15–85% for left/right views focuses the model on the spot-pattern region of the flank. Combined with MiewID (E1_crop), lynx ARI improves +20% over E1 alone and +254% over the E0 baseline.

3. **Flank crop hurts turtles and salamanders.** The crop was made lynx-specific in the code after E0_crop showed turtle ARI dropping from 0.856 → 0.701. Turtles are identified by head/scute patterns, not flanks.

4. **Horizontal flip TTA hurts MiewID on lynx** (E5: 0.1752 < E1: 0.2536). Left/right flank orientation is meaningful for lynx, so flipping corrupts the embedding. It helps salamanders (+21% vs E1).

5. **MegaDescriptor leads on turtles.** E0 (0.8556) is the best turtle result with low variance (±0.0067), suggesting the task is relatively stable for Mega.

6. **E8 (mixed per-species) initially had a bug** — `STARTER_SPECIES_MODEL` keys didn't match actual species column values, so all species fell back to MegaDescriptor. Fixed to use: lynx→MiewID, turtle→Mega, salamander→MiewID. Corrected E8 results: lynx 0.2536, turtle 0.8556, salamander 0.1030.

7. **Torso crop (centre 60%) is the best lynx crop.** E_torso (0.3114 ± 0.1130) edges out E1_crop / orientation crop (0.3045 ± 0.1485) and also has tighter variance. It works without orientation metadata, making it more robust.

---

## Current Best Per Species

| Species | Best Experiment | ARI |
|---|---|---|
| lynx | E_torso (MiewID + torso crop) | **0.3114 ± 0.1130** |
| loggerhead turtle | E0 / E8 (MegaDescriptor, no TTA) | **0.8556 ± 0.0067** |
| SalamanderID2025 | E5 (MiewID + hflip) | **0.1251 ± 0.0364** |

*Reference: AnimalCLEF 2025 leaderboard rank 1 combined ARI = 0.648*

---

## Running / Pending

| Job | Experiment | Status |
|---|---|---|
| 4820030 | E_torso | ✅ Complete |
| 4820243 | E8 (fixed) | ✅ Complete |
| — | E_multicrop | Ready to submit |
| — | E6, E7 | Low priority |
