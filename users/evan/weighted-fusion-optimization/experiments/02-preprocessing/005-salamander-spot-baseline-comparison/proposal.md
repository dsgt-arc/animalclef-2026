# Proposal: 005-salamander-spot-baseline-comparison

**Status**: completed

## Update

The corrected rerun was completed on 2026-03-12.

The original issue was real: the masked wildlife-tools path used by `wt_aliked_lg` was extracting keypoints on the unmasked image and only filtering them after extraction. The corrected rerun regenerated all three branches with the intended order: segment first, mask image first, then extract keypoints.

## Objective

Run a direct three-way ablation on `SalamanderID2025` to answer whether local matching works better on:

1. raw images,
2. SAM3 body-masked salamanders,
3. SAM3 spot-masked salamanders.

The primary question is matcher quality, not just downstream clustering.

## Hypothesis

Body-masked local matching should be the best compromise:

1. better than raw because it removes clutter outside the salamander,
2. better than spot-only because it keeps the full animal texture, contour, and spot layout instead of starving the matcher,
3. more likely to improve pairwise separation before fusion and clustering.

## Baseline Reference

Primary experiment controls:
- raw local control: ALIKED + LightGlue and KeyNet + AdaLAM on the same images with no local mask
- spot local control: the existing spot-only masking path

Secondary anchor:
- `experiments/01-baseline/001-baseline-megadescriptor`

## Method

Keep the shared setup fixed:
- dataset: `SalamanderID2025` only
- grouped CV with nested tuning
- local-stage preprocessing: raw (`none`)
- global retrieval: SAM3 body-masked global view via `preprocessing.multiview_modes: ["sam3_masked_rgb"]`
- global backbone: MegaDescriptor
- retrieval: mutual kNN (`k=50`, `b=50`)
- calibration: off
- fusion: `equal_average`
- clustering: connected components with the expanded threshold grid already used in experiment 5

Run three local variants:
- raw local control:
  - ALIKED + LightGlue on raw images
  - KeyNet + AdaLAM on raw images
  - no local mask
- body-masked local:
  - same two local channels
  - SAM3 body mask used before ALIKED extraction and as the ROI for masked local matching
  - no spot geometry
- spot-masked local:
  - same two local channels
  - SAM3 spot mask used before ALIKED extraction and as the ROI for masked local matching
  - no spot geometry

Add matcher-level evaluation with the package `pair-bench` runner for each variant so the experiment can answer:
- does body or spot masking improve same-ID vs different-ID pair discrimination?
- does masking improve ALIKED + LightGlue, KeyNet + AdaLAM, or neither?

## Deliverables

- per-variant run artifacts under:
  - `artifacts/raw-local-control/`
  - `artifacts/body-masked-local/`
  - `artifacts/spot-masked-local/`
- per-variant pair benchmarks under:
  - `artifacts/<variant>/pair_benchmark/`
- aggregate comparison outputs:
  - `comparison_local_mask_variants.json`
  - `comparison_local_mask_variants.md`
- visual QA:
  - `body_vs_raw_visual_diagnostics/`
  - `spot_vs_raw_visual_diagnostics/`
  - `body-masked-local/alignment_debug_val/`
  - `spot-masked-local/alignment_debug_val/`

## Success Criteria

- all three variants complete end to end on `SalamanderID2025`
- pair benchmark metrics are generated for `global`, `wt_aliked_lg*`, and `kornia_keynet_adalam*`
- the report shows whether body or spot masking improves:
  - validation `ari_components`
  - validation `ari_selected`
  - validation `pairwise_f1`
  - validation `bcubed_f1`
  - pair-benchmark `roc_auc` / `pr_auc`
  - test cluster fragmentation profile

## Outcome

- `body-masked-local` won this three-way comparison with `ari_selected=0.1384`
- `raw-local-control` and `spot-masked-local` tied at `0.1177`
- body masking improved matcher-level quality modestly on this old raw-base setup
- spot-only masking did not help and should not be pursued further from this branch
- the whole experiment is now superseded for current default selection by the later square-pad Salamander experiments
