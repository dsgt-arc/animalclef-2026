# Deep Research: Shortlist Recall Review for Tiling and Salamander Spot Retrieval

**Date**: 2026-03-21
**Scope**: retrieval-side ideas for increasing same-ID shortlist coverage at `B=300`
**Decision target**: which new shortlist audits are justified after `RET-01`, `RET-02`, and `RET-03`

## Executive View

Current local evidence says the next shortlist-recall experiments should be narrower than "try another global backbone" and more upstream than "change clustering again."

Two ideas are justified:

1. a tiled global retrieval audit that treats tiles as region-retrieval sources rather than as naive whole-image multiviews
2. a Salamander spot-derived retrieval audit that starts with the existing cached spot descriptors and a spot-focused global view before any heavier patch-bank work

The external literature is clear on the shape of the solution:

- strong retrieval systems use global retrieval plus local or regional evidence, not a single holistic descriptor alone
- spot- and pattern-based animal systems work best when the pattern-bearing region is isolated first
- the right first test is shortlist complementarity, not downstream ARI

## Sources Reviewed

- DINOv3 official repo: https://github.com/facebookresearch/dinov3
- Patch-NetVLAD (CVPR 2021): https://openaccess.thecvf.com/content/CVPR2021/html/Hausler_Patch-NetVLAD_Multi-Scale_Fusion_of_Locally-Global_Descriptors_for_Place_Recognition_CVPR_2021_paper.html
- DELG / Unifying Deep Local and Global Features for Image Search (ECCV 2020): https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/3607_ECCV_2020_paper.php
- ViTGaL / Patch Embedding as Local Features (ACCV 2022 PDF): https://openaccess.thecvf.com/content/ACCV2022/papers/Phan_Patch_Embedding_as_Local_Features_Unifying_Deep_Local_and_Global_ACCV_2022_paper.pdf
- ALFRE-ID (IJCV 2024): https://link.springer.com/article/10.1007/s11263-024-02071-1
- Japanese giant salamander identification paper: https://www.nature.com/articles/s41598-023-40814-1
- European fire salamander software comparison: https://pmc.ncbi.nlm.nih.gov/articles/PMC10994360/

## What The Sources Actually Support

### 1. Regional evidence is the right next retrieval direction

- DELG explicitly combines global retrieval with local features and attention so a coarse search can be corrected by more detailed matching.
- Patch-NetVLAD shows that local-region aggregation can outperform a single holistic descriptor when viewpoint and spatial detail matter.
- ViTGaL argues that patch embeddings can act as local features and that the best retrieval pipelines still use a global stage followed by local verification.
- DINOv3 now exposes patch-feature PCA and dense/sparse matching notebooks directly in the official repo, which makes patch-level experiments practical if a cheaper first-pass audit shows promise.

### 2. Tiling is more defensible as region retrieval than as whole-image multiview pooling

Local workspace evidence already says naive whole-image multiview pooling is unstable for Salamander:

- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md) found a fold-0 gain from raw-plus-default average pooling that collapsed to a CV tie.

The literature suggests why:

- whole-image multiviews often change graph density rather than cleanly recovering missed local evidence
- regional methods instead let a localized cue contribute without forcing the entire image descriptor to change

Inference from source pattern plus local evidence: a tiled audit should not be treated as "another whole-image view." It should be evaluated as a separate candidate-generation source with late fusion or shortlist union.

### 3. Salamander spot patterns justify a spot-focused branch, but not a naive equal-weight fusion retry

Animal-pattern literature is consistent:

- ALFRE-ID uses segmentation, feature extraction, feature aggregation, database search, and geometric verification as distinct modules
- the Japanese giant salamander paper cropped the head region specifically because that is where spots were clearly visible and easier to photograph
- the European fire salamander software comparison emphasizes that automated pattern systems can work even on non-preprocessed images when the pattern-bearing animal is detected and localized

Local workspace evidence constrains the implementation:

- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/005-salamander-spot-baseline-comparison/results.md) says spot-only masking is a bad local-matching default
- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md) says equal-average geometry fusion is bad
- [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md) says geometry can matter only under careful weighting, and even there the interpretation is subtle

Inference: the correct shortlist question is not "are spots globally dominant?" It is "do spots add complementary candidates when used as a weak auxiliary branch?"

## Recommended Experiment Order

### First: tiled-global shortlist audit

Use the existing global controls and test:

- `2x2` overlapping tiles
- whole-image control plus tiles
- reciprocal-rank fusion first
- similarity mean / max only as secondary diagnostics

Why first:

- lowest implementation risk
- directly measures whether localized global evidence rescues missed true pairs
- no new model dependency required

### Second: Salamander spot shortlist audit

Use three retrieval states:

1. global control
2. spot auxiliary only
3. global + spot fused

Start with two spot auxiliaries:

- existing geometry descriptors (`spot_constellation`, `spot_delaunay`)
- spot-union masked global view using the same global encoder

Why this order:

- it reuses current cached spot artifacts
- it avoids overcommitting to a new model before shortlist complementarity is proven
- it distinguishes branch-only weakness from fused-branch usefulness

### Third only if the spot audit is promising: per-spot patch bank

If one of the cheaper spot branches adds new true pairs at `B=300`, then a heavier patch-bank experiment is justified:

- detect spot components from the cached union mask
- crop top-`N` padded spot patches per image
- embed patches with DINOv3 or another dense-feature backbone
- compare images with a symmetric top-`k` patch-match score or bipartite matching score
- use that as a rerank / shortlist-union branch, not as a full replacement for the control

## Concrete Implementation Rules For This Repo

### Tiled global audit

- Keep it experiment-local under `experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/`
- Reuse the same metrics contract as `RET-01`
- Compare against the matched controls from `RET-01` and `RET-02`
- Judge success on one-way pair recall at `B=300` first
- Save the new true-pair CSVs relative to the control, not just the absolute missing-pair CSVs

### Salamander spot audit

- Keep it experiment-local under `experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/`
- Reuse `build_or_load_spot_artifacts()` and the spot cache
- Do not edit `src/` until an experiment-local branch actually improves shortlist recall
- Run the first spot audit on `full_labeled_train`, then repeat promising variants on `pipeline_val`

## Main Risks

- A tiled branch can recover candidates but still destabilize ranking if it acts like another noisy whole-image view
- A spot branch can show standalone weakness but still be useful in fusion, so branch-only failure should not automatically kill a fused test
- DINOv3 patch work is attractive, but it adds model and runtime confounds; it should be gated by a cheaper shortlist complementarity result first

## Bottom Line

The next justified shortlist-recall work is not more of the same global/dual-global/XFeat family. It is:

1. region-style tiled retrieval with late shortlist fusion, and
2. Salamander spot-derived auxiliary retrieval using the existing spot cache

If neither of those improves one-way same-ID pair recall at `B=300`, then the bottleneck is more likely the backbone family itself or the label-sparse Salamander training regime rather than the current shortlist fusion policy.
