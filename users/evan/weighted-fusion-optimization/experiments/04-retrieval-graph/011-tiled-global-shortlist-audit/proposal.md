# Proposal: 011-tiled-global-shortlist-audit

**Status**: materialized
**Created**: 2026-03-21
**Author**: Codex

## Objective

- Primary metric: same-ID one-way shortlist pair recall at `B=300`
- Target scope: retrieval-only audit on the current species-specific shortlist controls
- Decision target: determine whether tiled global retrieval can recover true pairs that the current whole-image control misses, without changing the main pipeline first

## Hypothesis

The current shortlist bottleneck is upstream candidate recall, not downstream clustering. A global embedding taken from the whole image may miss localized identity evidence when the discriminative region occupies only part of the frame. A small set of overlapping tiles, fused at retrieval time, may recover additional same-ID candidates even when simple whole-image multiview pooling did not generalize.

This differs from earlier Salamander multiview work in an important way: the tile branch is not another whole-image view such as `raw` or `square_pad_fullframe`. It is a region-retrieval branch intended to surface localized evidence.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Retrieval controls from:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/results.md)
- Negative whole-image multiview reference:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)

## Background

Reviewed retrieval evidence says the current bottleneck is real:

- `RET-01` showed large same-ID recall gaps at `B=300` for Salamander and Lynx.
- `RET-02` showed that simple dual-global fusion helps only SeaTurtle.
- `RET-03` showed that the current XFeat pairwise-RRF design does not rescue missed pairs.
- `SAL-05` showed that naive whole-image multiview pooling can create an unstable, overly sparse graph.

External retrieval literature points to a narrower next step:

- DELG, Patch-NetVLAD, ViTGaL, and ALFRE-ID all use local or regional evidence as a second retrieval signal rather than assuming a single whole-image descriptor is sufficient.
- DINOv3 explicitly exposes dense patch features and matching examples, which is a strong prior that region-level retrieval is worth testing before more downstream tuning.

## Method

### Approach

Hold the current retrieval controls fixed and add a tiled global branch in a standalone audit script. The script computes:

1. the matched whole-image control shortlist,
2. the tiled shortlist branch, and
3. the fused shortlist under one of:
   - similarity pooling across global + tile similarity matrices
   - reciprocal-rank fusion across global + tile KNN lists

### Controls

Run the script on the current reviewed controls:

- `SalamanderID2025`: `miewid-msv3 + sam3_masked_rgb_square_pad`
- `LynxID2025`: `miewid-msv3 + crop_black + hflip`
- `SeaTurtleID2022`: raw `megadescriptor-l-384`

### Variables

| Variable | Planned values |
|----------|----------------|
| `tile_grid` | `2x2`, `3x3` |
| `tile_overlap` | `0.25` control, optional `0.40` follow-up |
| `fuse_mode` | `rrf`, `similarity_mean`, `similarity_max` |
| `include_global` | `true` |
| protocol | `full_labeled_train` first, `pipeline_val` only for confirmation |

### Evaluation

Capture the same shortlist metrics used in `RET-01` to `RET-03`:

- directed precision-recall through top-`300`
- same-ID one-way and mutual pair precision / recall at `B = 10, 20, 50, 100, 300`
- `mAP@10`, `mAP@100`, `mAP@300`
- missing true-pair CSVs at `B=300`
- complementarity at `B=300`: true pairs newly recovered by the fused tiled branch versus the matched control

### Success Criteria

- Promote for follow-up only if the fused tiled branch beats the matched control on one-way `R@300`
- Treat tiny gains as noise unless they also recover a meaningful number of new true pairs at `B=300`
- Reject if tiles mainly reshuffle ranking without improving coverage, or if they behave like the unstable Salamander whole-image multiview branch

## Limitations

- This is a retrieval-only audit, not ARI evidence
- Tile extraction is intentionally experiment-local and may be slower because each tile re-runs the global encoder
- Same-position tiles are a coarse proxy for region retrieval, not a learned dense matcher
