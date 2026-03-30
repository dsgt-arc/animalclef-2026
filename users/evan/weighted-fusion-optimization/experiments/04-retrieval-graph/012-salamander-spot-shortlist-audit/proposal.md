# Proposal: 012-salamander-spot-shortlist-audit

**Status**: materialized
**Created**: 2026-03-21
**Author**: Codex

## Objective

- Primary metric: same-ID one-way shortlist pair recall at `B=300`
- Target scope: `SalamanderID2025` retrieval-only audit
- Decision target: determine whether Salamander spot-derived signals add shortlist complementarity on top of the current global control

## Hypothesis

The biologically meaningful signal on Salamander is pattern information, not generic full-body context. The current repo already shows two things:

1. spot-only masking is not a good direct local-matching default on older configs, and
2. equal-average geometry fusion can be harmful even when geometry carries some signal.

That does **not** answer the upstream retrieval question. A spot-derived branch may still recover true pairs that the control misses if it is used as a weak auxiliary retrieval signal rather than as a co-equal fusion channel.

## Compare Against

- Retrieval controls and shortlist evidence from:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/results.md)
- Negative downstream spot references:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/005-salamander-spot-baseline-comparison/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md)

## Background

Local workspace evidence already constrains what is worth testing:

- do **not** repeat spot-only local masking as the main idea
- do **not** repeat naive equal-average geometry fusion
- do use the existing cached spot artifacts and geometry descriptors because they are already implemented and cheap to audit

External species and retrieval literature is consistent with this:

- patterned-animal pipelines such as ALFRE-ID use segmentation, local-pattern extraction, database search, and geometric verification as modular stages
- the Japanese giant salamander paper deliberately cropped to the head spot region before identification
- classical amphibian software such as ARW/HotSpotter treats local pattern regions as the primary cue and can work even when the full frame is noisy

## Method

### Approach

Run a standalone Salamander shortlist audit script with three branches:

1. `global_control`: the current retrieval control from `RET-02`
2. `spot_aux_only`: a spot-derived retrieval branch
3. `fused_variant`: global control plus the spot branch combined by similarity averaging or reciprocal-rank fusion

The initial materialized script supports two low-risk spot branches:

- `geometry`: existing `spot_constellation` / `spot_delaunay` descriptors from cached SAM3 spot artifacts
- `spot_global`: a spot-union masked RGB view embedded with the same global backbone

### Base control

- `miewid-msv3 + sam3_masked_rgb_square_pad`
- `k=300`, `b=300`
- no rerank
- retrieval-only on labeled Salamander train first

### Variables

| Variable | Planned values |
|----------|----------------|
| `variant` | `geometry_rrf`, `geometry_similarity`, `spot_global_rrf`, `spot_global_similarity` |
| `geometry_channel` | `both`, `constellation`, `delaunay` |
| protocol | `full_labeled_train` first, `pipeline_val` only if promising |

### Evaluation

Capture:

- same-ID one-way and mutual pair recall / precision at `B = 10, 20, 50, 100, 300`
- `mAP@10`, `mAP@100`, `mAP@300`
- auxiliary-branch-only metrics to tell whether the spot branch has standalone signal or only complementarity
- true pairs newly recovered by the fused branch at `B=300` versus the control

### Success Criteria

- promote only if the fused branch improves one-way `R@300` over the control
- treat branch-only weakness as acceptable if the fused branch adds real new true pairs with limited noise
- reject if the spot branch mainly reshapes ranking without adding coverage, or if it behaves like the already-rejected equal-average geometry experiments

## Follow-Up Boundary

This materialized script is intentionally the low-risk first pass. A per-spot patch-bank or DINOv3 dense-patch audit should be a second experiment only if one of these cheaper spot branches shows shortlist complementarity first.

## Limitations

- Retrieval-only; no ARI claim
- The `spot_global` view uses spot-union masking, not per-spot patch matching
- The existing SAM3 spot prompts may need adjustment if artifact review shows unstable spot masks
