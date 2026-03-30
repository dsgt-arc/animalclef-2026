# Proposal: 002-salamander-raw-plus-spot-geometry

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` species-specific local-channel augmentation on top of the current best-known reviewed stack
- Decision target: whether `spot_constellation` and/or `spot_delaunay` should become part of the default Salamander pipeline, and whether they help enough to justify their extra SAM3 spot-extraction cost

## Current Setup Status

- This materializes backlog item `SAL-11`.
- No `src/` changes are required. The pipeline already supports Salamander spot-geometry channels in:
  - `src/animalclef_pipeline/preprocess/salamander_spots.py`
  - `src/animalclef_pipeline/match/spot_geometry_backend.py`
  - `src/animalclef_pipeline/stages/local_match_stage.py`
- The current best-known reviewed Salamander anchor is still `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep` variant `tta-vflip` with 5-fold mean `ari_selected=0.2821`.
- This experiment is pinned to that current best-known anchor. If `SAL-08` produces a new reviewed winner before launch, re-pin this experiment to that winner before promotion.

## Hypothesis

The current Salamander winner uses a single raw `wt_aliked_lg` channel plus global `tta_vflip`. The spot-geometry channels may add complementary structure that ALIKED does not capture directly, especially on hard same-ID pairs where spot layout is more stable than raw local keypoints. If that extra structure is useful, at least one of these variants should beat the raw-only control on validation `ari_selected`:

- raw `wt_aliked_lg` + `spot_constellation`
- raw `wt_aliked_lg` + `spot_delaunay`
- raw `wt_aliked_lg` + both geometry channels

The opposite failure mode is also plausible: under the current `equal_average` fusion, extra geometry channels may simply dilute the strong raw ALIKED signal and reduce ARI.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which uses MegaDescriptor + DBSCAN for Salamanders and does not include this repo’s local-channel stack.
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), Salamander `ari_selected=0.1870`.
- Previous best-known for target species/stage: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), raw ALIKED + `tta-vflip`, 5-fold mean `ari_selected=0.2821`.
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander row and the current TTA/default entry.

## Background

### What the source code is actually doing

The spot-geometry channels are already implemented and are not traditional feature matchers.

- `preprocess/salamander_spots.py` builds cached Salamander spot artifacts using SAM3 body and spot masks.
- For each image it produces two fixed descriptor vectors:
  - `constellation_desc`: summary and pairwise spot-layout features
  - `delaunay_desc`: edge statistics derived from a Delaunay-style neighborhood graph
- `match/spot_geometry_backend.py` converts those descriptor vectors into pairwise cosine similarities and rescales them into `[0, 1]`.
- `stages/local_match_stage.py` can fuse those geometry similarity matrices alongside the normal wildlife-tools local channels.

This matters for experiment design:

- the geometry channels are cheap to fuse once the spot artifacts exist
- they can be tested without changing the rest of the Salamander stack
- they are likely sensitive to the fusion setup, because they add channels rather than replacing the raw ALIKED channel

### Why this experiment is worth doing now

- The geometry path exists but is not part of any current best-known Salamander config.
- Older `005` configs included unreviewed geometry candidates, but the audited March 12 rerun answered the masking question, not the geometry-on-top-of-best-stack question.
- The current best-known Salamander setting is strong enough that this is now a clean incremental test: do spot-layout channels add value on top of the best reviewed raw ALIKED branch, or not?

## Method

### Approach

Run a controlled discovery matrix on top of the current `008` `tta-vflip` winner, then confirm the best one or two geometry variants with grouped 5-fold CV. Keep global preprocessing, retrieval, score mode, fusion method, and clustering backend fixed so the only question is whether spot geometry helps.

### Setup

| Component | Details |
|-----------|---------|
| Base config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/config.yaml) |
| Base anchor | [tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/tta-vflip.yaml) |
| Dataset | `SalamanderID2025` only |
| Global branch | `sam3_masked_rgb_square_pad` + MegaDescriptor-L-384 + `tta_vflip=true` |
| Local branch | raw `wt_aliked_lg` control, optional spot-geometry channels, no spot/body-masked wildlife channels |
| Spot geometry settings | SAM3 body/spot prompts and thresholds copied from the earlier Salamander spot experiments (`body 0.4`, `spot 0.2`) |
| Fusion / clustering | `equal_average` with `rank` normalization, `components` threshold sweep |
| Discovery launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/train.sbatch) |
| CV launcher | [confirm_cv.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/confirm_cv.sbatch) |

### Procedure

1. Materialize the five discovery configs from the pinned base YAML.
2. Run fold-0 discovery across all five variants.
3. Compare ARI-first discovery outputs, cluster profile shifts, and threshold choices.
4. Confirm only the top one or two geometry variants plus the raw control with grouped outer-fold CV.
5. If a geometry variant is close or wins, run pair-benchmark only on the raw control and the top geometry variant before promotion.

### Discovery Matrix

| Variant | Raw ALIKED | Spot Geometry | Geometry Channels | Why it belongs |
|---------|------------|---------------|-------------------|----------------|
| `raw-only` | yes | no | none | current best-known control |
| `raw-plus-constellation` | yes | yes | `spot_constellation` | isolates constellation signal |
| `raw-plus-delaunay` | yes | yes | `spot_delaunay` | isolates delaunay signal |
| `raw-plus-both-geometry` | yes | yes | both | tests the intended hybrid |
| `geometry-only` | no | yes | both | checks whether geometry carries standalone signal at all |

### Follow-up Pair Benchmark

This experiment does not auto-launch pair benchmark jobs in the first pass. That is deliberate: ARI is the promotion gate, and local-channel pair benchmarking should be used as a tie-breaker or diagnostic after discovery identifies the relevant variant.

Recommended follow-up commands after discovery:

```bash
uv run python -m animalclef_pipeline pair-bench \
  --config experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/discovery/generated_configs/raw-only.yaml \
  --output-dir experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/artifacts/pair_benchmark/raw-only
```

Repeat that for the best geometry challenger and, if useful, `geometry-only`.

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and promotion decision metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| BCubed F1 | cluster assignment quality |
| Cluster profile | `pred_n_clusters`, singleton rate, largest-cluster share |
| Selected threshold | whether geometry pushes the run toward over-merge or over-fragmentation |
| Pair benchmark | matcher-level quality check for `global`, `wt_aliked_lg`, `spot_constellation`, and `spot_delaunay` when ARI is close |
| Runtime | added wall time from spot-artifact generation and geometry-channel scoring |

### Success Criteria

- Confirm if: a geometry variant beats `raw-only` on ARI in discovery and survives 5-fold CV.
- Strong promotion if: the winning geometry variant improves mean ARI by at least `0.01` or matches within `0.005` while clearly improving cluster safety.
- Reject if: geometry consistently reduces ARI or only improves pair-benchmark diagnostics without helping cluster selection.

### Decision Rule

- Do not update working knowledge from discovery alone.
- Promote only from reviewed CV evidence.
- If a geometry variant is near-tied on ARI, use pair-benchmark quality and cluster safety as tie-breakers, not replacements for ARI.
- If geometry helps only after extra channels are added, consider a later alpha/fusion follow-up rather than assuming the current equal-average result is final.

## Limitations

- This first experiment tests geometry under the current `equal_average` fusion, which may understate geometry value if the added channels need retuned weights.
- The geometry descriptors depend on SAM3 spot extraction quality; a weak result could mean the descriptor is bad, or simply that the spot masks are too noisy.
- `SAL-08` may still improve the base raw ALIKED operating point. If it does, this experiment should be re-run or re-pinned before any default promotion.
