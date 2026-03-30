# Salamander ARI Improvement Audit

Updated: 2026-03-17

This note answers two questions:

1. Which experiments have actually shown Salamander ARI gains relative to the workspace A0 baseline?
2. Which of those gains are strong enough to trust for current production-stack decisions?

ARI is the primary metric throughout.

## Baseline Anchors

- Workspace A0 baseline:
  - `experiments/01-baseline/001-baseline-megadescriptor`
  - Salamander `ari_selected=0.1870`
  - Artifact: `experiments/01-baseline/001-baseline-megadescriptor/artifacts/summary.json`
- Competition host reference:
  - `examples/animalclef-2026-baseline.py`
  - useful as a method reference, not as the main numeric comparison anchor for this workspace

## Short Answer

### Strong current-stack improvements

These are the Salamander gains that are both real and decision-usable on the staged package.

| Step | Experiment | Best variant | Salamander ARI | Delta vs A0 baseline | Evidence strength | Decision |
|---|---|---|---:|---:|---|---|
| 1 | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` | `sam3_masked_rgb_square_pad` | `0.2752` | `+0.0883` | matched Salamander-only fold-0 ablation | real preprocessing lift; keep as the global-view base |
| 2 | `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search` | `squarepad-body-aliked-ratio` | `0.2459` | `+0.0589` | grouped 5-fold CV | best reviewed non-TTA branch |
| 3 | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep` | `tta-vflip` | `0.2821` | `+0.0951` | grouped 5-fold CV | real TTA lift on the raw ALIKED square-pad branch |
| 4 | `experiments/05-local-matching/001-salamander-aliked-operating-point` | `le448-kp1536` | `0.3141` | `+0.1271` | grouped 5-fold CV | current best trustworthy staged-package Salamander config |

### Above-baseline signals that are not promotable

These runs beat the A0 baseline numerically, but they are not the right defaults.

| Experiment | Best variant | Salamander ARI | Delta vs A0 baseline | Why it is not a current default |
|---|---|---:|---:|---|
| `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep` | `tta-hflip-vflip` | `0.2040` | `+0.0171` | weak single-fold gain; rejected as an all-dataset default because overall weighted ARI regressed |
| `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation` | `raw-ratio` | `0.1923` | `+0.0053` | tiny fold-0 gain; durable takeaway is score mode (`match_ratio`), not this exact config |
| `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep` | `tta-vflip` | `0.2565` | `+0.0695` | grouped 5-fold result is only `+0.0106` over body `tta-off` and still worse than `008` and `SAL-08` |
| `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep` | `default-plus-raw-avg` | `0.2822` | `+0.0952` | grouped 5-fold result is only `+0.0001` over control; effectively a tie with higher variance |
| `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry` | `geometry-only` | `0.2222` | `+0.0352` | carries some signal, but every geometry addition loses badly to the in-sweep raw control |

## Current Production-Track Review

This table is the strict experiment-by-experiment audit for the current workspace Salamander track.

`Best new variant` means the best challenger introduced by that experiment, not a reproduced control unless the experiment itself is the baseline.

| Experiment | Best new variant | Best Salamander ARI | Delta vs A0 baseline | Internal compare result | Evidence | Verdict |
|---|---|---:|---:|---|---|---|
| `experiments/01-baseline/001-baseline-megadescriptor` | baseline | `0.1870` | `0.0000` | n/a | nested eval on outer fold `0` | workspace Salamander anchor |
| `experiments/01-baseline/002-baseline-miew` | baseline | `0.1747` | `-0.0123` | `-0.0123` vs A0 | nested eval on outer fold `0` | reject for Salamander |
| `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep` | `tta-hflip-vflip` | `0.2040` | `+0.0171` | beats A0 control on Salamander, but hurts overall weighted ARI | single-fold all-dataset sweep | weak Salamander-only lift; not a workspace default |
| `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` | `sam3_masked_rgb_square_pad` | `0.2752` | `+0.0883` | `+0.1209` vs in-sweep raw control | matched Salamander-only fold-0 sweep | real major lift; keep |
| `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation` | not run | n/a | n/a | pending | no reviewed artifacts | no evidence |
| `experiments/02-preprocessing/005-salamander-spot-baseline-comparison` | `body-masked-local` | `0.1384` | `-0.0486` | `+0.0208` vs raw local control | corrected fold-0 rerun | useful only as negative evidence against spot masking |
| `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation` | `raw-ratio` | `0.1923` | `+0.0053` | `+0.0053` vs A0; `match_ratio` beats count scoring | corrected fold-0 rerun | tiny gain; keep only the `match_ratio` lesson |
| `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search` | `squarepad-body-aliked-ratio` | `0.2459` | `+0.0589` | `+0.0357` vs control mean | grouped 5-fold CV | best reviewed non-TTA branch |
| `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep` | `tta-vflip` | `0.2821` | `+0.0951` | `+0.0499` vs `tta-off` mean | grouped 5-fold CV | real TTA improvement |
| `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep` | `tta-vflip` | `0.2565` | `+0.0695` | `+0.0106` vs body `tta-off` mean | grouped 5-fold CV | above baseline, but too small and unstable to promote |
| `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep` | `default-plus-raw-avg` | `0.2822` | `+0.0952` | `+0.0001` vs grouped-CV control; discovery-only delta was `+0.0527` | discovery + grouped 5-fold CV | tie, not a new improvement |
| `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep` | `k050-b030-mutual-on-raw` | `0.3621` | `+0.1751` | `-0.0026` vs in-sweep control | fold-0 discovery only | diagnostic only; no new gain over control |
| `experiments/05-local-matching/001-salamander-aliked-operating-point` | `le448-kp1536` | `0.3141` | `+0.1271` | `+0.0320` vs exact `008` control (`le384-kp1024`) | grouped 5-fold CV | current best trustworthy config |
| `experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff` | not run | n/a | n/a | pair-benchmark only | pending | not ARI evidence yet |
| `experiments/10-species-specialized/001-salamander-orientation-canonicalization` | `canon-global-top` | `0.2660` | `+0.0790` | `-0.0987` vs `canon-off` control | fold-0 discovery | negative result; do not promote |
| `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry` | `raw-plus-delaunay` | `0.2569` | `+0.0699` | `-0.1078` vs `raw-only` control | fold-0 discovery | negative result on current protocol |
| `experiments/10-species-specialized/003-salamander-anchor-challengers` | not run | n/a | n/a | config pack only | pending | organizational only |
| `experiments/11-ensembles/001-salamander-baseline-row-merge` | not run | n/a | n/a | workflow only | pending | submission workflow, not ARI evidence |
| `experiments/salamander-segmentation` | not run | n/a | n/a | segmentation-only track | pending | preprocessing support track, not yet ARI-backed |

## What Has Actually Improved From Baseline?

If the question is strictly "did this ever beat `0.1870`?", then many runs qualify.
If the question is "what should I trust as the actual improvement chain on the current staged pipeline?", the answer is narrower.

### Trustworthy improvement chain

1. `001-baseline-megadescriptor`: `0.1870`
2. `003-salamander-sam3-mask-crop-ablation` `sam3_masked_rgb_square_pad`: `0.2752`
3. `008-salamander-squarepad-tta-sweep` `tta-vflip`: `0.2821` mean 5-fold ARI
4. `001-salamander-aliked-operating-point` `le448-kp1536`: `0.3141` mean 5-fold ARI

### Important caveat about `007`

`007-salamander-squarepad-local-ari-search` is still important, but it answers a different question:

- it establishes the best reviewed non-TTA branch
- it is grouped 5-fold evidence
- its `0.2459` mean should not be compared naively against `003`'s single-fold `0.2752`

So `007` is part of the decision history, but not a clean numeric rung in a single apples-to-apples ladder.

## Legacy Salamander Track

The legacy Salamander experiments matter as historical context, but they were run on the older flat pipeline. They should not replace staged-package defaults without reruns on `src/animalclef_pipeline/`.

| Legacy experiment | Best ARI | Best variant | Current use |
|---|---:|---|---|
| `experiments/_legacy/salamander/001-salamander-only` | `0.3974` | baseline | historical only |
| `experiments/_legacy/salamander/002-b-sweep` | `0.4051` | `b=50` | historical retrieval clue only |
| `experiments/_legacy/salamander/003-kornia-ablation` | `0.3771` | `both-kornia` | historical channel clue only |
| `experiments/_legacy/salamander/004-fusion-ablation` | `0.3771` | `bagging-multi` | historical fusion clue only |
| `experiments/_legacy/salamander/005-retrieval-graph-sweep` | `0.4072` | `b100-k200-mutual` | historical retrieval clue only |
| `experiments/_legacy/salamander/006-keypoint-sweep` | `0.3974` | `kp1024-k2048-baseline` | historical only |
| `experiments/_legacy/salamander/007-calibration-density-sweep` | `0.3974` | `p08-c420` | historical only |
| `experiments/_legacy/salamander/008-channel-dependence-ablation` | `0.3974` | `no-aliked` | historical only |
| `experiments/_legacy/salamander/009-global-ensemble-sweep` | `0.3771` | `miew-only` | historical only |
| `experiments/_legacy/salamander/010-tta-hflip-sweep` | `0.3974` | `tta-off` | historical only |
| `experiments/_legacy/salamander/011-agglo-only-fast-run` | pending | pending | ignore until completed and ported |

## What To Run Next

### Recommended proof ladder

If the goal is to show the cleanest baseline-to-best improvement story, run these in order.

1. Reproduce the workspace A0 baseline.
   - `sbatch experiments/01-baseline/001-baseline-megadescriptor/train.sbatch`
   - Read `experiments/01-baseline/001-baseline-megadescriptor/artifacts/summary.json`
   - Expected Salamander anchor: `ari_selected ~= 0.1870`

2. Reproduce the large preprocessing jump.
   - `sbatch experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/train.sbatch`
   - Compare:
     - `artifacts/control-raw/summary.json`
     - `artifacts/salamander-sam3-mask-crop-square-pad/summary.json`
   - Expected within-sweep lift: `0.1543 -> 0.2752`

3. Reproduce the robust TTA gain on the square-pad raw ALIKED branch.
   - `sbatch experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/confirm_cv.sbatch`
   - Compare:
     - `artifacts/cross_val/tta-off/cv_summary.json`
     - `artifacts/cross_val/tta-vflip/cv_summary.json`
     - `artifacts/cross_val/comparison_tta_cv_variants.json`
   - Expected grouped-CV lift: `0.2321 -> 0.2821`

4. Reproduce the current best operating-point gain.
   - `sbatch experiments/05-local-matching/001-salamander-aliked-operating-point/confirm_cv.sbatch`
   - Compare:
     - `artifacts/cross_val/le384-kp1024/cv_summary.json`
     - `artifacts/cross_val/le448-kp1536/cv_summary.json`
     - `artifacts/cross_val/comparison_phase_a_cv_variants.json`
   - Expected grouped-CV lift: `0.2821 -> 0.3141`

### Recommended branch checks after the proof ladder

Run these only if you want to prove why nearby branches were not promoted.

5. Non-TTA body branch:
   - `sbatch experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/confirm_cv.sbatch`
   - Purpose: show that `squarepad-body-aliked-ratio` is the best reviewed non-TTA branch at `0.2459`

6. Body-base TTA did not hold up:
   - `sbatch experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/confirm_cv.sbatch`
   - Purpose: show `tta-vflip` only reaches `0.2565` and is not a new default

7. Multiview retrieval did not hold up:
   - `sbatch experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/confirm_cv.sbatch`
   - Purpose: show `default-plus-raw-avg` is only an effective tie with control (`0.2822` vs `0.2821`)

### Full rerun list only if you want absolute completeness

Use this order if you want to re-audit every current Salamander clustering experiment, including the ones that failed to improve:

1. `experiments/02-preprocessing/001-megadescriptor-tta-hflip-sweep/train.sbatch`
2. `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/train.sbatch`
3. `experiments/02-preprocessing/005-salamander-spot-baseline-comparison/train.sbatch`
4. `experiments/02-preprocessing/006-salamander-aliked-body-score-ablation/train.sbatch`
5. `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/confirm_cv.sbatch`
6. `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/confirm_cv.sbatch`
7. `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/confirm_cv.sbatch`
8. `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/confirm_cv.sbatch`
9. `experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/train.sbatch`
10. `experiments/05-local-matching/001-salamander-aliked-operating-point/confirm_cv.sbatch`
11. `experiments/10-species-specialized/001-salamander-orientation-canonicalization/train.sbatch`
12. `experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/train.sbatch`

Do not count these as missing ARI evidence unless you intentionally choose to finish them:

- `experiments/02-preprocessing/004-lizard-sam3-text-box-ablation`
- `experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff`
- `experiments/10-species-specialized/003-salamander-anchor-challengers`
- `experiments/11-ensembles/001-salamander-baseline-row-merge`
- `experiments/salamander-segmentation`

## Bottom Line

The strongest current staged-package answer is:

- baseline A0 Salamander ARI: `0.1870`
- current best trustworthy Salamander ARI: `0.3141`
- best reviewed current-stack gain over baseline: `+0.1271`
- winning config: `sam3_masked_rgb_square_pad` + `tta_vflip=true` + single `wt_aliked_lg` local channel + `local_resize_long_edge=448` + `local_max_kp=1536` + `match_ratio` + `equal_average` with rank normalization + `components`
