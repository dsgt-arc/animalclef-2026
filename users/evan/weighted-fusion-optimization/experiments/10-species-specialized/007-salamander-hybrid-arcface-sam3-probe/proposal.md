# Proposal: 007-salamander-hybrid-arcface-sam3-probe

**Status**: `approved`
**Created**: 2026-03-19
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` only
- Decision target: determine whether a standalone hybrid script with Salamander SAM3 square-pad preprocessing and a dual-backbone ArcFace refinement is strong enough to justify upstreaming into `src/`

## Hypothesis

Keeping the hybrid-script structure local to an experiment, but swapping in the workspace's best-reviewed Salamander SAM3 preprocessing (`sam3_masked_rgb_square_pad`, plus the reviewed `tta_vflip` image-view setting) and adding a dual-backbone ArcFace branch, should beat the weaker SAM3-only preprocessing anchors and may be competitive enough to justify a later `src/` integration.

## Compare Against

- Competition host baseline: [examples/animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py)
- Workspace baseline: [001-baseline-megadescriptor/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md) Salamander `ari_selected=0.1870`
- Previous best-known Salamander preprocessing anchor: [003-salamander-sam3-mask-crop-ablation/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md) `sam3_masked_rgb_square_pad` fold-0 `ari_selected=0.2752`
- Previous best-known Salamander square-pad TTA anchor: [008-salamander-squarepad-tta-sweep/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md) `tta-vflip` 5-fold mean `ari_selected=0.2821`
- Current overall Salamander best-known: [002-salamander-a0-wildlife-multichannel-route-decision/results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md) `ari_selected=0.4586`
- Working-knowledge entry to challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) Salamander current-best rows

## Background

`SAL-14` was already reserved for Salamander dual-backbone ArcFace work, but it was still blocked on code. The user explicitly wants the public hybrid script tried as a separate experiment first, not immediately merged into `src/`. This materializes that path while keeping the evaluation fair by reusing the repo's grouped-CV split logic, Salamander SAM3 preprocessing implementation, and clustering metric functions.

## Method

### Approach

Keep the hybrid pipeline as an experiment-local standalone script. Use:

- repo dataset loading and grouped CV split logic
- repo SAM3 Salamander square-pad preprocessing
- repo clustering metrics (`ARI`, Pairwise F1, BCubed F1, cluster profile)
- standalone hybrid stages for candidate selection, isotonic calibration, Powell fusion, and optional XGBoost refinement
- a new experiment-local dual-backbone ArcFace branch added as an extra retrieval/fusion signal

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025` train identities only, grouped 5-fold CV, default scout fold `0` |
| Compute | 1 GPU, standalone script under `experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/` |
| Dependencies | existing project venv, now including `xgboost` |
| Code | repo preprocessing / metrics helpers plus experiment-local `hybrid_arcface_salamander.py` |

### Procedure

1. Load Salamander metadata from the competition dataset and split by identity-grouped CV.
2. Apply `sam3_masked_rgb_square_pad` preprocessing and the current reviewed `tta_vflip` view setting.
3. Run the standalone hybrid pipeline with MegaDescriptor, Miew, local channels, isotonic calibration, Powell fusion, and ArcFace refinement.
4. Evaluate with the same ARI / Pairwise F1 / BCubed F1 functions used in `src/`.

### Variables

- **Independent**: ArcFace refinement, hybrid fusion weights, candidate union including ArcFace neighbors
- **Dependent**: `ari_selected`, Pairwise F1, BCubed F1, singleton and cluster-size diagnostics
- **Controlled**: Salamander dataset scope, grouped CV protocol, SAM3 square-pad preprocessing, metric implementation

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | Competition objective and main promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | Pair-level clustering quality |
| BCubed F1 | Cluster assignment quality with singleton sensitivity |
| Runtime | Practical cost of the standalone script |
| Cluster profile | Number of clusters, singleton rate, cluster size spread |
| Shortlist true-pair coverage | Count and recall of same-ID Salamander pairs captured by the candidate shortlist |

### Baseline

- Weak positive bar: beat the reviewed SAM3 square-pad anchors (`0.2752` fold-0, `0.2821` 5-fold mean on the branch-local TTA sweep)
- Strong promotion bar: materially challenge the current overall Salamander leader at `0.4586`

### Success Criteria

- **Confirm if**: the standalone script clearly beats the SAM3 square-pad preprocessing anchors and shows enough upside to justify an upstream design pass
- **Reject if**: it stays below the reviewed SAM3 square-pad branch or only matches it at much higher complexity

### Decision Rule

- Keep this as an experiment-local probe unless ARI is strong enough to justify code maintenance in `src/`.
- Do not update working knowledge from scaffolding alone; only reviewed artifact-backed results can change defaults.

## Limitations

- This is intentionally not a `src/` integration yet, so output contracts are lighter than the production runner.
- `xgboost` is now installed in the workspace venv, so the staged configs can exercise the refinement path directly.
