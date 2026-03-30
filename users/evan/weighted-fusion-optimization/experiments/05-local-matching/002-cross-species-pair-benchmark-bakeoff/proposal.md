# Proposal: 002-cross-species-pair-benchmark-bakeoff

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `pair-benchmark PR-AUC` for matcher pruning only; full promotion still requires ARI in `MAT-02`
- Target scope: `LynxID2025`, `SalamanderID2025`, and `SeaTurtleID2022` single-channel local matcher screening
- Decision target: which local channels deserve species-level ARI sweeps in `MAT-02`, and which channels should be dropped before spending grouped-CV budget

## Current Setup Status

- This is the materialized `MAT-01` experiment from the backlog.
- The experiment is intentionally single-channel per config. The current `pair-bench` runner can only report exact matcher wall time when one local channel is active in a run.
- The launch surface defaults to the fast stage only. `wt_loftr` is wired as a separate slow stage because it should not consume the first screening pass by default.

## Hypothesis

The absolute best local channel will be species-specific rather than universal. A shortlist-first pair benchmark can cheaply remove weak channels before the expensive ARI search, but only if each variant is evaluated on the same benchmark pair set and only if runtime is measured on true single-channel runs.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which is global-only and does not use this repo's local matching stack.
- Workspace baselines:
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew/results.md), Lynx `ari_selected=0.1940`
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md), Salamander 5-fold mean `ari_selected=0.2821`
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor/results.md), SeaTurtle `ari_selected=0.7389`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) species table and Lynx / Salamander / SeaTurtle entries

## Background

The 2025 first-place AnimalCLEF paper and the current local-matching documentation both point toward a species-specialized global-plus-local stack, not one universal matcher. The current codebase supports wildlife-tools LightGlue channels, Kornia local channels, and a restricted LoFTR path. A source audit also found two constraints that matter for a rigorous bakeoff:

- pair benchmark pairs are sampled from the retrieval shortlist, not from all possible image pairs
- exact local runtime is only trustworthy when exactly one local channel is active in the run

That means the first pruning stage should be one config per `species x channel`, not a single multi-channel config per species.

## Method

### Approach

Freeze one species-specific global anchor per labeled species, materialize one local channel per config, run `pair-bench`, then compare only after checking that every variant for a species used the same benchmark pairs and the same global baseline scores.

### Setup

| Component | Details |
|-----------|---------|
| Experiment root | [002-cross-species-pair-benchmark-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff) |
| Base config: Lynx | [base-lynx-miew.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-lynx-miew.yaml) |
| Base config: Salamander | [base-salamander-tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-salamander-tta-vflip.yaml) |
| Base config: SeaTurtle | [base-seaturtle-megadescriptor.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-seaturtle-megadescriptor.yaml) |
| Materializer | [materialize_pair_benchmark_configs.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/scripts/materialize_pair_benchmark_configs.py) |
| Comparator | [compare_pair_benchmark_variants.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/scripts/compare_pair_benchmark_variants.py) |
| Default launch stage | `fast` |
| Slow follow-up stage | `wt_loftr` only |

### Procedure

1. Materialize generated configs for the selected species and channel stage.
2. Run one `pair-bench` job per materialized config.
3. Before ranking channels, verify that:
   - benchmark pair indices and labels match across all variants of a species-stage group
   - `global` pair-benchmark metrics are identical across that same group
   - each run emitted exactly one non-global matcher metric and exact runtime-per-pair
4. Rank channels by `pr_auc`, then inspect `roc_auc`, score separation, finite-score rate, and runtime-per-pair.
5. Promote only the top `3` channels per species, plus at most one runtime-efficient close challenger, into `MAT-02`.

### Variables

- **Independent**:
  - species: `LynxID2025`, `SalamanderID2025`, `SeaTurtleID2022`
  - fast channels: `wt_superpoint_lg`, `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg`, `kornia_keynet_adalam`, `kornia_keynet_smnn`, `kornia_disk_adalam`, `kornia_disk_smnn`
  - slow channel: `wt_loftr`
- **Dependent**:
  - pair-benchmark `pr_auc`
  - pair-benchmark `roc_auc`
  - pair-benchmark runtime per pair
  - finite-score rate
  - positive-minus-negative score separation
- **Controlled**:
  - one local channel per config
  - one fixed global anchor per species
  - one fixed benchmark pair set per species-stage group
  - conservative worker settings to reduce DataLoader / CUDA instability

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| Pair-benchmark PR-AUC | ranking metric for this pruning stage because it is more informative than ROC-AUC under pair imbalance |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| ROC-AUC | pair ranking quality cross-check |
| Runtime per pair | screening cost and practical deployability |
| Finite-score rate | failure coverage diagnostic |
| Score separation | crude positive-vs-negative margin diagnostic |

### Success Criteria

- Confirm if: each species produces a stable ranking with consistent pair sets and at least `3` viable channels worth pushing to ARI sweeps
- Strong promotion if: the top channels are clearly separated on PR-AUC without a severe runtime penalty
- Reject if: a variant changes the benchmark pair set, loses exact runtime reporting, or emits multiple non-global matcher outputs in what should be a single-channel run

### Decision Rule

- Do not update working knowledge from `MAT-01` alone.
- Use `MAT-01` only to prune the search space for `MAT-02`.
- ARI remains the final competition decision metric; this stage is diagnostic and gatekeeping only.

## Limitations

- Pair benchmark is shortlist-based and is not a substitute for grouped-CV ARI.
- Exact runtime is only meaningful because this experiment is deliberately materialized as single-channel variants.
- `wt_loftr` remains a restricted code path in this repo, so even a good pair-benchmark result should still be treated cautiously until ARI is checked.
