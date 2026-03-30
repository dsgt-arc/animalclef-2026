# Results: 005-salamander-a0-random-dirichlet-robustness

**Status**: `pending`
**Last Updated**: 2026-03-18
**Author**: Codex
**Decision Impact**: pending grouped-CV decision on whether `random_dirichlet` is a real improvement over `powell` for Salamander core-4 linear fusion

## Comparison Anchors

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor` Salamander `ari_selected=0.1870`
- Previous best-known reviewed route:
  - `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
  - grouped 5-fold mean `ari_selected=0.4586`
  - raw wildlife core-4 `matches + platt + powell_linear`
- Interrupted broad confirmation pack:
  - `experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix`
  - intentionally stopped after partial folds to replace the broad matrix with this focused robustness check

## Planned Variants

| Variant | Intent |
|---------|--------|
| `agglo-powell-control` | hold the current weighted control constant |
| `agglo-random-dirichlet-default` | test whether the default random simplex search wins over all 5 folds |
| `agglo-random-dirichlet-1024-sparse` | test whether more random coverage and less forced weight spreading raises the ceiling |

## Reproducibility

- Experiment path: `experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness`
- Launcher: `submit_robustness.sbatch`
- Configs:
  - `configs/agglo-powell-control.yaml`
  - `configs/agglo-random-dirichlet-default.yaml`
  - `configs/agglo-random-dirichlet-1024-sparse.yaml`
- Runner script: `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch`
- Dataset: `SalamanderID2025`
- CV protocol: grouped 5-fold, seed `42`

## Active Jobs

- None. Child jobs `28443`, `28444`, and `28445` were canceled on 2026-03-18 before review completion.

Launcher completed:

- `28442`: `submit_robustness.sbatch`

## Notes

- This grouped-CV robustness pack is currently interrupted, not concluded. Any partial artifacts under its output tree should be treated as incomplete and not promotion-worthy.

## Artifact Checks

- Verify each run writes `cv_summary.json`, per-fold `summary.json`, and `_status/final.json`.
- Confirm no run silently falls back away from the requested fusion method or optimizer.
- Compare selected `alpha`, weights, and thresholds across folds before promoting a new default.

## Knowledge Update Note

- Do not update `docs/concepts/working-knowledge.md` unless one of the `random_dirichlet` variants finishes as a reviewed grouped-CV winner over `0.4586`.
