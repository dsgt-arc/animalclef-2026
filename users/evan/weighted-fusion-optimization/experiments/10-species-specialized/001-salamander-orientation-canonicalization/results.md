# Results: 001-salamander-orientation-canonicalization

**Status**: `valid`
**Date Completed**: 2026-03-15
**Author**: Codex
**Decision Impact**: Do not promote metadata-driven orientation canonicalization into the current Salamander default. Skip CV follow-up on this base and revisit only if a materially new reviewed base config or a different canonicalization method becomes available.

## Summary

Fold-0 discovery completed for four Salamander orientation variants on top of the current reviewed `008` `tta-vflip` winner shape. All three canonicalized variants regressed on `ari_selected`, `pairwise_f1`, and `bcubed_f1` versus the non-canonical control, so the phase-1 metadata rotation policy is a negative result on the current base.

The discovery array itself was clean. The only failure was the dependent compare job `28022`, which OOM-killed under `--mem=8G`. Comparison outputs were regenerated locally from the completed run artifacts, and the compare launcher now requests `16G` for future reruns.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`
- Workspace baseline: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md`
- Previous best-known for target species/stage: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md`

## Key Metrics

| Variant | Orientation scope | TTA | `ari_selected` | Delta vs control | `pairwise_f1` | `bcubed_f1` | Components threshold |
|------|-------------------|-----|---------------:|-----------------:|--------------:|------------:|---------------------:|
| `canon-off` | off | `vflip` | `0.3647` | `0.0000` | `0.3802` | `0.6608` | `0.92` |
| `canon-global-top` | global-only | `vflip` | `0.2660` | `-0.0987` | `0.2807` | `0.6164` | `0.92` |
| `canon-global-local-top` | global+local | `vflip` | `0.2575` | `-0.1072` | `0.2764` | `0.6104` | `0.92` |
| `canon-global-local-top-tta-off` | global+local | `off` | `0.2192` | `-0.1455` | `0.2400` | `0.5779` | `0.90` |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/config.yaml` |
| Discovery launcher | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/train.sbatch` |
| Compare launcher | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/train_compare.sbatch` |
| CV launcher | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/confirm_cv.sbatch` |
| Output dir | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/artifacts/discovery/` |
| Registry path | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/artifacts/discovery/experiment_registry.jsonl` |
| Job ID(s) | launcher `28020`; discovery array `28021` (`28021_0`..`28021_3`); compare `28022` OOM; comparison regenerated locally from existing artifacts on `2026-03-15` |
| Dataset scope | `SalamanderID2025` |
| Split strategy / fold | identity-grouped outer fold `0` discovery with nested tuning |
| Seed | `42` |
| Runtime | launcher `00:01:41`; variants `00:28:40` to `00:39:37`; failed compare job `00:00:28` |

## Artifact Validity Checks

- Log health: all four discovery variants completed cleanly with successful `_status/final.json` files and no `Traceback`, `ModuleNotFoundError`, or pipeline crash in the run logs
- Partial-dataset caveat: Salamander-only run; submission backfilled missing benchmark rows with `cluster_error_0`, which is acceptable for local discovery and not for final submission use
- Submission / summary integrity: per-variant `summary.json`, `submission.csv`, `clusters.csv`, and `_status/review_bundle.json` files are present; aggregate comparison outputs were regenerated successfully as `comparison_orientation_variants.json` and `comparison_orientation_variants.md`
- Reused outputs or stale artifacts: no rerun of the expensive discovery jobs was needed; only the failed compare aggregation step was re-executed from completed summaries and cluster outputs
- Status contract integrity: good for all four run directories; the compare job itself is not status-instrumented and failed before writing aggregate outputs
- Trust level: valid fold-0 discovery result and decision-ready for this search branch; not a 5-fold universal claim

## Pipeline QA

- Config/registry consistency: the `canon-off` control reproduces the current reviewed `008` fold-0 anchor exactly at `ari_selected=0.3647`, so the experiment is using the intended best-known baseline shape
- Evaluation protocol issues: this is a matched fold-0 discovery sweep only; no CV was launched because no canonicalized challenger beat the control
- Implementation concerns: none found in the discovery run artifacts; the observed regression appears experimental rather than caused by runtime failure
- Error summary: compare job `28022` OOM-killed because `train_compare.sbatch` requested only `8G`; future reruns are patched to `16G`

## Analysis

The result is directionally consistent across all three challengers:

- metadata rotation to `top` hurt ARI even when applied only to the global branch
- applying the same canonicalization to both global and local made the regression slightly worse
- turning off `vflip` TTA after canonicalization made the result substantially worse again

`ari_components` rose slightly for the canonicalized runs, but the primary selection metric and both pairwise / BCubed summaries all dropped. On the current Salamander base, the simple metadata rotation policy is not improving identity separation in a way that survives clustering threshold selection.

## Knowledge Update

- Working-knowledge change required: yes
- If yes: record this as a `supported` negative result for the current Salamander `008`-style base and keep orientation canonicalization disabled by default

## Artifacts

| Type | Location |
|------|----------|
| Base config | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/config.yaml` |
| Discovery materializer | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/scripts/materialize_orientation_configs.py` |
| Discovery comparison JSON | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/artifacts/discovery/comparison_orientation_variants.json` |
| Discovery comparison Markdown | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/artifacts/discovery/comparison_orientation_variants.md` |
| Discovery registry | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/artifacts/discovery/experiment_registry.jsonl` |
| Proposal | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/proposal.md` |
| Results | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/results.md` |

## Next Steps

- Do not launch `confirm_cv.sbatch` for SAL-13 on the current base
- Keep orientation canonicalization disabled for current Salamander ARI-first runs
- Revisit only after a materially new reviewed Salamander best config appears, or if a stronger canonicalization method replaces simple metadata label rotation
