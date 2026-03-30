# Results: 012-salamander-spot-shortlist-audit

**Status**: `valid`
**Date Completed**: 2026-03-21
**Author**: Codex
**Decision Impact**: reject `geometry_rrf` as a Salamander retrieval branch; keep `spot_global_rrf` as a narrow retrieval-only challenger worth one downstream check, but do not promote any spot-derived retrieval default from this audit alone.

## Summary

The rerun-jsonfix outputs `28623` and `28624` completed cleanly and are valid for review. The result is split cleanly by branch: `geometry_rrf` is a negative result, while `spot_global_rrf` is a small positive shortlist gain over the matched Salamander control.

At `B=300`, `spot_global_rrf` raises one-way recall from `0.4847` to `0.4915` and mutual recall from `0.4164` to `0.4219`, while also nudging `mAP@300` from `0.2126` to `0.2185`. `geometry_rrf` goes the other direction: one-way recall falls to `0.4778`, mutual recall falls to `0.4004`, and `mAP@300` collapses to `0.1084`. This is retrieval-only evidence, so it justifies a narrow follow-up for `spot_global_rrf`, not a working-knowledge promotion.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses `MegaDescriptor` for Salamander, but this audit is matched instead to the workspace Salamander retrieval control.
- Workspace retrieval control: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md) keeps `miewid-msv3 + sam3_masked_rgb_square_pad` as the Salamander shortlist control at one-way `R@300=0.4860`, mutual `R@300=0.4169`, `mAP@300=0.2128`.
- Previous negative spot references: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/005-salamander-spot-baseline-comparison/results.md), [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md), and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/results.md).

## Key Metrics

### Primary Metric

Primary metric here is same-ID one-way shortlist recall at `B=300`.

| Scope | Control | Auxiliary-only | Fused | Delta vs control | Decision reading |
|------|---------|----------------|-------|------------------|------------------|
| `geometry_rrf` | `0.4847` | `0.3514` | `0.4778` | `-0.0069` | reject; auxiliary geometry is too weak and harms fused coverage |
| `spot_global_rrf` | `0.4847` | `0.4714` | `0.4915` | `+0.0069` | small positive retrieval challenger, not a default |

### Secondary Metrics

| Scope | Mutual `R@300` | `mAP@300` | Added true pairs @300 | Net missing true pairs | Notes |
|------|----------------|-----------|------------------------|------------------------|-------|
| Control | `0.4164` | `0.2126` | n/a | `1125` missed | reproduced RET-02 control to numerical noise |
| `geometry_rrf` fused | `0.4004` | `0.1084` | `38` | `1140` missed | gained some new pairs, but lost `53` control true pairs for net `-15` |
| `spot_global_rrf` fused | `0.4219` | `0.2185` | `44` | `1110` missed | gained `44` new true pairs and lost `29`, for net `+15` |

## Reproducibility

| Field | Value |
|------|-------|
| Config path | [salamander-miew-squarepad.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/configs/salamander-miew-squarepad.yaml) |
| Output dirs | [salamander-miew-squarepad-geometry-rrf-both-rerun-jsonfix](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/artifacts/salamander-miew-squarepad-geometry-rrf-both-rerun-jsonfix), [salamander-miew-squarepad-spot-global-rrf-rerun-jsonfix](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/artifacts/salamander-miew-squarepad-spot-global-rrf-rerun-jsonfix) |
| Registry path | none; this custom retrieval-only audit does not append the standard experiment registry |
| Job ID(s) | `28623` (`geometry_rrf`, `geometry_channel=both`), `28624` (`spot_global_rrf`) |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | protocol `full_labeled_train`; config split fields remain `identity_group_kfold` / fold `0` but are not used to carve a validation fold |
| Seed | `42` |
| Runtime | `28623`: `0:41:22`; `28624`: `0:43:52` |

## Artifact Validity Checks

- Log health: rerun jobs `28623` and `28624` exited `0:0`, wrote `summary.json`, `summary.md`, `summary_table.csv`, and left `_status/done.ok`. No fatal errors or warning signatures were found in [slurm-28623.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/slurm-28623.err) or [slurm-28624.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/slurm-28624.err).
- Partial-dataset caveat: this is intentionally a retrieval-only labeled-train audit. No `submission.csv` is expected, and no ARI claim should be made from these outputs alone.
- Submission / summary integrity: the rerun dirs contain per-dataset `control`, `auxiliary_only`, and `fused_variant` shortlist metrics, query metrics, PR curves, missing-pair CSVs, and added-true-pair CSVs at `B=300`.
- Reused outputs or stale artifacts: the pre-fix output dirs from `28611` and `28612` were removed during cleanup because they were superseded by the reviewed `*-rerun-jsonfix` reruns. The SLURM logs remain for failure forensics.
- Status contract integrity: repaired. The rerun `_status/final.json` and `_status/review_bundle.json` now point at `summary.json` and correctly mark this retrieval-only audit as not expecting `submission.csv` or the standard experiment registry.
- Trust level: valid for shortlist-stage branch selection and for deciding whether a spot-derived retrieval branch deserves a downstream ARI or `pipeline_val` check.

## Pipeline QA

- Config / output consistency: good. Both reruns use the same base config and differ only by launcher `EXTRA_ARGS`, which matches the reviewed variant names in `summary.md`.
- Evaluation protocol issues: this is `full_labeled_train`, not `pipeline_val`, and it does not run clustering. Treat the result as shortlist evidence only.
- Implementation concerns: none found in the rerun outputs. The reviewed reruns come after the shared JSON-serialization fix in [experiments/04-retrieval-graph/_shortlist_audit_utils.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/_shortlist_audit_utils.py), and the initial reporting bug does not affect the rerun metrics.
- Error summary: the original `28611` and `28612` failures were late reporting failures only; no retrieval or spot-scoring bug was found in the rerun metrics.

## Analysis

`geometry_rrf` is not a near miss. Its auxiliary branch is weak by itself at one-way `R@300=0.3514` and `mAP@300=0.0476`, and the fused branch stays below the control on both one-way and mutual recall. The complementarity signal is misleading if read only from “added true pairs”: the fused branch does recover `38` true pairs the control missed, but it also gives up `53` true pairs the control had, producing a net `-15` result and a much worse ranking profile. This matches the repo’s earlier negative geometry evidence and is enough to retire this retrieval route without more shortlist budget.

`spot_global_rrf` is different. The auxiliary spot-masked global branch is already close to the control by itself at one-way `R@300=0.4714` and `mAP@300=0.2029`, so the fused result is not being carried by noise. The fused branch lifts one-way `R@300` to `0.4915`, mutual `R@300` to `0.4219`, and `mAP@300` to `0.2185`. The gain is still small: it adds `44` new true pairs but drops `29` control true pairs, for a net `+15`. That is enough to keep it alive as a retrieval challenger, but not enough to promote it as a new Salamander default or to overrule the earlier negative downstream spot literature.

The practical read is narrow. Spot-derived geometry is a dead end on the current Salamander shortlist stack. Spot-masked global retrieval is not dead, but the gain is modest enough that the next step should be a single downstream check, not a broad promotion or a large spot-branch matrix.

## Knowledge Update

- Working-knowledge change required: no
- If no: this is retrieval-only evidence and the observed `spot_global_rrf` gain is too small and stage-specific to change the shared ARI-backed Salamander defaults.

## Artifacts

| Type | Location |
|------|----------|
| Config | [salamander-miew-squarepad.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/configs/salamander-miew-squarepad.yaml) |
| Reviewed outputs | [salamander-miew-squarepad-geometry-rrf-both-rerun-jsonfix](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/artifacts/salamander-miew-squarepad-geometry-rrf-both-rerun-jsonfix), [salamander-miew-squarepad-spot-global-rrf-rerun-jsonfix](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/artifacts/salamander-miew-squarepad-spot-global-rrf-rerun-jsonfix) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/train.sbatch) |
| Audit script | [run_salamander_spot_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/scripts/run_salamander_spot_shortlist_audit.py) |
| Logs | [slurm-28623.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/slurm-28623.err), [slurm-28624.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/slurm-28624.err) |

## Next Steps

- Do not launch more `geometry_rrf` shortlist variants on the current Salamander stack.
- If a spot-derived Salamander retrieval follow-up is worth one more step, carry only `spot_global_rrf` into a narrow `pipeline_val` or downstream ARI check against the same matched global control.
- Keep the `*-rerun-jsonfix` outputs as the source of truth; the stale pre-fix output dirs have already been removed.
