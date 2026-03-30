# Results: 009-dual-global-combination-shortlist-audit

**Status**: `valid`
**Date Completed**: 2026-03-21
**Author**: Codex
**Decision Impact**: carry `similarity_fuse` forward only as a SeaTurtle-only downstream challenger; keep single-model `miewid-msv3` as the Lynx and Salamander retrieval control; reject `concat` as a general dual-global rule.

## Summary

RET-02 is now fully reviewed on the clean rerun from array `28569` after the experiment-local `concat` embedding-coercion bug from `28557` was fixed and stale artifacts were removed. The result is species-specific rather than universal. Dual-global `similarity_fuse` is the only useful combination rule, and it is only useful on `SeaTurtleID2022`: it beats both single-model controls at every audited `B`, raising one-way `R@300` from the Mega control's `0.8950` to `0.9424` (`+8,849` recovered true pairs) and `mAP@300` from `0.7424` to `0.8329`. On `LynxID2025` and `SalamanderID2025`, `similarity_fuse` sits between Mega and Miew and loses cleanly to the matched `MiewID` control.

`concat` should be treated as a rejected combination rule. Across all three species it tracks the Mega control almost exactly: Lynx `R@300` `0.3556` vs Mega `0.3551`, Salamander `0.4416` vs `0.4407`, SeaTurtle `0.8953` vs `0.8950`. Inference from these near-identical metrics: raw post-concat normalization is not surfacing complementary Miew signal in a useful way under this setup, so there is no reason to carry `concat` forward.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py) uses `MegaDescriptor` for `SalamanderID2025` and `SeaTurtleID2022`, and `MiewID` for `LynxID2025`.
- Workspace retrieval anchor: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md).
- Previous shortlist-stage anchors before RET-02:
  - `LynxID2025`: RET-01 phase-2 `miewid-msv3 + crop_black + hflip` one-way `R@300=0.4412`, mutual `R@300=0.2814`, `mAP@300=0.1882`
  - `SalamanderID2025`: RET-01 phase-1 raw `miewid-msv3` one-way `R@300=0.5066`, mutual `R@300=0.4356`, `mAP@300=0.2366`; RET-01 phase-2 `sam3_masked_rgb_square_pad + tta_vflip` `miewid-msv3` anchor `R@300=0.4897`
  - `SeaTurtleID2022`: RET-01 phase-1 raw `megadescriptor-l-384` one-way `R@300=0.8950`, mutual `R@300=0.8657`, `mAP@300=0.7424`

## Key Metrics

### Primary Metric

| Scope | Best matched single-model control | Dual `similarity_fuse` | Dual `concat` | Decision reading |
|------|-----------------------------------|------------------------|---------------|------------------|
| `SalamanderID2025` | `miewid-msv3 + sam3_masked_rgb_square_pad` `R@300=0.4860`, `MR@300=0.4169`, `mAP@300=0.2128` | `R@300=0.4750` (`-0.0110`), `MR@300=0.3852` (`-0.0316`), `mAP@300=0.1760` (`-0.0367`) | `R@300=0.4416` (`-0.0444`), `MR@300=0.3317` (`-0.0852`), `mAP@300=0.1122` (`-0.1006`) | keep single-model Miew; no dual-global promotion |
| `LynxID2025` | `miewid-msv3 + crop_black + hflip` `R@300=0.4413`, `MR@300=0.2814`, `mAP@300=0.1882` | `R@300=0.4165` (`-0.0248`), `MR@300=0.2500` (`-0.0314`), `mAP@300=0.1654` (`-0.0228`) | `R@300=0.3556` (`-0.0856`), `MR@300=0.2032` (`-0.0782`), `mAP@300=0.1224` (`-0.0658`) | keep single-model Miew; dual hurts |
| `SeaTurtleID2022` | `megadescriptor-l-384` raw `R@300=0.8950`, `MR@300=0.8657`, `mAP@300=0.7424` | `R@300=0.9424` (`+0.0474`), `MR@300=0.9174` (`+0.0518`), `mAP@300=0.8329` (`+0.0905`) | `R@300=0.8953` (`+0.0003`), `MR@300=0.8659` (`+0.0002`), `mAP@300=0.7427` (`+0.0003`) | only species where dual-global is clearly worth downstream ARI follow-up |

### Secondary Metrics

| Scope | Comparison to RET-01 | Observation | Decision reading |
|------|-----------------------|-------------|------------------|
| `LynxID2025` single-model controls | matched RET-01 phase-2 `crop_black + hflip` controls | 009 reproduces RET-01 to numerical noise: Mega deltas are exactly `0.0000`; Miew deltas are `+0.0001` `R@300`, `-0.0000` `MR@300`, `+0.0000` `mAP@300` | combination-rule effect is real, not rerun drift |
| `SeaTurtleID2022` single-model controls | matched RET-01 phase-1 raw controls | 009 reproduces RET-01 exactly for Mega and within `2e-5` on `R@300` for Miew | SeaTurtle sim-fuse gain is attributable to the combination rule |
| `SalamanderID2025` single-model no-TTA square-pad controls | new control requested after RET-01 left square-pad/no-TTA ambiguous | Mega square-pad/no-TTA is essentially flat vs raw Mega (`R@300 -0.0014`) and below RET-01 `square_pad + vflip` (`-0.0092`); Miew square-pad/no-TTA is worse than both raw RET-01 Miew (`R@300 -0.0206`) and RET-01 `square_pad + vflip` (`-0.0037`) | 009 answers the missing RET-01 question negatively; no Salamander preprocessing promotion follows from this audit |
| `concat` behavior across all species | compare to matched Mega controls | `concat` differs from Mega by only `+0.0009` `R@300` on Salamander, `+0.0005` on Lynx, and `+0.0003` on SeaTurtle | treat this as a rejected rule; inference is that post-concat normalization leaves the ranking effectively Mega-dominated in this setup |

## Reproducibility

| Field | Value |
|------|-------|
| Config path(s) | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs) |
| Output dir | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts) |
| Registry path | none; custom retrieval-only audit does not append the standard experiment registry |
| Job ID(s) | rerun array launcher `28569`; child jobs recorded in `_status/final.json` include `28570`, `28571`, `28572`, `28573`, `28578`, `28579`, `28580`, `28581`, `28584`, `28585`, `28588`, and `28569` itself for array task `11` |
| Dataset scope | `SalamanderID2025`, `LynxID2025`, `SeaTurtleID2022`, one species per config |
| Split strategy / fold | protocol `full_labeled_train`; config split fields remain `identity_group_kfold` / fold `0` but are not used to carve a validation fold in this audit |
| Seed | `42` |
| Runtime | 12 single-GPU tasks; per-task runtime ranges from `0:02:46` (`seaturtle-miew-raw`) to `0:35:24` (`salamander-dual-simfuse-squarepad`) |

## Artifact Validity Checks

- Log health: all 12 reviewed rerun tasks exited `0:0`, produced `summary.json`, `summary.md`, `summary_table.csv`, and left `_status/done.ok`. No fatal pipeline exceptions appear in the reviewed rerun artifacts.
- Partial-dataset caveat: this is intentionally a retrieval-only labeled-train audit. No `submission.csv` is expected, and no ARI claim should be made from these outputs alone.
- Submission / summary integrity: every reviewed run directory contains the expected summary files plus per-dataset `query_metrics.json`, `shortlist_pair_metrics.csv`, `directed_pr_curve.csv`, and missing-pair CSVs at `B=300`.
- Reused outputs or stale artifacts: none in the reviewed run. The failed pre-fix launch `28557` was cleaned before rerun `28569`, so the current artifacts come from the fixed script only.
- Status contract integrity: partial. As in RET-01, `_status/review_bundle.json` falsely reports `missing_summary`, `missing_submission`, and `missing_registry` because this custom script does not populate `summary_path` / `registry_path` in `_status/final.json`. Manual artifact review is required.
- Trust level: valid for shortlist-stage combination decisions and for choosing what deserves a downstream ARI run. Not sufficient by itself to change shared current-best settings.

## Pipeline QA

- Config / output consistency: good. The Lynx `crop_black + hflip` and SeaTurtle raw single-model controls reproduce their RET-01 counterparts to numerical noise, so the cross-experiment comparison is clean.
- Evaluation protocol issues: this remains `full_labeled_train` retrieval-only auditing. The result is stage-specific and not directly comparable to clustering ARI.
- Implementation concerns: the reviewed rerun comes after the experiment-local `concat` extractor-unwrapping fix. Current `concat` artifacts are therefore valid for comparison, but they should not be mixed with the failed first launch.
- Warning summary: all Miew-containing tasks still emit the PyTorch checkpoint-load warning about copying checkpoint weights into meta parameters. Lynx and SeaTurtle runs with multiprocessing workers still end with non-fatal cleanup tracebacks (`OSError: [Errno 16] Device or resource busy` on `pymp-*` scratch directories) after the artifacts are already written. Because the matched controls reproduce RET-01 exactly and all tasks exit cleanly, I am not marking RET-02 invalid.
- Error summary: no fatal errors remain in the reviewed rerun artifacts.

## Analysis

SeaTurtle is the only clear win. Dual `similarity_fuse` improves both coverage and ranking over each single-model control at every audited shortlist budget. At `B=300` it recovers `176,017 / 186,777` true pairs, versus `167,168` for the Mega control and `165,034` for the Miew control. The gain is not just at the tail: `R@10`, `R@20`, `R@50`, `R@100`, and `R@300` are all best for `similarity_fuse`, and `mAP@300` jumps to `0.8329`. This is the one RET-02 result that merits a downstream ARI validation run.

Lynx does not support a dual-global move. `miewid-msv3 + crop_black + hflip` remains the best retrieval profile, exactly as RET-01 phase-2 suggested. Dual `similarity_fuse` improves on Mega but still gives back `5,407` true pairs at `B=300` relative to the matched Miew control, and `concat` is essentially indistinguishable from Mega. The practical reading is simple: keep the Miew control, and do not spend more Lynx budget on this dual-global rule.

Salamander also does not support a dual-global move, and RET-02 quietly resolves the missing RET-01 preprocessing question. The new no-TTA square-pad controls show that `sam3_masked_rgb_square_pad` by itself is not a retrieval upgrade on the Miew branch: Miew square-pad/no-TTA is worse than both RET-01 raw Miew and RET-01 square-pad+vflip Miew. Dual `similarity_fuse` lands between Mega and Miew rather than beating Miew, and `concat` again collapses onto the Mega profile. So this experiment does not justify a Salamander backbone flip, a Salamander dual-global promotion, or a preprocessing default change.

`concat` deserves a stronger conclusion than "not best." Across all three species, its metrics are so close to the Mega control that it is not behaving like an independent challenger. That does not prove why it fails, but the most defensible inference from the artifact pattern is that the raw post-concat normalization rule is not exposing useful complementary signal from the Miew block under this setup. Unless the concat definition changes materially, it should be treated as a dead end.

## Knowledge Update

- Working-knowledge change required: no
- Why not: RET-02 is still retrieval-only and the only positive result is the SeaTurtle `similarity_fuse` challenger. That is strong enough to justify a downstream ARI experiment, not strong enough to revise [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md) on its own.

## Artifacts

| Type | Location |
|------|----------|
| Experiment configs | [configs/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/configs) |
| Reviewed outputs | [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts) |
| Launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/train.sbatch) |
| Audit script | [run_shortlist_coverage_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/scripts/run_shortlist_coverage_audit.py) |
| Status bundles | per-run `_status/` directories under [artifacts/](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts) |
| Logs | [artifacts/slurm-28569_0.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/slurm-28569_0.err), [artifacts/slurm-28569_4.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/slurm-28569_4.err), [artifacts/slurm-28569_10.err](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/artifacts/slurm-28569_10.err) |
| Comparison anchor | [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md) |

## Next Steps

- Materialize a SeaTurtle-only downstream ARI experiment that compares the reviewed raw Mega control against dual-global `similarity_fuse`, with `MiewID` kept as the secondary reference.
- Do not launch Lynx or Salamander dual-global follow-ups with the current combination rules; keep `miewid-msv3` as the retrieval control for both branches.
- Retire `concat` from the shortlist-combination backlog unless the concat rule is redesigned materially, for example with different block scaling or learned weighting.
- If Salamander preprocessing is revisited, separate square-pad and TTA effects in a clean factorial ARI run rather than reusing the combined RET-01 phase-2 move.
