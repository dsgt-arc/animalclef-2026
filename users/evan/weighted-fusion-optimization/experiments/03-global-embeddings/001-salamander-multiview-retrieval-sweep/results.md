# Results: 001-salamander-multiview-retrieval-sweep

**Status**: `valid`
**Date Completed**: 2026-03-17
**Author**: Codex
**Decision Impact**: reject promotion; keep the single-view control as the reviewed Salamander multiview default for this stack, and treat `default-plus-raw-avg` as a valid but non-promotable discovery signal

## Summary

`SAL-05` is now fully reviewed end to end. The fold-0 discovery result was real: `default-plus-raw-avg` beat the exact same-sweep control by `+0.0527` ARI (`0.4173` vs `0.3647`) and clearly outperformed the other multiview challengers. But the grouped 5-fold confirmation collapsed that win into an effective tie: mean `ari_selected=0.2822` for `default-plus-raw-avg` versus `0.2821` for `control`, a delta of only `+0.0001`.

The important behavioral finding is that `default-plus-raw-avg` is not a free retrieval upgrade. It consistently makes the retrieval graph sparser than the control, which helps on some folds by removing bad cross-ID edges, but hurts on other folds by dropping too many same-ID links and fragmenting the validation clusters. Because the mean ARI is flat, the variance is higher, and secondary metrics slightly favor the control, this experiment should not change current Salamander defaults or working knowledge.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py`, which uses MegaDescriptor + DBSCAN for `SalamanderID2025` and does not include this repo's SAM3 square-pad preprocessing, ALIKED local matching, or multiview pooling.
- Workspace baseline: `experiments/01-baseline/001-baseline-megadescriptor/results.md`, which reports Salamander `ari_selected=0.1870`.
- Previous reviewed Salamander default: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md`, whose grouped 5-fold `tta-vflip` control is `ari_selected=0.2821`.
- Same-experiment discovery control: `artifacts/discovery/control`, which reproduces the reviewed `008` fold-0 anchor at `ari_selected=0.3647`.

## Key Metrics

### Primary Metric

| Scope | Variant | ARI | Delta vs paired control | Notes |
|------|---------|----:|-------------------------:|-------|
| Discovery fold `0` | `control` | `0.3647` | `0.0000` | exact same-stack control reproduction |
| Discovery fold `0` | `default-plus-raw-avg` | `0.4173` | `+0.0527` | clear fold-0 winner |
| Grouped 5-fold CV mean | `control` | `0.2821` | `0.0000` | lower variance, wins `3/5` folds |
| Grouped 5-fold CV mean | `default-plus-raw-avg` | `0.2822` | `+0.0001` | higher variance, wins `2/5` folds |

### Secondary Metrics

| Scope | Variant | Pairwise F1 | BCubed F1 | Std ARI | Mean singleton rate | Mean pred clusters | Mean sec/fold | Notes |
|------|---------|------------:|----------:|--------:|--------------------:|-------------------:|--------------:|-------|
| Discovery fold `0` | `control` | `0.3802` | `0.6608` | n/a | `0.6585` | `41.0` | n/a | denser control graph |
| Discovery fold `0` | `default-plus-raw-avg` | `0.4341` | `0.6767` | n/a | `0.5789` | `38.0` | n/a | better recall-quality balance on this fold |
| Grouped 5-fold CV mean | `control` | `0.3004` | `0.5805` | `0.0640` | `0.6882` | `45.6` | `2135.2` | slightly better secondary means |
| Grouped 5-fold CV mean | `default-plus-raw-avg` | `0.2963` | `0.5791` | `0.1063` | `0.7062` | `48.4` | `2215.3` | same mean ARI, less stable |

### Fold-by-Fold Delta: `default-plus-raw-avg` Minus `control`

| Fold | ARI delta | Pairwise recall delta | Pairwise precision delta | Cluster delta | Singleton-rate delta | Interpretation |
|------|----------:|----------------------:|-------------------------:|--------------:|---------------------:|----------------|
| `0` | `+0.0682` | `+0.0556` | `+0.0581` | `-3` | `-0.0796` | raw-avg removes noise without fragmenting |
| `1` | `-0.0507` | `-0.0388` | `+0.0928` | `+6` | `+0.0697` | precision up, recall down, clear fragmentation |
| `2` | `-0.0474` | `-0.0526` | `+0.2103` | `+6` | `+0.0516` | same pattern: over-conservative graph |
| `3` | `+0.0511` | `+0.0427` | `+0.0258` | `-3` | `-0.0608` | second fold where sparser retrieval helps |
| `4` | `-0.0207` | `-0.0595` | `+0.1517` | `+8` | `+0.1090` | strongest fragmentation failure |

## Reproducibility

| Field | Value |
|------|-------|
| Base config path | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/config.yaml` |
| Discovery config dir | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/discovery/generated_configs/` |
| Discovery output dir | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/discovery/` |
| Cross-val config dir | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/generated_configs/` |
| Cross-val output dir | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/` |
| Comparison bundles | `artifacts/discovery/comparison_multiview_variants.{json,md}` and `artifacts/cross_val/comparison_cv_variants.{json,md}` |
| Registry paths | `artifacts/discovery/experiment_registry.jsonl`; `artifacts/cross_val/control/experiment_registry.jsonl`; `artifacts/cross_val/default-plus-raw-avg/experiment_registry.jsonl` |
| Discovery job IDs | launcher `28119`; array `28123_[0-7]`; compare `28124` |
| Cross-val job IDs | launcher `28220`; array `28221_[0-1]`; compare `28222` |
| Dataset scope | `SalamanderID2025` only |
| Split strategy / fold | discovery on grouped outer fold `0`; confirmation on grouped outer folds `0..4`; nested tuning inner fold `0/3` |
| Seed | `42` |
| Mean runtime | `2135.2` sec/fold for `control`; `2215.3` sec/fold for `default-plus-raw-avg` |

## Artifact Validity Checks

- Log health: clean. `rg` over the discovery and CV SLURM/log files found no `Traceback`, `ERROR`, `Exception`, or failed-run markers inside the completed runs.
- Partial-dataset caveat: yes. Every discovery and CV fold is Salamander-only, so `submission.csv` intentionally backfills non-Salamander rows with `cluster_error_0`.
- Submission / summary integrity: good. Discovery variants wrote `summary.json`, `submission.csv`, `clusters.csv`, `diagnostics.json`, `experiment_registry.jsonl`, `_status/`, and `done.ok`. The grouped CV relaunch wrote `cv_summary.json`, root `experiment_registry.jsonl`, and per-fold `summary.json`, `submission.csv`, `clusters.csv`, `diagnostics.json`, and `_status/` for both variants.
- Reused outputs or stale artifacts: discovery was produced by the older launcher generation, but the reviewed grouped-CV relaunch is scratch-backed and clean. `slurm-cv-launch-28220.err` shows `TMPDIR=/scratch/esmit61/animalclef-2026/runtime/28220` and `UV_LINK_MODE=clone`.
- Status contract integrity: mixed. Every fold-level `_status/review_bundle.json` is correct and reviewable, but the grouped-CV variant-root `_status/review_bundle.json` is a false negative because the shell wrapper still expects single-run root artifacts (`summary.json`, `submission.csv`) instead of `cv_summary.json` plus fold outputs.
- Trust level: high for the decision itself. The metrics and fold outputs are complete enough to conclude that the discovery win did not hold up in grouped 5-fold CV.

## Pipeline QA

- Config/registry consistency: good on behavior, imperfect on metadata. The generated configs show the intended difference: `control` uses `multiview_modes: []`, while `default-plus-raw-avg` adds `["dataset_default", "none"]` with the same `average` pool and otherwise identical settings.
- Evaluation protocol issues: none that invalidate the comparison. This is the intended fold-0 discovery followed by grouped 5-fold confirmation on the shortlisted variants.
- Implementation concerns:
  - `src/animalclef_pipeline/stages/embed_stage.py` pools multiview similarity by a plain elementwise `mean` or `max`. That means there is no learned per-view weighting or confidence gating; any instability has to come from the views themselves.
  - grouped-CV root `final.json` / `review_bundle.json` still reflect the shell launcher rather than the completed CV aggregate, so they leave `summary_path`, `submission_path`, `registry_path`, and `selected_datasets` wrong or null at the variant root
  - grouped-CV root `experiment_registry.jsonl` entries have `config_path: null`, which weakens provenance even though the generated config files and logs are present
  - `comparison_cv_variants.py` only compares the fold-aggregated metrics already persisted in `cv_summary.json`; recall@K is still not part of the cross-val summary contract
- Error summary: no runtime-blocking experiment errors in the reviewed bundles; the main issues are monitoring/reporting bugs around grouped CV metadata.

## Analysis

The discovery result and the grouped-CV result are both real. The mistake would be treating the fold-0 win as if it were stable. On fold `0`, `default-plus-raw-avg` clearly helped: it improved ARI, Pairwise F1, BCubed F1, pairwise recall, and cluster compactness while also reducing graph density. But once the same comparison was repeated across folds `1..4`, that benefit split cleanly by fold. The raw-avg variant improved folds `0` and `3`, then lost folds `1`, `2`, and `4`, leaving the mean ARI unchanged and the variance much larger.

The artifact pattern is consistent across all five folds: `default-plus-raw-avg` always produces a sparser retrieval graph than the control. Test edges drop from `10,214` to `9,438` on every fold, and mean validation local pairs drop from `3625.6` to `3487.4`. The control therefore is not being beaten by a denser or more permissive graph. Instead, the raw-avg variant behaves like a regularized retrieval graph that removes some candidate edges before local matching and clustering ever see them.

That explains why it worked on the winning folds. On folds `0` and `3`, the control looks slightly over-connected. Raw-avg lowers the selected threshold from `0.92` to `0.90`, still keeps fewer edges overall, and improves both precision and recall at the pair level. In those folds, the extra raw view seems to restore genuinely useful complementary information that the tight `sam3_masked_rgb_square_pad` crop sometimes loses: overall body outline, pose, or background cues that help MegaDescriptor rank true matches more cleanly. The same behavior showed up in discovery, where `default-plus-raw-avg` beat both the single-view control and the more aggressive three-view challenger.

The losing folds show the opposite failure mode. On folds `1`, `2`, and `4`, raw-avg becomes too conservative. Pairwise precision goes up sharply, but pairwise recall drops, predicted cluster counts rise, and singleton rates increase. Fold `4` is the clearest example: `default-plus-raw-avg` raises pairwise precision by `+0.1517` but drops pairwise recall by `-0.0595`, increases cluster count from `29` to `37`, and increases singleton rate by `+0.1090`. That is classic under-connection. The extra raw view is not merely removing bad edges there; it is also suppressing true same-ID links that the single masked-square-pad view kept.

The discovery sweep gives one more useful clue about mechanism: pooling rule matters as much as view choice. `default-plus-raw-max` used the same two views but lost to the control at fold `0` (`0.3541` vs `0.3647`) and was much worse than `default-plus-raw-avg` (`0.4173`). The implementation in `embed_stage.py` simply takes an elementwise maximum or mean across similarity matrices, so the discovery result strongly suggests that the benefit, when it exists, comes from soft averaging across complementary views, not from letting one raw-view spike dominate pairwise similarity.

The web context fits this read. Tursun et al. show that retrieval-time augmentation can help, but the gain depends on which views are pooled and how they are combined; the paper does not treat multiview pooling as uniformly beneficial. Eom et al. argue that viewpoint mismatch is a major retrieval failure mode in animal re-identification, which is a good fit for what we see here: sometimes the raw full-frame view adds useful pose/context information, and sometimes it introduces viewpoint/context noise that makes the graph too fragmented. WildFusion is also directionally consistent with the local artifact story: upstream similarity quality matters, but it has to improve consistently enough for downstream fusion and clustering to benefit.

Bottom line: `default-plus-raw-avg` may have worked better than `control` on fold `0` because the added raw full-frame view supplied complementary context and average pooling softened the resulting scores into a cleaner, lower-noise graph. It did not work better overall because that same sparsifying effect was unstable across folds, and on the harder or sparser folds it removed too many true same-ID links.

## Knowledge Update

- Working-knowledge change required: no
- If no: this experiment is now decision-ready, but the grouped 5-fold result is a non-promotable tie with higher variance. That is not strong enough to change the reviewed Salamander default or add a new current-best retrieval claim.

## Artifacts

| Type | Location |
|------|----------|
| Proposal | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/proposal.md` |
| Base config | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/config.yaml` |
| Discovery compare bundle | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/discovery/comparison_multiview_variants.json` and `.md` |
| Cross-val compare bundle | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/comparison_cv_variants.json` and `.md` |
| Control CV summary | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/control/cv_summary.json` |
| Raw-avg CV summary | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/default-plus-raw-avg/cv_summary.json` |
| Per-fold outputs | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/<variant>/fold_{0..4}/` |
| Root logs | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/slurm-cv-launch-28220.{out,err}`, `slurm-cv-28221_{0,1}.{out,err}`, `slurm-cv-compare-28222.{out,err}` |
| Variant logs | `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/control/run-28225.log`, `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/artifacts/cross_val/default-plus-raw-avg/run-28221.log` |

## Next Steps

- Do not expand the `SAL-05` multiview search space on the current Salamander stack. The reviewed grouped-CV result does not justify more pooled-view variants.
- Fix the grouped-CV status/reporting contract so variant-root review bundles understand `cv_summary.json`, fold-level outputs, and root registry artifacts.
- Revisit Salamander multiview retrieval only if the base stack changes materially or if a more structured view-control idea is available, such as viewpoint-conditioned retrieval rather than unweighted pooling of raw and masked views.
