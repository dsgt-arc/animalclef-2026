# Working Knowledge

This file is the shared, revisable record of what we currently believe is true from experiments in `users/evan/weighted-fusion-optimization`.

Use it for statements like:

- "Current best-known Salamander global preprocessing is `sam3_masked_rgb_square_pad`."
- "Current evidence suggests horizontal flip helps more than TTA4 for this setup."
- "This older conclusion is stale because the masking pipeline changed."

## Update Rules

- Update this file only from completed, artifact-backed experiment results.
- ARI is the primary metric for competition decisions. Secondary metrics should be recorded, but they do not override ARI unless the user explicitly wants a different objective.
- When a new result supersedes an older one, update both the species table and any affected detailed entry.
- Do not silently delete old conclusions. Mark them `stale` or `invalidated` and explain why.

## Status Policy

### Knowledge entry status

- `current-best`: best-known choice for the stated scope based on current reviewed evidence
- `supported`: useful conclusion supported by evidence, but not the current default or not fully dominant
- `stale`: once-useful conclusion that is no longer current because the search space or evidence moved on
- `invalidated`: conclusion no longer trustworthy because the pipeline, artifacts, or implementation were wrong
- `gap`: no ARI-backed conclusion is available yet

### Experiment result status

Use these in experiment `results.md` files:

- `pending`
- `valid`
- `stale`
- `invalidated`

## Current Best-Known By Species

| Scope | Current best-known setting | Primary ARI evidence | Status | Notes |
|------|----------------------------|----------------------|--------|-------|
| Overall labeled benchmark default | `002-lynx-crop-black-ablation` `lynx-crop-black` all-dataset run | weighted ARI `0.5424` vs `0.5350` for `001-baseline-megadescriptor` | `current-best` | ARI-first overall default among reviewed full-dataset runs; Pairwise/BCubed regress, so keep this under review if objective changes |
| LynxID2025 | `002-lynx-miew-cropblack-local-bakeoff` `crop-black-wt-aliked-lg` | ARI `0.3360` in `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff` | `current-best` | Strongest reviewed Lynx ARI so far, but still discovery-only fold-0 evidence pending confirmation |
| SalamanderID2025 | `002-salamander-a0-wildlife-multichannel-route-decision` raw core-4 `platt + powell_linear` | 5-fold mean ARI `0.4586` in `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/artifacts/cross_val/k300_b300/finalist_fusion/002-sal21raw-k300_b300-finalist_fusion-wt-aliked-lg--wt-disk-lg--wt-sift-lg--wt-superpoint-lg-cal-platt-fusion-powell-linear` | `current-best` | Completed and reviewed `SAL-21` multichannel winner; beats the raw `equal_average` runner-up `0.4039`, the best ratio branch `0.4299`, the `SAL-20` single-channel control `0.3831`, and `SAL-08` `0.3141` |
| SeaTurtleID2022 | `001-baseline-megadescriptor-a0` raw global-only MegaDescriptor baseline | ARI `0.7389` in `experiments/01-baseline/001-baseline-megadescriptor` | `current-best` | Best reviewed SeaTurtle ARI in currently audited results |
| TexasHornedLizards | No ARI-backed current best yet | no local validation ARI available in current workspace baselines | `gap` | Host baseline uses MiewID, but local ARI-based selection is unavailable without labeled validation data |

## Writing Rules

- Prefer "current best-known" over "best" unless the evidence is unusually strong.
- Tie every claim to a concrete experiment path and metric.
- Mark stale or invalidated findings instead of silently deleting history.
- Keep entries short enough to scan.

## Entry Template

### [Scope]

- Status: `current-best | supported | stale | invalidated | gap`
- Claim: [one sentence in plain English]
- Evidence: [experiment path(s) and the metric(s) that support the claim]
- Why it matters: [how this should change future work]
- Default action: [what future experiments should now use, compare against, or stop doing]
- Revisit when: [what change or new evidence should trigger re-checking this]
- Updated: YYYY-MM-DD

## Current Entries

### SalamanderID2025 / Core-4 Calibrated Wildlife Fusion on Raw A0

- Status: `current-best`
- Claim: Current best-known reviewed Salamander configuration is the raw-A0 core-4 wildlife fusion stack with `wt_aliked_lg`, `wt_disk_lg`, `wt_sift_lg`, and `wt_superpoint_lg`, scored with raw counts, calibrated with `platt`, and fused with `powell_linear`.
- Evidence: `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision` completed run `002-sal21raw-k300_b300-finalist_fusion-wt-aliked-lg--wt-disk-lg--wt-sift-lg--wt-superpoint-lg-cal-platt-fusion-powell-linear` gives grouped 5-fold mean `ari_selected=0.4586`, `ari_agglo=0.4941`, `pairwise_f1=0.4723`, and `bcubed_f1=0.6664`; this beats the same raw core-4 stack with `equal_average` (`0.4039`), the best ratio-based multichannel branch (`0.4299`), the best reviewed single-channel raw-A0 control from `SAL-20` (`0.3831`), and the older `SAL-08` result (`0.3141`). The broader all-matchers check in `experiments/07-fusion/003-salamander-a0-all-matchers-platt` then fell back to `0.3490`, which supports keeping the narrower core-4 stack as the default.
- Why it matters: This is now the right Salamander ARI-first comparison anchor. New Salamander local, calibration, fusion, or ensemble work should prove gains against this completed run rather than against the older single-channel `SAL-20` control or the earlier `equal_average` runner-up.
- Default action: Use the completed `SAL-21` raw `platt + powell_linear` core-4 config as the Salamander default comparison point. Treat raw `platt + equal_average` as the simpler runner-up reference, and do not use naive all-channel equal-weight fusion as the default extension path.
- Revisit when: a later reviewed grouped-CV Salamander run exceeds `0.4586`, or a material change to the fusion implementation invalidates the current route comparison.
- Updated: 2026-03-18

### SalamanderID2025 / Raw-A0 Wildlife Single-Channel Route

- Status: `supported`
- Claim: On the reviewed raw-A0 single-channel wildlife track, Salamander should use raw counts plus `platt`, not `match_ratio + platt`, and `wt_disk_lg` is the strongest single-channel control.
- Evidence: `experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision` grouped 5-fold CV gives `wt_disk_lg` `matches + platt` mean `ari_selected=0.3831`, ahead of `wt_aliked_lg` `matches + platt` `0.3257`, `wt_disk_lg` `match_ratio + platt` `0.2693`, and `wt_aliked_lg` `match_ratio + platt` `0.2606`.
- Why it matters: This closes the score-route argument for the narrow wildlife single-channel branch. Future Salamander wildlife controls should no longer spend budget on `match_ratio + platt` unless the scoring implementation changes materially.
- Default action: Use `wt_disk_lg` `matches + platt` as the single-channel raw-A0 wildlife control, and treat `wt_aliked_lg` `matches + platt` as the branch-local runner-up rather than the default.
- Revisit when: a later grouped-CV wildlife run with a changed shortlist, scorer, or calibration path beats `0.3831`, or a code change invalidates the current route comparison.
- Updated: 2026-03-18

### SalamanderID2025 / Kornia Raw-A0 Discovery Shortlist

- Status: `supported`
- Claim: Current reviewed Kornia discovery evidence says the only credible raw-A0 calibrated Kornia finalists are `kornia_disk_smnn + platt` and `kornia_disk_lg + platt`, with `platt` clearly preferable to `isotonic` on the strongest channels.
- Evidence: `experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder` reviewed fold-0 results rank `kornia_disk_smnn + platt` first at `ari_selected=0.4173`, `kornia_disk_lg + platt` second at `0.3734` after the LightGlue constructor fix, and `kornia_keynet_smnn + platt` third at `0.3524`; the strongest isotonic runs are lower at `0.3267` (`kornia_disk_lg`) and `0.3171` (`kornia_disk_smnn`).
- Why it matters: Kornia is still a live challenger track, but the search space is now narrow. There is no reason to spend more Salamander budget on `adalam` variants or on Kornia `isotonic` before grouped-CV confirming the top `platt` variants.
- Default action: If Kornia gets grouped-CV budget, spend it on `kornia_disk_smnn + platt` first and `kornia_disk_lg + platt` second. Treat the original `kornia_disk_lg` failures as implementation history, not as negative algorithmic evidence.
- Revisit when: grouped-CV Kornia confirmation changes the ranking, or the Kornia matcher implementation changes again.
- Updated: 2026-03-18

### SalamanderID2025 / Global Preprocessing

- Status: `current-best`
- Claim: Current best-known Salamander global preprocessing is `sam3_masked_rgb_square_pad`.
- Evidence: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation` with `ari_selected=0.2752`, beating raw (`0.1543`), direct masked resize (`0.1844`), and full-frame square pad (`0.2534`).
- Why it matters: Use this as the base Salamander global view when the goal is best absolute ARI; `007` and `008` now add stronger local and TTA layers on top of this same base.
- Default action: Start Salamander ARI-focused runs from `sam3_masked_rgb_square_pad` and require new preprocessing variants to beat `0.2752` on comparable evaluation before replacing it.
- Revisit when: a stronger Salamander run on the same evaluation protocol beats `0.2752`, or the split/evaluation setup changes materially.
- Updated: 2026-03-13

### SalamanderID2025 / TTA on Square-Pad Raw ALIKED Base

- Status: `current-best`
- Claim: On the raw ALIKED square-pad Salamander branch, `tta_vflip=true` remains the right TTA choice, and the reviewed best operating point on top of that branch is now `SAL-08` `le448-kp1536`.
- Evidence: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep` fixed 5-fold CV gives `tta-vflip` mean `ari_selected=0.2821`, beating `tta-hflip` `0.2465` and `tta-off` `0.2321`; `experiments/05-local-matching/001-salamander-aliked-operating-point` then improves the same branch to `le448-kp1536` mean `ari_selected=0.3141`, ahead of `le448-kp3072` `0.3082`, `le448-kp2048` `0.3034`, `le384-kp1536` `0.2896`, and the exact `384 / 1024` control `0.2821`.
- Why it matters: Keep `tta_vflip=true` in the Salamander default stack, but stop treating bare `008` `tta-vflip` as the best reviewed endpoint. The right ARI-first comparison anchor is now the same branch with the stronger `448 / 1536` local operating point.
- Default action: Use `experiments/05-local-matching/001-salamander-aliked-operating-point/artifacts/cross_val/generated_configs/le448-kp1536.yaml` as the branch-local TTA/ALIKED control, but use the completed `SAL-21` core-4 calibrated fusion run as the overall Salamander comparison anchor.
- Revisit when: a later Salamander run beats `0.3141` on comparable 5-fold evaluation, or the local matcher / score-mode implementation changes enough that the `SAL-08` operating-point curve must be rechecked.
- Updated: 2026-03-17

### SalamanderID2025 / TTA on Body-Masked ALIKED Base

- Status: `supported`
- Claim: On the reviewed `007` body-masked ALIKED base, `tta_vflip` is the best TTA option, but the gain is too small and unstable to replace either the body no-TTA control or the stronger TTA-enabled Salamander defaults.
- Evidence: `experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep` 5-fold CV gives body `tta-vflip` mean `ari_selected=0.2565`, only `+0.0106` above body `tta-off` `0.2459`, with fold wins split `2/5` for `tta-vflip`, `2/5` for `tta-off`, and `1/5` for `tta-hflip`; it still trails raw-base `008` `tta-vflip` at `0.2821` and the reviewed `SAL-08` winner `le448-kp1536` at `0.3141`.
- Why it matters: This closes the old open question from `007` and `008`. Body-base TTA is not the right promotion path on the current stack, so future ARI-first work should move to stronger operating-point changes instead.
- Default action: Keep `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml` as the non-TTA body control, and compare TTA-enabled Salamander runs against the stronger `008` branch and the pending `SAL-08` candidate rather than adopting `009` body `tta-vflip`.
- Revisit when: the body-masked branch changes materially enough that TTA could plausibly behave differently, and a new body-base sweep clearly beats both `0.2459` body `tta-off` and the relevant reviewed TTA control on comparable 5-fold evaluation.
- Updated: 2026-03-16

### SalamanderID2025 / ALIKED Operating Point on TTA Base

- Status: `supported`
- Claim: On the `tta_vflip` Salamander base, `local_resize_long_edge=448` and `local_max_kp=1536` is the best reviewed ALIKED operating point; higher keypoint caps did not improve mean CV ARI.
- Evidence: `experiments/05-local-matching/001-salamander-aliked-operating-point` discovery ranks `le448-kp1536` first at fold-0 `ari_selected=0.4076`; the reviewed replacement CV bundle confirms mean `ari_selected=0.3141` for `le448-kp1536`, ahead of `le448-kp3072` `0.3082`, `le448-kp2048` `0.3034`, `le384-kp1536` `0.2896`, and `le384-kp1024` `0.2821`.
- Why it matters: The useful gain came from scaling ALIKED up to a better-detail regime, not from pushing the keypoint cap indefinitely. Future Salamander local work should spend budget on matcher diversity, calibration, or shortlist quality before trying larger ALIKED caps on the same scorer.
- Default action: Keep `448 / 1536` as the branch-local ALIKED default. Treat `2048` and `3072` as reviewed negative/finalist references, and compare overall Salamander improvements against the completed `SAL-21` multichannel control instead of against `SAL-08` alone.
- Revisit when: the local matcher implementation changes materially, especially if LightGlue adaptivity or ALIKED detector controls become configurable, or a later 5-fold Salamander run beats `0.3141`.
- Updated: 2026-03-17

### SalamanderID2025 / Raw A0 Local Shortlist Density

- Status: `supported`
- Claim: On the raw-A0 Salamander local bootstrap, the stronger shortlist branch is `k=300` / `b=300`, not `k=50` / `b=50`.
- Evidence: `experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap` gives fold-0 `ari_selected=0.2917` for `k300_b300` versus `0.2266` for `k050_b050`, with Pairwise F1 `0.3019` versus `0.2353` and BCubed F1 `0.6114` versus `0.5861`, on the same raw A0 + single `wt_aliked_lg` stack.
- Why it matters: This resolves the branch-selection question for the later raw-A0 matcher, calibration, and fusion ladder. Future `SAL-17` and `SAL-18` style runs should start from the denser shortlist instead of spending more time on the weaker `50/50` branch.
- Default action: Use `k300_b300` as the default branch in `experiments/05-local-matching/004-salamander-a0-wildfusion-ladder`; keep `k050_b050` only for historical comparison or explicit runtime-constrained checks.
- Revisit when: a broader multi-channel or 5-fold raw-A0 study shows the denser shortlist no longer helps, or a later shortlist/rerank redesign materially changes the pair distribution.
- Updated: 2026-03-17

### SalamanderID2025 / Metadata Orientation Canonicalization

- Status: `supported`
- Claim: Current fold-0 evidence says simple metadata-driven rotation to canonical `top` hurts Salamander ARI on the reviewed `008` `tta-vflip` base rather than helping it.
- Evidence: `experiments/10-species-specialized/001-salamander-orientation-canonicalization` discovery kept the current `008` control at `ari_selected=0.3647`, while `canon-global-top` fell to `0.2660`, `canon-global-local-top` fell to `0.2575`, and `canon-global-local-top-tta-off` fell to `0.2192`.
- Why it matters: SAL-13 phase-1 should not consume more CV or GPU budget on the current base. If orientation normalization is revisited, it should be because the base pipeline changed materially or because the method is stronger than simple label rotation.
- Default action: Leave orientation canonicalization disabled for current Salamander ARI-first runs and use SAL-13 only as a negative reference point.
- Revisit when: a new reviewed Salamander best config replaces the current `008`-style base, or a different canonicalization approach becomes available.
- Updated: 2026-03-15

### SalamanderID2025 / Non-TTA Local Matching on Square-Pad Base

- Status: `current-best`
- Claim: Current best-known reviewed non-TTA Salamander square-pad local setting is `sam3_masked_rgb_square_pad` plus a single body-masked `wt_aliked_lg` channel scored with `match_ratio`, superseding the earlier fold-0 raw-channel win.
- Evidence: `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search` 5-fold CV gives `squarepad-body-aliked-ratio` mean `ari_selected=0.2459`, beating `squarepad-raw-aliked-ratio` `0.2321` and `squarepad-control-2ch` `0.2102`; raw ratio won folds `0-2`, but body ratio had the best mean and lowest ARI variance (`0.0357` vs `0.0829`).
- Why it matters: For no-TTA Salamander work, body ratio is the right default control. The old raw-ratio discovery result should be treated as a scouting signal, not the stable default.
- Default action: Use `experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml` as the non-TTA comparison anchor; keep raw ratio only when reproducing the raw-base TTA branch from `008`.
- Revisit when: a different non-TTA Salamander local recipe beats `0.2459` on comparable 5-fold evaluation, or a stronger body-based extension materially changes the local branch.
- Updated: 2026-03-15

### LynxID2025 / Backbone Choice

- Status: `current-best`
- Claim: Current best-known reviewed Lynx backbone family remains MiewID, and the strongest reviewed Lynx stack now adds a single local verifier on top of Miew instead of replacing the backbone.
- Evidence: `experiments/01-baseline/002-baseline-miew` established raw Miew at `ari_selected=0.1940`; `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff` discovery then raised the best reviewed Lynx result to `0.3360` with `crop-black-wt-aliked-lg`, still using Miew as the global branch.
- Why it matters: Future Lynx work should treat Miew as the backbone anchor and spend the next budget on local/fusion/retrieval refinements rather than on replacing Miew outright.
- Default action: Keep MiewID as the Lynx backbone control and compare new Lynx ideas against the best reviewed Miew-plus-local stack rather than against MegaDescriptor-only variants.
- Revisit when: a later Lynx-focused run with another backbone or dual-global stack beats `0.3360` on a comparable reviewed protocol.
- Updated: 2026-03-17

### LynxID2025 / Preprocessing and TTA

- Status: `supported`
- Claim: Current reviewed Lynx preprocessing evidence says plain `crop_black` still hurts the strong standalone Miew control, but `crop_black` becomes net-positive when paired with the better local verifiers, especially `wt_aliked_lg`.
- Evidence: `experiments/02-preprocessing/002-lynx-crop-black-ablation` improved the weaker MegaDescriptor branch to `0.1488` with `crop_black + hflip`; `experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff` then reproduced raw Miew at `0.1940`, dropped to `0.1661` with `crop-black-control`, but climbed to `0.3157` with `raw-wt-aliked-lg`, `0.3183` with `crop-black-wt-disk-lg`, and `0.3360` with `crop-black-wt-aliked-lg`.
- Why it matters: Do not promote plain `crop_black` as the Miew default, but also do not treat it as universally bad for Lynx. On the current local-matching stack it is conditionally helpful because it improves the best local-augmented variants even though it hurts the global-only control.
- Default action: Keep raw `miewid-msv3` as the standalone control, but use `crop-black-wt-aliked-lg` as the current best reviewed Lynx challenger to confirm next. If preprocessing is revisited without local matching, require it to beat raw Miew directly before adoption.
- Revisit when: a grouped-CV Lynx follow-up confirms or rejects the discovery winner, or a new side-aware / multiview Lynx recipe changes the preprocessing tradeoff.
- Updated: 2026-03-17
