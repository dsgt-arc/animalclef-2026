# Experiment Backlog

Use this file for experiment ideas that are worth tracking but do not yet justify a real folder under `experiments/`.

## Minimal Workflow

1. Add or update an entry here before creating a new `experiments/...` directory.
2. Keep each entry short: status, priority, track, readiness, base config, sweep, why now, capture list, promotion gate.
3. When the run is selected, create the real experiment folder, link it here, and let that experiment's `proposal.md` / `results.md` become the source of truth.

## Default Capture Checklist

Unless an entry says otherwise, capture:

- `ari_selected` first, then Pairwise F1 and BCubed F1
- tuned threshold / backend / fusion settings actually selected
- test cluster profile: `n_clusters`, singleton rate, largest cluster share
- runtime and pair-benchmark metrics when local channels change
- artifact health, partial-dataset caveats, and any reason not to trust the result

## Queue Snapshot

| ID | Priority | Status | Readiness | Track | Short Name |
|----|----------|--------|-----------|-------|------------|
| `SAL-01` | `P0` | `completed` | `done` | existing `007` | outer-fold confirmation |
| `SAL-02` | `P0` | `materialized` | `ready-to-run` | existing `009` | TTA on `007` body-ratio |
| `SAL-03` | `P0` | `queued` | `config-only` | `07-fusion` | alpha and local-normalization sweep |
| `SAL-04` | `P1` | `queued` | `config-only` | `07-fusion` / `06-calibration` | learned fusion and calibration |
| `SAL-05` | `P1` | `materialized` | `ready-to-run` | existing `001` | global multiview retrieval sweep |
| `SAL-06` | `P1` | `materialized` | `ready-to-run` | existing `007` | shortlist and rerank sweep |
| `SAL-07` | `P1` | `paused` | `ready-to-run` | `08-clustering` | backend and threshold sweep |
| `SAL-08` | `P1` | `materialized` | `ready-to-run` | existing `001` | ALIKED operating-point sweep |
| `SAL-09` | `P1` | `queued` | `config-only` | `05-local-matching` | single-channel descriptor bakeoff |
| `SAL-10` | `P2` | `queued` | `needs-code` | `10-species-specialized` | soft-mask / contour-band local matching |
| `SAL-11` | `P2` | `materialized` | `ready-to-run` | existing `002` | raw ALIKED + spot-geometry hybrid |
| `SAL-12` | `P2` | `completed` | `done` | existing `005` / `006` | corrected stale masked-ALIKED reruns |
| `SAL-13` | `P1` | `completed` | `done` | existing `001` | orientation canonicalization |
| `SAL-14` | `P2` | `running` | `partial-run` | `10-species-specialized` / `03-global-embeddings` | Salamander dual-backbone fine-tune |
| `SAL-15` | `P1` | `materialized` | `ready-to-run` | existing `004` | Salamander proof ladder pack |
| `SAL-16` | `P1` | `completed` | `done` | existing `003` | raw A0 local budget bootstrap |
| `SAL-17` | `P0` | `materialized` | `ready-to-run` | existing `004` | raw A0 WildFusion-style matcher ladder |
| `SAL-18` | `P1` | `materialized` | `ready-to-run` | `src` + existing `004` | Kornia LightGlue extension |
| `SAL-19` | `P0` | `materialized` | `ready-to-run` | `06-calibration` | paper-faithful raw-count wildlife ladder |
| `SAL-20` | `P0` | `completed` | `done` | `06-calibration` | score-mode calibration route decision |
| `SAL-21` | `P1` | `completed` | `done` | `07-fusion` / `06-calibration` | calibrated multi-channel wildlife fusion |
| `SAL-22` | `P1` | `completed` | `done` | `07-fusion` | all-matchers platt fusion |
| `SAL-23` | `P0` | `paused` | `partial-run` | `07-fusion` | backend-aware Salamander confirmation matrix |
| `SAL-24` | `P1` | `materialized` | `ready-to-run` | `06-calibration` | Kornia tuning ladder |
| `SAL-25` | `P0` | `materialized` | `running` | `07-fusion` | random_dirichlet robustness check |
| `SAL-26` | `P0` | `materialized` | `running` | `07-fusion` | linear vs logistic follow-up |
| `SAL-27` | `P0` | `materialized` | `running` | `10-species-specialized` | squarepad all-keypoints+geometry weighted |
| `SAL-28` | `P0` | `running` | `partial-run` | `07-fusion` | b050 threshold modernization |
| `SAL-29` | `P0` | `running` | `partial-run` | `10-species-specialized` | SAL-27 b050 threshold follow-up |
| `SAL-30` | `P1` | `running` | `partial-run` | `06-calibration` | wt_disk isotonic-pchip check |
| `LYNX-01` | `P0` | `materialized` | `ready-to-run` | existing `002` | miew crop-black local discovery |
| `TURT-01` | `P1` | `materialized` | `ready-to-run` | existing `002` | SeaTurtle raw + crop-black multiview |
| `MAT-01` | `P0` | `materialized` | `ready-to-run` | `05-local-matching` | cross-species pair-benchmark bakeoff |
| `MAT-02` | `P0` | `queued` | `config-only` | `05-local-matching` | species-level operating-point sweep |
| `MAT-03` | `P1` | `queued` | `config-only` | `04-retrieval-graph` | shortlist, gating, rerank interaction |
| `MAT-04` | `P1` | `queued` | `config-only` | `07-fusion` / `06-calibration` | finalist fusion and calibration |
| `MAT-05` | `P1` | `queued` | `config-only` | `11-ensembles` | species-specialized final confirmation |
| `RET-01` | `P1` | `materialized` | `ready-to-run` | `04-retrieval-graph` | Mega/Miew shortlist coverage audit |
| `RET-02` | `P1` | `materialized` | `ready-to-run` | `04-retrieval-graph` | dual-global fusion vs concat audit |
| `RET-03` | `P1` | `running` | `partial-run` | `04-retrieval-graph` | XFeat shortlist augmentation audit |
| `RET-04` | `P1` | `materialized` | `ready-to-run` | `04-retrieval-graph` | tiled global shortlist audit |
| `RET-05` | `P1` | `completed` | `done` | `04-retrieval-graph` | Salamander spot shortlist audit |
| `RET-06` | `P1` | `running` | `partial-run` | `04-retrieval-graph` | Salamander XFeat preproc sweep |
| `RET-07` | `P1` | `materialized` | `ready-to-run` | `04-retrieval-graph` | Salamander MambaGlue/JamMa NxN audit |
| `RET-08` | `P1` | `materialized` | `ready-to-run` | `04-retrieval-graph` | alpha query expansion shortlist audit |

## Salamander ARI Queue

### `SAL-01` Outer-Fold Confirmation of Experiment 7 Winner

- Track: reuse [experiments/02-preprocessing/007-salamander-squarepad-local-ari-search](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search)
- Base configs:
  - [squarepad-raw-aliked-ratio.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-raw-aliked-ratio.yaml)
  - [squarepad-body-aliked-ratio.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml)
  - [squarepad-control-2ch.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-control-2ch.yaml)
- Sweep:
  - folds `0..4`
  - 3 configs x 5 folds = `15` runs
- Why now:
  - completed on 2026-03-14; retained here so the backlog history records why the follow-up decision changed
- Capture:
  - outer-fold mean/std ARI
  - fold winner counts
  - threshold variance by fold
  - test cluster profile by fold
- Outcome:
  - `squarepad-body-aliked-ratio` won 5-fold mean ARI at `0.2459`
  - `squarepad-raw-aliked-ratio` finished second at `0.2321`
  - this entry is complete and should not be rerun unless the evaluation protocol changes

### `SAL-02` TTA Sweep on the Confirmed Experiment 7 Non-TTA Winner

- Track: materialized at [experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep)
- Closest precedent: [experiments/02-preprocessing/008-salamander-squarepad-tta-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep)
- Base config: [squarepad-body-aliked-ratio.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml)
- Readiness: `done`
- Current state:
  - proposal, pinned base config, and launchers now live under `009`
  - raw-base `008` is complete and confirmed `tta-vflip` as the best reviewed raw-branch TTA setting
  - the remaining open question is whether the stronger non-TTA body-ratio base from `007` also improves under `vflip` or `hflip`
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/results.md)
- Sweep:
  - fold-0 discovery on `tta-off`, `tta-vflip`, and `tta-hflip`
  - 5-fold confirmation on the same three variants across folds `0..4`
- Why now:
  - `007` now says body-ratio is the right non-TTA control, so the next real decision is whether TTA still helps on that stronger base
  - `tta-vflip` is the best reviewed TTA policy on the raw branch, and `tta-hflip` is the lowest-cost challenger worth retaining
- Capture:
  - ARI delta vs `squarepad-body-aliked-ratio`
  - runtime multiplier vs non-TTA body ratio
  - change in largest-cluster share and singleton rate
- Promotion gate:
  - promote only if mean ARI improves over body-ratio and the runtime increase is defensible for competition use
  - replace the current Salamander default only if the body-base winner also beats or materially challenges raw-base `008` `tta-vflip`

### `SAL-03` Alpha and Local-Normalization Sweep

- Proposed experiment path: `experiments/07-fusion/<next>-salamander-squarepad-alpha-sweep`
- Base config: [squarepad-body-aliked-ratio.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/007-salamander-squarepad-local-ari-search/configs/squarepad-body-aliked-ratio.yaml)
- Sweep:
  - `fusion.alpha_initial`: `0.50`, `0.60`, `0.75`, `0.90`, `1.00`
  - `fusion.uncalibrated_local_normalization`: `none`, `minmax`, `rank`
  - total: `15` configs
- Why now:
  - under `components`, the pipeline does not optimize fusion weights and effectively uses the configured alpha directly
  - the winning local channel is strong enough that `alpha=0.5` is probably arbitrary rather than optimal
- Capture:
  - ARI and cluster safety metrics for each alpha
  - best alpha by fold
  - whether stronger local weighting increases giant-component risk
- Promotion gate:
  - immediate follow-up if fold-0 beats the current non-TTA body-ratio control by `>= 0.01`, or matches within `0.005` while materially improving cluster safety

### `SAL-04` Learned Fusion and Calibration Sweep

- Proposed experiment path: `experiments/07-fusion/<next>-salamander-squarepad-learned-fusion`
- Base config: best confirmed variant from `SAL-01` to `SAL-03`
- Sweep:
  - `calibration.method`: `none`, `platt`, `isotonic`
  - `fusion.method`: `logistic`
  - optional second stage if environment already has `xgboost`: same calibration sweep with `fusion.method=xgboost`
- Why now:
  - if the local channel is informative but not linearly weighted correctly, learned edge fusion may use it better than fixed alpha
  - this is higher variance than `SAL-03`, so it should be run after the simpler alpha sweep
- Capture:
  - ARI and cluster profile
  - calibration coverage and any skipped channels
  - learned coefficient signs / relative feature use when available
- Promotion gate:
  - advance only if it beats the best fixed-alpha config on mean ARI, not just on a single fold

### `SAL-19` Paper-Faithful Raw-Count Wildlife Ladder

- Track: materialized at [experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder)
- Base config: [base-a0-k300-b300.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/configs/base-a0-k300-b300.yaml)
- Readiness: `running`
- Current jobs:
  - `28447`: `linear-rd-1024-sparse-control`
  - `28448`: `linear-rd-default-control`
  - `28449`: `logistic-default`
- Sweep:
  - same wildlife-tools channels as the main Phase B ladder
  - `calibration.method`: `none`, `platt`, `isotonic`
  - pinned overrides:
    - `local.match_score_mode=matches`
    - `fusion.uncalibrated_local_normalization=none`
- Why now:
  - historical Salamander ALIKED evidence favored `match_ratio`, but the public WildFusion-style papers are closer to raw local counts plus calibration than to the repo's ratio-first branch
  - this branch tests whether the public-paper-faithful scoring path becomes competitive once calibration is allowed to do the rescaling work
- Promotion gate:
  - only promote if a raw-count calibrated variant beats the reviewed ratio-based counterpart on comparable Salamander ARI

### `SAL-20` Score-Mode Calibration Route Decision

- Track: materialized at [experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision)
- Base controls:
  - [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder) for `match_ratio + none`
  - [003-salamander-a0-wildlife-paper-faithful-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/003-salamander-a0-wildlife-paper-faithful-ladder) for `matches + none`
- Readiness: `running`
- Current jobs:
  - `28447`: `linear-rd-1024-sparse-control`
  - `28448`: `linear-rd-default-control`
  - `28449`: `logistic-default`
- Sweep:
  - Phase 1 on `wt_aliked_lg`:
    - `match_ratio + platt`
    - `match_ratio + isotonic`
    - `matches + platt`
    - `matches + isotonic`
  - Phase 2 on `wt_disk_lg` only if Phase 1 remains ambiguous or raw calibration becomes competitive
- Why now:
  - the current route question is narrower than the main ladders
  - `match_ratio + none` works
  - `matches + none` collapses
  - calibration is the shortest rigorous way to test whether raw counts can be rescued or whether `match_ratio` should simply get calibrated
- Promotion gate:
  - completed on `2026-03-17`
  - `wt_aliked_lg` Phase 1 winner was `matches + platt` at `ARI 0.4624`
  - next action is not a broader matrix; it is a narrow `wt_disk_lg` platt-only confirmation before grouped CV

### `SAL-21` Calibrated Multi-Channel Wildlife Fusion

- Track: materialized at [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
- Base controls:
  - best calibrated single-channel winner from `SAL-20`
  - current raw-A0 single-channel wildlife controls from [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder)
- Readiness: `running`
- Current state:
  - the original grouped-CV launch was canceled after the experiment was narrowed to a fold-0 test
  - the active child jobs are `28460`, `28461`, and `28462`
  - the active launcher now uses the single-run runner on outer fold `0`
- Candidate channel sets:
  - default core-4: `ALIKED + DISK + SIFT + SUPERPOINT`
  - optional only if needed: add `LoFTR` as a fifth wildlife channel
- Fusion methods to compare:
  - `equal_average` as the WildFusion-faithful baseline
  - weighted linear fusion (`method=linear`, `optimizer=powell` or legacy alias `powell_linear`) as the first weighted challenger
  - `logistic` as the simpler learned-fusion fallback
  - `xgboost` only as a later, higher-variance challenger
- Why now:
  - public priors support calibrated multi-channel fusion, but only after the winning score route is clear
  - the repo's current evidence suggests `ALIKED` and `DISK` are the most plausible complementary wildlife-tools pair
  - `powell_linear` is the lowest-risk weighting test, while `xgboost` should stay later because it is easier to overfit on small single-fold evidence
- Important repo constraint:
  - weighted linear fusion is now backend-agnostic in `src/`; keep `agglo` as the simplest baseline, not as a hard requirement for weight search
- Promotion gate:
  - now materialized as a grouped-CV route-and-fusion pack instead of a narrower 2-channel placeholder
  - start with the default core-4 stack and `platt` only
  - only escalate to `logistic` or `xgboost` if simple fusion leaves clear ARI on the table

### `SAL-22` All-Matchers Platt Fusion

- Track: materialized at [experiments/07-fusion/003-salamander-a0-all-matchers-platt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/003-salamander-a0-all-matchers-platt)
- Base controls:
  - [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision) for the current grouped-CV wildlife core-4 leader at `0.4039`
  - [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder) for the strongest fold-0 Kornia additions
- Readiness: `partial-run`
- Sweep:
  - one grouped 5-fold CV config
  - raw A0 `k300_b300`
  - all five wildlife-tools channels
  - all five Kornia channels
  - `local.match_score_mode=matches`
  - `calibration.method=platt`
  - `fusion.method=equal_average`
  - `clustering.method=agglo`
- Why now:
  - user-requested direct answer to whether "use all matchers together" helps over the narrower reviewed wildlife core
  - previous experiments already fixed the shortlist branch, score route, and preferred calibrator, so the only live question is the full channel set
- Capture:
  - grouped 5-fold mean/std `ari_selected`
  - Pairwise F1 and BCubed F1
  - fold-by-fold variance
  - cluster profile and runtime
  - artifact health for the grouped-CV root
- Promotion gate:
  - promote only if the grouped-CV mean ARI beats the current wildlife core-4 leader `0.4039`

### `RET-06` Salamander XFeat Preprocessing and Threshold Sweep

- Track: materialized at [experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep)
- Base control:
  - [salamander-miew-squarepad-global.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs/salamander-miew-squarepad-global.yaml)
- XFeat reference:
  - [salamander-xfeat-masked08-multiscale82-rrf.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/013-salamander-xfeat-preproc-threshold-sweep/configs/salamander-xfeat-masked08-multiscale82-rrf.yaml)
- Sweep:
  - tighter margin on `sam3_masked_rgb_square_pad`
  - switch to `sam3_mask_crop_square_pad`
  - `dense_multiscale=false`
  - `mnn_min_cossim` lowered to `0.70` and `0.65`
  - fixed `B=300` reporting on `SalamanderID2025`
- Why now:
  - this is the direct no-training follow-up to RET-03 after the domain-gap discussion around Salamander-specific XFeat input conditioning
  - it isolates the suggested fixes without changing the backbone, pair score mode, or fusion rule
- Capture:
  - one-way and mutual same-ID pair recall at `B=300`
  - `mAP@10`, `mAP@100`, `mAP@300`
  - new true pairs versus the matched global control
  - runtime and artifact health
- Promotion gate:
  - only promote if a variant beats the matched global control on one-way `R@300` without another severe ranking collapse
  - if RET-03 remains invalidated, let RET-06 establish the next Salamander XFeat reference itself rather than comparing against a nonexistent high-budget RET-03 winner
- Current jobs:
  - array `28607` launched on `2026-03-21`
  - if it fails, treat that as negative evidence against naive equal-weight all-channel fusion and keep future follow-up narrower

### `RET-07` Salamander MambaGlue / JamMa NxN Shortlist Audit

- Track: materialized at [experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit)
- Base control:
  - [salamander-mega-squarepad-vflip-global.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-global.yaml)
- Matcher configs:
  - [salamander-mega-squarepad-vflip-mambaglue.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-mambaglue.yaml)
  - [salamander-mega-squarepad-vflip-jamma.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/014-salamander-mamba-jamma-shortlist-audit/configs/salamander-mega-squarepad-vflip-jamma.yaml)
- Readiness: `needs-code`
- Sweep:
  - `global_control`
  - `mambaglue` and `mambaglue_rrf`
  - `jamma` and `jamma_rrf`
  - fixed Salamander control: `megadescriptor-l-384 + sam3_masked_rgb_square_pad + tta_vflip`
  - fixed shortlist depth: `k=300`, `B=300`
- Why now:
  - the user wants to know whether NxN MambaGlue or JamMa scoring can improve shortlist recall dramatically enough to justify more expensive downstream local verification
  - RET-01, RET-02, and RET-03 all point to recall as the current shortlist bottleneck, but they do not test these two modern matcher families
- Capture:
  - same RET-01 shortlist metrics at `B=300`
  - `mAP@10`, `mAP@100`, `mAP@300`
  - added pairs and added true pairs versus the global control
  - runtime: setup seconds, pair-scoring seconds, and effective pairs/sec
- Promotion gate:
  - only promote a matcher branch if `matcher_rrf` beats the global control on one-way `R@300` and the added recall comes from real new true pairs rather than mostly noise
  - treat this as shortlist evidence only until a downstream ARI run confirms the gain matters end-to-end

### `RET-08` Alpha Query Expansion Shortlist Audit

- Track: materialized at [experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit)
- Base controls:
  - [salamander-miew-raw.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/configs/salamander-miew-raw.yaml)
  - [lynx-miew-cropblack-hflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/configs/lynx-miew-cropblack-hflip.yaml)
  - [seaturtle-dual-simfuse-raw.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/015-alpha-query-expansion-shortlist-audit/configs/seaturtle-dual-simfuse-raw.yaml)
- Readiness: `ready-to-run`
- Sweep:
  - matched no-QE baseline plus alpha-query-expansion variants from the same extracted embeddings
  - `qe_alpha`: default `2.0`
  - `qe_topn`: `5`, `10`
  - optional `qe_min_top1_score` confidence gate
  - shortlist budgets: `B = 10, 20, 50, 100, 300, 500, 1000, 1500`
- Why now:
  - the user wants a cheap experiment-local test of whether alpha-query expansion can recover true pairs just outside the existing shortlist budgets before any `src/` integration is considered
  - SeaTurtle is the strongest first candidate because the current shortlist precision is already high, while Lynx and Salamander can be tested with the same script and an optional top-1 gate
- Capture:
  - one-way and mutual same-ID shortlist recall at each requested `B`
  - `mAP@B`, expanded-query rate, and runtime
  - explicit delta versus the matched baseline at each budget
- Promotion gate:
  - only promote alpha-query expansion if it improves one-way recall at larger `B` without an unacceptable ranking collapse
  - require a downstream ARI follow-up before any claim is promoted beyond retrieval-stage evidence

### `SAL-23` Backend-Aware Salamander Fusion Confirmation Matrix

- Track: materialized at [experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix)
- Base control:
  - [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
  - grouped 5-fold mean `ari_selected=0.4586`
  - raw wildlife core-4 `matches + platt + powell_linear`
- Readiness: `partial-run`
- Current state:
  - `optimizer_backend` was launched on 2026-03-18 but intentionally stopped after partial folds
  - canceled worker jobs: `28427-28432`

### `SAL-27` Square-Pad All-Keypoints Plus Geometry Weighted Fusion

- Track: materialized at [experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted)
- Base controls:
  - [001-baseline-megadescriptor](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/001-baseline-megadescriptor) for the Salamander A0 baseline at `0.1870`
  - [001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point) for the current square-pad anchor at `0.3141`
  - [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision) for the current overall Salamander leader at `0.4586`
  - [002-salamander-raw-plus-spot-geometry](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry) for the equal-average geometry negative result that motivates weighted fusion
- Readiness: `partial-run`
- Current jobs:
  - `28501` `wtdisk-matches-platt`
  - `28503` `wtdisk-matches-isotonic`
  - `28502` `wtdisk-matches-isotonic-pchip`
- Sweep:
  - `agglo-powell-control`
  - `agglo-random-dirichlet-default`
  - `agglo-random-dirichlet-1024-sparse`
- Fixed recipe:
  - shortlist budget `k=300`, `b=300`
  - outer fold `0 / 5` only
  - `sam3_masked_rgb_square_pad`
  - `tta_vflip=true`
  - `local_resize_long_edge=512`
  - all wildlife-tools keypoint channels
  - all Kornia keypoint channels
  - both spot-geometry channels
  - `match_score_mode=matches`
  - `calibration.method=platt`
  - `clustering.method=agglo`
- Why now:
  - the repo already has negative equal-average evidence for both all-channel fusion and geometry-on-top-of-squarepad
  - the missing answer is whether strong weighted fusion can rescue that broader Salamander stack
- Promotion gate:
  - useful if one fold-0 variant clearly wins and looks healthy enough to justify later grouped-CV confirmation
  - do not promote fold-0 results directly into working knowledge
  - the route question was narrowed into [experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness) before resuming later `004` phases
- Phases:
  - `optimizer_backend`: `agglo|components` x `powell|random_dirichlet|differential_evolution`
  - `wildlife_subset`: `core2`, `core3_sift`, `core3_superpoint`, `core4`, `core5_loftr`
  - `kornia_addon`: wildlife anchor, `+kornia_disk_smnn`, `+kornia_disk_lg`
  - `mixed_finalist`: wildlife anchor, each single Kornia add-on, top-2 Kornia mix, with explicit `linear` vs `logistic` vs `xgboost` fusion-method comparison
  - `all_channel_stress`: wildlife anchor vs all wildlife + all Kornia under the selected backend/optimizer
- Why now:
  - weighted linear fusion is now backend-agnostic, so the old `agglo`-only result should be rechecked carefully
  - `SAL-22` already showed naive all-channel fusion is a negative result, so the next work should be attribution-safe and staged
- Capture:
  - grouped 5-fold mean/std `ari_selected`
  - Pairwise F1 and BCubed F1
  - selected backend / threshold behavior
  - which fusion family wins on the curated mixed stack: `linear`, `logistic`, or `xgboost`
  - whether any learned-fusion gain survives against the same channel set under grouped CV
  - cluster profile and runtime

### `SAL-25` RandomDirichlet Robustness Check

- Track: materialized at [experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness)
- Base control:
  - [002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision)
  - grouped 5-fold mean `ari_selected=0.4586`
  - raw wildlife core-4 `matches + platt + powell_linear`
- Readiness: `running`
- Current jobs:
  - `28443`: `agglo + linear/powell` control
  - `28444`: `agglo + linear/random_dirichlet` default
  - `28445`: `agglo + linear/random_dirichlet` with `random_search_samples=1024`, `weight_floor=0.0`, `entropy_reg=0.0`
- Sweep:
  - fixed `agglo` backend
  - fixed wildlife core-4 channel set
  - grouped 5-fold CV on one seed
  - three variants:
    - `powell` control
    - `random_dirichlet` default
    - `random_dirichlet` high-budget sparse-search challenger
- Why now:
  - the partial `004` evidence suggested `random_dirichlet` might beat `powell`, but the broad matrix was spending compute on backend branches that no longer looked competitive
  - this is the smallest clean test of whether the optimizer gain is real and whether the random-search ceiling moves under higher search budget
- Capture:
  - grouped 5-fold mean/std `ari_selected`
  - fold winner counts vs the `powell` control
  - selected `alpha`, threshold, and weight patterns by fold
  - Pairwise F1, BCubed F1, and cluster profile
- Promotion gate:
  - promote only if a `random_dirichlet` variant beats both the `powell` control and the current reviewed `0.4586` mean with healthy artifacts
  - if the gain disappears, keep `powell_linear` as the reviewed anchor and treat the earlier fold lead as noise

### `SAL-26` Linear Versus Logistic Follow-Up

- Track: materialized at [experiments/07-fusion/006-salamander-a0-linear-vs-logistic-followup](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/006-salamander-a0-linear-vs-logistic-followup)
- Base control:
  - winning linear route from [experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/005-salamander-a0-random-dirichlet-robustness)
  - current reviewed fallback remains [experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision) at grouped 5-fold mean `ari_selected=0.4586`
- Readiness: `needs-code`
- Configs:
  - `linear-rd-default-control`
  - `linear-rd-1024-sparse-control`
  - `logistic-default`
- Why now:
  - the repo already has a working logistic edge-fusion path in `src/`
  - `logistic` is the lowest-variance learned-fusion challenger, and it should be tested before `xgboost`
  - the launcher supports `CONFIG_NAMES_CSV`, so once `005` resolves the run can be narrowed to the winning linear control plus `logistic`
- Capture:
  - grouped 5-fold mean/std `ari_selected`
  - Pairwise F1 and BCubed F1
  - selected threshold behavior and cluster profile
  - learned logistic coefficients / feature names when available
- Promotion gate:
  - only promote `logistic` if it beats the selected linear control and the current reviewed `0.4586` best-known mean with healthy artifacts
  - if it is flat or worse, keep the linear route and defer `xgboost`

### `SAL-24` Kornia Tuning Ladder

- Track: materialized at [experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder)
- Base config: [base-k300-b300.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/005-salamander-a0-kornia-tuning-ladder/configs/base-k300-b300.yaml)
- Readiness: `done`
- Phases:
  - `disk_lg_budget`: `kornia_max_kp in {1024,1536,2048}` x `local_resize_long_edge in {320,352,384}`
  - `disk_lg_pair_volume`: `retrieval.b in {200,250,300}` x gating `off,on` on top of a selected `disk_lg` anchor
  - `disk_smnn_budget`: same budget sweep for `kornia_disk_smnn`
- Why now:
  - the current Kornia review says runtime is dominated by the operating point and serial integration shape
  - `kornia_disk_smnn + platt` and `kornia_disk_lg + platt` are the only credible Kornia finalists worth more ARI budget
- Promotion gate:
  - keep fold-0 for discovery only
  - reuse selected configs under grouped 5-fold CV before any working-knowledge promotion
  - artifact health for each grouped-CV root
- Promotion gate:
  - only promote a new default if grouped-CV mean ARI beats the current `0.4586` leader with healthy artifacts
  - treat sub-`0.01` gains as provisional unless fold consistency is clearly better

### `SAL-05` Global Multiview Retrieval Sweep

- Track: materialized at [experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep)
- Base config: [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/config.yaml)
- Readiness: `done`
- Current state:
  - discovery and CV launchers are materialized
  - pinned to the current reviewed Salamander best from `008` `tta-vflip`
  - literature support now lives under [docs/references/literature/retrieval](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/literature/retrieval)
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)
- Sweep:
  - `preprocessing.multiview_modes` / `multiview_pool`
  - discovery variants:
    - `control`
    - `default-plus-raw-{avg,max}`
    - `default-plus-masked-{avg,max}`
    - `default-plus-fullframe-{avg,max}`
    - `default-plus-raw-plus-fullframe-avg`
- Why now:
  - local matching only helps scored shortlist pairs
  - improving global retrieval can recover same-ID candidates before local scoring
  - retrieval TTA literature supports small, deliberate multiview pools rather than a large search
- Capture:
  - ARI and pair metrics with the same local stack held fixed
  - shortlist recall at `10/20/50`
  - graph diagnostics and cluster profile
- Promotion gate:
  - promote only if the same local stack gains ARI or reduces merge risk without losing ARI

### `SAL-06` Retrieval Graph and Rerank Sweep

- Track: materialized at [experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep)
- Base config: [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/config.yaml)
- Readiness: `ready-to-run`
- Current state:
  - discovery and CV launchers are materialized
  - pinned to the current reviewed Salamander best from `008` `tta-vflip`
  - the matrix is built around the exact current control rather than the stale `002b` / `003` defaults
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/results.md)
- Sweep:
  - `control-k050-b050-mutual-on-raw`
  - `k050-b050-mutual-off-raw`
  - `k050-b030-mutual-on-raw`
  - `k075-b050-mutual-on-raw`
  - `k100-b050-mutual-on-raw`
  - `k100-b075-mutual-on-raw`
  - rerank challengers:
    - `k050-b050-mutual-on-rr-k20-k6-l03`
    - `k075-b050-mutual-on-rr-k20-k6-l03`
    - `k075-b050-mutual-on-rr-k30-k6-l03`
- Why now:
  - shortlist quality is the cleanest place to trade recall against giant-component behavior
  - k-reciprocal rerank is already implemented and has strong public prior support, but should be tested as an incremental refinement around the current control
- Capture:
  - ARI, graph diagnostics, and cluster profile
  - shortlist recall at `10/20/50`
  - `val_local_pairs`
  - rerank metadata and effective `k1/k2`
- Promotion gate:
  - keep only settings that improve or preserve ARI while keeping cluster safety reasonable

### `SAL-07` Clustering Backend and Threshold Sweep

- Track: materialized at [experiments/08-clustering/001-salamander-aliked-b050-backend-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep)
- Current state:
  - canceled on user request on `2026-03-19`
  - child jobs `28506`, `28507`, and `28508` were canceled
  - generated `artifacts/` and launcher logs were cleaned; relaunch would start from the preserved configs and launcher only
- Base route:
  - Salamander only
  - `sam3_masked_rgb_square_pad`
  - MegaDescriptor + `tta_vflip`
  - `wt_aliked_lg` only
  - `k=300`, `b=50`
  - `matches + platt`
  - backend-neutral fixed fusion: `equal_average`, `alpha=0.50`
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/results.md)
- Configs:
  - [components-k300-b050-aliked-platt.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/configs/components-k300-b050-aliked-platt.yaml)
  - [agglo-k300-b050-aliked-platt.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/configs/agglo-k300-b050-aliked-platt.yaml)
  - [hdbscan-k300-b050-aliked-platt.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/08-clustering/001-salamander-aliked-b050-backend-sweep/configs/hdbscan-k300-b050-aliked-platt.yaml)
- Sweep:
  - `components` on the fixed fused matrix
  - `agglo` on the same fused matrix
  - `hdbscan` on the same fused matrix
- Why now:
  - this isolates the clustering decision cleanly instead of mixing backend choice with fusion retuning
  - `k=300, b=50` keeps the global graph dense while cutting local runtime to a scout-friendly budget
  - the user asked for a direct `HAC` versus `HDBSCAN` comparison with one matcher only
- Capture:
  - grouped 5-fold mean `ari_selected`
  - per-fold wins
  - tuned threshold or HDBSCAN params
  - cluster profile and singleton behavior
- Promotion gate:
  - only promote a backend if it wins on mean ARI with a stable non-boundary parameter choice and no obvious cluster-pathology regression

### `SAL-08` ALIKED Operating-Point Sweep

- Track: materialized at [experiments/05-local-matching/001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point)
- Base config: [tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/artifacts/generated_configs/tta-vflip.yaml)
- Readiness: `ready-to-run`
- Current state:
  - Phase A discovery matrix is materialized and runnable
  - Phase B threshold tuning remains intentionally deferred until the Phase A top settings are known
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point/results.md)
- Sweep:
  - Phase A:
    - `local.local_resize_long_edge`: `320`, `384`, `448`, `512`
    - `local.local_max_kp`: `768`, `1024`, `1536`
  - Phase B on top 2 Phase A settings:
    - `local.count_thresholds`: `[0.25]`, `[0.30]`, `[0.35]`, `[0.40]`
- Why now:
  - ALIKED is the current winning local descriptor
  - its score quality and runtime are likely sensitive to image scale and keypoint budget
  - this entry is now anchored to the current reviewed Salamander winner from `008` `tta-vflip`, not the older `007` non-TTA draft base
- Capture:
  - ARI and pair benchmark
  - matcher runtime per pair
  - cluster profile changes as local density increases
- Promotion gate:
  - promote only if the gain survives the runtime increase and does not explode merge risk

### `SAL-09` Single-Channel Local Descriptor Bakeoff

- Proposed experiment path: `experiments/05-local-matching/<next>-salamander-single-channel-bakeoff`
- Base config: current Salamander square-pad base with one local channel at a time
- Sweep:
  - wildlife-tools: `wt_aliked_lg`, `wt_superpoint_lg`, `wt_disk_lg`, `wt_sift_lg`
  - optional slow challenger: `wt_loftr`
  - optional second stage only if needed: `kornia_keynet_adalam`, `kornia_disk_adalam`
- Why now:
  - experiment 7 shows that adding a second local channel can hurt
  - single-channel ranking should be re-established before trying any new fusion stack
- Capture:
  - ARI, pair benchmark, runtime
  - cluster profile
- Promotion gate:
  - only channels that beat or nearly match raw ALIKED ratio become combination candidates

### `SAL-10` Soft-Mask / Contour-Band Local Matching

- Proposed experiment path: `experiments/10-species-specialized/<next>-salamander-soft-mask-local`
- Readiness: `needs-code`
- Base idea:
  - avoid the hard body-only mask that appears to starve ALIKED of keypoints
  - keep some contour and near-body context instead of forcing all evidence into the body interior
- Candidate variants:
  - dilated body mask
  - contour-band mask
  - body-interior plus contour union
  - weighted raw/body fusion if implemented
- Why now:
  - current evidence suggests the failure mode is keypoint starvation, not that background is inherently useful
- Extra capture:
  - retained keypoint count
  - retained match count
  - body-mask area fraction
- Promotion gate:
  - worth promoting only if it improves ARI without collapsing pair metrics or runtime

### `SAL-11` Raw ALIKED Plus Spot-Geometry Hybrid

- Track: materialized at [experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry)
- Base config: [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/config.yaml), anchored to the current reviewed Salamander best from `008` `tta-vflip`
- Readiness: `ready-to-run`
- Current state:
  - proposal, pinned base config, and discovery/CV launchers now exist under `002`
  - no `src/` work was required because `spot_constellation` and `spot_delaunay` are already implemented in the current pipeline
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md)
- Sweep:
  - fold-0 discovery on:
    - `raw-only`
    - `raw-plus-constellation`
    - `raw-plus-delaunay`
    - `raw-plus-both-geometry`
    - `geometry-only`
  - grouped 5-fold CV on the top one or two geometry challengers plus the raw control
- Why now:
  - the geometry channels exist in `src/` but are not part of the current best Salamander stack
  - this is the cleanest direct test of whether spot-layout descriptors add value on top of the current reviewed winner rather than on an older base
- Capture:
  - ARI first, then Pairwise / BCubed F1
  - selected threshold and cluster profile
  - optional pair benchmark on the raw control and top geometry challenger if ARI is close
- Promotion gate:
  - promote only if a geometry variant wins or near-ties on reviewed CV evidence
  - if discovery is promising but CV stalls, treat it as a fusion-follow-up candidate rather than a new default

### `SAL-12` Corrected Reruns of Experiments 5 and 6

- Track:
  - [experiments/02-preprocessing/005-salamander-spot-baseline-comparison](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/005-salamander-spot-baseline-comparison)
  - [experiments/02-preprocessing/006-salamander-aliked-body-score-ablation](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/006-salamander-aliked-body-score-ablation)
- Readiness: `done`
- Outcome:
  - `005` corrected rerun completed on 2026-03-12: `body-masked-local` beat raw and spot on the old base, while spot masking did not help
  - `006` corrected rerun completed on 2026-03-12: `raw-ratio` narrowly beat the body variants and confirmed `match_ratio` as the useful signal
  - both entries are now supporting context only and should not be rerun again unless the masking implementation changes materially

### `SAL-13` Salamander Orientation Canonicalization

- Track: materialized at [experiments/10-species-specialized/001-salamander-orientation-canonicalization](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization)
- Readiness: `done`
- Current state:
  - discovery completed and reviewed
  - all canonicalized variants lost to the non-canonical control on fold `0`
  - compare infrastructure was fixed after an OOM, but no rerun of the GPU discovery matrix is justified on the current base
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization/results.md)
- Why now:
  - retained only as backlog history because the public `dongyeonkim10` note made it a coherent hypothesis
- Outcome:
  - closed as a negative result on the current `008`-style base
- Promotion gate:
  - rerun only if a materially new reviewed Salamander base replaces the current one

### `SAL-14` Salamander Dual-Backbone Fine-Tune

- Track: materialized at [experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe)
- Readiness: `ready-to-run`
- Base idea:
  - add a heavier Salamander-only refined global branch after the current retrieval-plus-local base is stable, following the public webmaking precedent of species-specific Dual-Backbone ArcFace refinement
- Candidate variants:
  - fine-tuned Salamander global backbone only
  - dual-backbone embedding fusion
  - fine-tuned branch on top of the confirmed best retrieval/local/TTA base
- Materialized scope:
  - standalone hybrid script, intentionally outside `src/`
  - repo grouped-CV split logic and repo metric functions
  - repo Salamander SAM3 square-pad preprocessing
  - dual-backbone ArcFace branch added as an extra retrieval / fusion signal
  - optional XGBoost refinement path that auto-disables if `xgboost` is absent in the current venv
- Why now:
  - webmaking was the strongest public Salamander-specific prior among top teams
  - this is likely higher upside than small config sweeps, but only after simpler fusion and retrieval improvements have been exhausted
- Extra capture:
  - ARI
  - training protocol details and leakage safeguards
  - whether the fine-tuned branch improves retrieval recall before local scoring
- Files:
  - [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/config.yaml)
  - [config_smoke.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/config_smoke.yaml)
  - [config_full.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/config_full.yaml)
  - [config_quick_wt.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/config_quick_wt.yaml)
  - [hybrid_arcface_salamander.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/hybrid_arcface_salamander.py)
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/proposal.md)
  - [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/007-salamander-hybrid-arcface-sam3-probe/train.sbatch)
- Current jobs:
  - canceled: `28517` smoke fold-`0`, `28519` heavier fold-`0`
  - active: `28520` fold-`0` quick WT-only probe on `config_quick_wt.yaml`
- Promotion gate:
  - only promote if the mean ARI gain is real enough to justify the added training and maintenance burden

### `SAL-15` Salamander Proof Ladder Pack

- Track: materialized at [experiments/10-species-specialized/004-salamander-proof-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder)
- Readiness: `ready-to-run`
- Purpose:
  - provide one Salamander-only grouped-CV entry point for rerunning the reviewed ARI improvement story from baseline to current best-known
- Files:
  - [README.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/README.md)
  - [manifests/proof_ladder.txt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/manifests/proof_ladder.txt)
  - [manifests/full_audit.txt](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/manifests/full_audit.txt)
  - [submit_chain.sh](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/submit_chain.sh)
  - [run_cross_val_config.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/004-salamander-proof-ladder/run_cross_val_config.sbatch)
- Proof ladder order:
  - A0 baseline
  - `003` square-pad preprocessing
  - `008` raw-branch `tta-vflip`
  - `SAL-08` `le448-kp1536`
- Full audit order:
  - A0 baseline
  - A0 + `tta_hflip` + `tta_vflip`
  - `003` square-pad preprocessing
  - `007` body-ratio non-TTA
  - `008` raw-branch `tta-vflip`
  - `009` body-ratio `tta-vflip`
  - raw-avg multiview challenger
  - `SAL-08` `le448-kp1536`
- Why now:
  - the 2026-03-17 Salamander audit established a clean improvement story, but the runnable configs were scattered across several tracks
  - this pack makes the historical proof and the broader branch audit runnable in-order from one folder
- Capture:
  - per-rung `cv_summary.json`
  - per-rung `_status/` bundle and launcher sentinels
  - submitted job IDs and manifest-specific artifact roots
- Promotion gate:
  - organizational only; do not update working knowledge from the pack itself
  - update knowledge only after reviewed reruns from this pack reproduce or change the current Salamander claims

### `SAL-16` Raw A0 Local Budget Bootstrap

- Track: materialized at [experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap)
- Readiness: `done`
- Purpose:
  - choose the first Salamander raw-A0 local branch before any broader local sweep
- Variants:
  - [01-a0-wt-aliked-lg-k050-b050.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/configs/01-a0-wt-aliked-lg-k050-b050.yaml)
  - [02-a0-wt-aliked-lg-k300-b300.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/configs/02-a0-wt-aliked-lg-k300-b300.yaml)
- Launchers:
  - [train-k050-b050.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k050-b050.sbatch)
  - [train-k300-b300.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/train-k300-b300.sbatch)
- Fixed stack:
  - `SalamanderID2025` only
  - raw A0 preprocessing
  - `megadescriptor-l-384`
  - one wildlife-tools `wt_aliked_lg` local channel
  - `match_ratio`
  - `equal_average` with rank normalization
- Variable:
  - shortlist density only: `k=50` / `b=50` versus `k=300` / `b=300`
- Why now:
  - the user wants the first local question answered on top of raw A0 before layering in later Salamander local experiments
  - this isolates whether denser retrieval is worth carrying forward before spending time on score-mode or operating-point sweeps
- Capture:
  - fold-0 `ari_selected`
  - Pairwise F1 and BCubed F1
  - test cluster profile
  - runtime and local-pair count if available
- Promotion gate:
  - promote only one shortlist-budget branch into later local experiments
  - do not start wider Salamander local sweeps until this branch choice is made
- Outcome:
  - completed on `2026-03-17`
  - `k300_b300` beat `k050_b050` on the same raw A0 + single `wt_aliked_lg` stack:
    - ARI `0.2917` vs `0.2266`
    - Pairwise F1 `0.3019` vs `0.2353`
    - BCubed F1 `0.6114` vs `0.5861`
  - downstream raw-A0 local work should now default to `k300_b300`

### `SAL-17` Raw A0 WildFusion-Style Matcher and Calibration Ladder

- Track: materialized at [experiments/05-local-matching/004-salamander-a0-wildfusion-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder)
  - Phase packs:
  - [005-salamander-a0-pairbench-screen](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen)
  - [001-salamander-a0-wildlife-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder)
  - [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder) now defaults to the raw-count route
  - [001-salamander-a0-finalist-fusion](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/001-salamander-a0-finalist-fusion)
- Base configs:
  - [base-a0-k300-b300.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/configs/base-a0-k300-b300.yaml)
  - historical losing branch reference: [base-a0-k050-b050.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/configs/base-a0-k050-b050.yaml)
- Readiness: `ready-to-run`
- Source of truth:
  - [README.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/README.md)
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/results.md)
- Launchers:
  - shared umbrella launcher: [submit_selected_phase.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/submit_selected_phase.sbatch)
  - pairbench wrapper: [submit_pairbench.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/005-salamander-a0-pairbench-screen/submit_pairbench.sbatch)
  - wildlife calibration wrapper: [submit_wildlife_calibration.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/001-salamander-a0-wildlife-calibration-ladder/submit_wildlife_calibration.sbatch)
  - Kornia calibration wrapper: [submit_kornia_calibration.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/submit_kornia_calibration.sbatch)
  - finalist fusion wrapper: [submit_finalist_fusion.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/001-salamander-a0-finalist-fusion/submit_finalist_fusion.sbatch)
  - [run_pair_bench_config.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_pair_bench_config.sbatch)
  - [run_single_fold_config.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_single_fold_config.sbatch)
  - [run_cross_val_config.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder/run_cross_val_config.sbatch)
- Sweep:
  - Phase A pair-benchmark sanity screen with one wildlife-tools channel per run:
    - `wt_sift_lg`
    - `wt_disk_lg`
    - `wt_aliked_lg`
    - `wt_loftr`
    - optional completeness arm: `wt_superpoint_lg`
  - Phase B fold-0 ARI discovery, one channel at a time:
    - `calibration.method`: `none`, `platt`, `isotonic`
    - keep `fusion.method=equal_average`
  - Phase C finalist fusion only after single-channel winners are known:
    - best single winner
    - best diverse pair
    - best diverse triple only if the pair is already promising
    - compare `fusion.method=equal_average` vs `fusion.method=powell_linear`
    - optional later stage: `fusion.method=logistic`, `fusion.method=xgboost`
- Fixed stack:
  - raw A0 preprocessing
  - `megadescriptor-l-384`
  - winning `k/b` choice from `SAL-16`: `k300_b300`
  - `local.local_resize_long_edge=384`
  - `local.local_max_kp=1024`
  - `local.match_score_mode=match_ratio`
  - `fusion.uncalibrated_local_normalization=rank`
  - calibration sampling held fixed across methods:
    - `positive_pairs_per_id=8`
    - `hard_negative_ratio=0.5`
    - `min_pairs_per_channel=100`
- Why now:
  - the user explicitly wants a baseline-to-improvement ladder for Salamander local matchers, not only the already-optimized production stack
  - the public 2025 priors say the next rigorous question is single-channel local gain plus calibration, before weighted multi-channel fusion
  - `powell_linear` should only be tested after single-channel winners are known, otherwise it can hide which matcher is actually carrying the gain
- Capture:
  - pair-benchmark `pr_auc`, `roc_auc`, runtime per pair, and score separation
  - fold-0 `ari_selected` deltas vs raw A0 no-local control
  - calibration health:
    - sampled calibration pair count
    - local calibration pair count
    - whether any channel skipped calibration due to insufficient support
  - finalist fusion weights / alpha when applicable
  - cluster profile and runtime
- Promotion gate:
  - only move a channel forward if it beats the no-local A0 control on ARI
  - only move a calibration method forward if it improves ARI or preserves ARI while reducing merge risk
  - only keep a fused stack if it beats the best single-channel winner
  - for weighted linear fusion, start with `agglo` for comparability, then expand to `components`, `hdbscan`, or `leiden` if backend choice is part of the experiment

### `SAL-18` Kornia LightGlue Extension

- Track:
  - implementation landed in [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py)
  - runnable configs now live under [004-salamander-a0-wildfusion-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder)
- Base config: winning shortlist branch from `SAL-16` (`k300_b300`), plus the same fixed A0 controls used in `SAL-17`
- Readiness: `ready-to-run`
- Scope:
  - current code-supported comparison:
    - `kornia_keynet_adalam`
    - `kornia_keynet_smnn`
    - `kornia_disk_adalam`
    - `kornia_disk_smnn`
    - `kornia_disk_lg`
- Why now:
  - the user wants to compare `kornia + LightGlue` against `kornia + the Kornia matcher`, and the new `kornia_disk_lg` code path now makes that comparison runnable
  - official Kornia docs make `DISK-LightGlue` the clean first target for outdoor imagery; `KeyNet + LightGlue` is not the right first implementation gamble
- Capture:
  - pair-benchmark metrics
  - fold-0 `ari_selected` for `kornia_disk_lg` versus `kornia_disk_adalam` and `kornia_disk_smnn`
  - runtime and cluster profile
  - code-path caveats or matcher failures
- Promotion gate:
  - only keep the new code path if `kornia_disk_lg` is competitive with the best existing DISK variant on ARI or runtime
  - do not broaden to speculative extra Kornia-LightGlue combinations until `kornia_disk_lg` is decision-useful

### `SAL-28` B50 Threshold Modernization Pack

- Track: materialized at [experiments/07-fusion/007-salamander-a0-b050-threshold-modernization](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization)
- Base config: [base-sal28-b050.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/configs/base-sal28-b050.yaml)
- Readiness: `partial-run`
- Current state:
  - proposal, pinned base config, materializer, launch script, README, and results template now live under `007`
  - scope is intentionally limited to the threshold-modernization questions that are runnable in current `src/` at `retrieval.b=50`
  - as of `2026-03-18`, the pack now includes a narrow soft-confidence challenger via `sum_confidence` and `mean_confidence`
  - richer soft-count ideas such as histograms, threshold-AUC, and beta calibration remain later code follow-ups
  - first launched and reviewed `route_surface` batch:
    - `28471` `007-sal28-route-s030-ratio-platt-components`
    - `28472` `007-sal28-route-s030-matches-platt-components`
    - `28473` `007-sal28-route-multi-matches-platt-components`
    - `28474` `007-sal28-route-multi-soft-matches-platt-components`
  - first-batch result:
    - `s030-ratio-platt` finished best at mean `ari_selected=0.0030`
    - `s030-matches-platt`, `multi-matches-platt`, and `multi-soft-matches-platt` tied at mean `ari_selected=0.000643`
    - `multi_soft` did not improve over the simpler `matches` routes in the reviewed batch
  - second launched batch:
    - `28480` `007-sal28-route-multi-ratio-platt-components`
    - `28481` `007-sal28-route-multi-soft-ratio-platt-components`
  - remaining route-surface variants are still materialized in the launcher manifest but intentionally held back pending the first batch review
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/07-fusion/007-salamander-a0-b050-threshold-modernization/results.md)
- Phases:
  - `route_surface`
    - single-channel `wt_aliked_lg`
    - `single [0.3]` vs multi-threshold ladder
    - `multi_soft` challenger = ladder + `sum_confidence` + `mean_confidence`
    - `matches` vs `match_ratio`
    - `none` / `platt` / `isotonic`
  - `budget_surface`
    - carry the route winner across `384/1024`, `448/1536`, and `448/2048`
  - `core4_fusion`
    - promote the best single-channel route into wildlife core-4
    - compare single-threshold control, multi-threshold equal average, and multi-threshold weighted linear fusion
  - `learned_fusion`
    - carry the best linear control into `logistic`
    - optional `xgboost` challenger remains available in the launcher
- Why now:
  - current repo code already supports multi-threshold wildlife-tools channels, but the checked-in configs mostly pin `local.count_thresholds` to `[0.3]`
  - the user explicitly asked for a Salamander threshold-modernization experiment at `B=50`
  - `B=50` is the right lower-budget stress test for whether threshold improvements survive a tighter shortlist than the reviewed `k300_b300` route
- Capture:
  - grouped-CV mean/std `ari_selected`
  - route winner (`score_mode`, calibration method, threshold family, local budget)
  - learned weights or model settings when fusion is not plain averaging
  - calibration health, including channel skips if calibration support is insufficient
  - cluster profile and runtime
- Promotion gate:
  - do not promote multi-threshold routing unless it beats the `single [0.3]` control at `B=50`
  - do not promote learned fusion unless it beats the best weighted or equal-average `B=50` control on grouped CV
  - treat this as a `B=50` route answer, not as an automatic replacement for the reviewed `k300_b300` Salamander default unless the ARI gap is compelling

### `SAL-29` SAL-27 B50 Threshold and Geometry Follow-Up

- Track: materialized at [experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/006-salamander-squarepad-all-keypoints-b050-followup)
- Base config: [agglo-random-dirichlet-1024-sparse.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/005-salamander-squarepad-all-keypoints-geometry-weighted/configs/agglo-random-dirichlet-1024-sparse.yaml)
- Readiness: `ready-to-run`
- Sweep:
  - fold-`0` scout only
  - dense retrieval kept at `k=300`
  - expensive local shortlist reduced to `b=50`
  - expanded agglo threshold grid above `0.45`
  - three configs:
    - full `SAL-27` stack
    - `spot_constellation` removed
    - all geometry removed
- Current jobs:
  - `28496` `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300-no-geometry`
  - `28497` `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300-no-spotconst`
  - `28498` `006-sal29-squarepad-allkeypoints-k300-b050-threxp-cal300`
- Why now:
  - `SAL-27` hit the checked-in agglo threshold ceiling in every reviewed variant
  - post-hoc probing showed `spot_constellation` was not a strong standalone channel despite the large learned weight
  - external priors from the official 2026 task page and the 2025 top-2 writeups support a fast shortlist scout plus calibrated global-local fusion, but not taking the suspicious geometry weight at face value
- Calibration choice:
  - use `calib_max_total=300`, `calib_max_per_id=4` for the fast scout
  - keep `val_max_total=600` unchanged because the reviewed fold-`0` Salamander validation slice is already smaller than that cap
  - keep `platt` for the first pass and raise `min_pairs_per_channel` to `100` for slightly stricter channel-fit hygiene
- Capture:
  - `ari_selected` first
  - selected agglo threshold and whether it still hits the new grid ceiling
  - runtime and local pair counts versus `SAL-27`
  - whether the geometry ablations beat or tie the full stack
- Promotion gate:
  - only carry a single config forward if it beats the fast control family cleanly, avoids another threshold-ceiling ambiguity, and makes the geometry question clearer rather than murkier

### `SAL-30` `wt_disk_lg` Isotonic-PCHIP Calibration Check

- Track: materialized at [experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check)
- Base config: [wtdisk-matches-platt.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/configs/wtdisk-matches-platt.yaml)
- Readiness: `ready-to-run`
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/006-salamander-a0-wtdisk-isotonic-pchip-check/results.md)
- Sweep:
  - grouped 5-fold CV only
  - fixed route: `wt_disk_lg` raw counts via `local.match_score_mode=matches`
  - fixed retrieval/clustering: `k=300`, `b=300`, `components`
  - compare only:
    - `platt`
    - `isotonic`
    - `isotonic_pchip`
- Why now:
  - WildFusion and `wildlife-tools` use isotonic plus PCHIP, while the repo previously exposed only plain isotonic
  - the user explicitly asked whether the missing PCHIP step could explain the current `platt > isotonic` Salamander result
  - this is the narrowest rigorous test because it holds the reviewed grouped-CV single-channel winner fixed
- Capture:
  - grouped-CV mean/std `ari_selected`
  - mean pairwise F1 and BCubed F1
  - selected threshold distribution across folds
  - whether `isotonic_pchip` improves over plain `isotonic`
  - artifact health and any signs of reduced plateau instability
- Promotion gate:
  - stop if `isotonic_pchip` does not beat plain `isotonic`
  - record PCHIP as faithfulness-only if `isotonic_pchip` beats `isotonic` but still loses to `platt`
  - only promote further if `isotonic_pchip` beats `platt` on grouped CV

## Cross-Species Matcher / Descriptor ARI Queue

These entries are the repo-local execution plan derived from [2026-03-15-matcher-descriptor-ari-maximization-plan.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/references/deep-research/2026-03-15-matcher-descriptor-ari-maximization-plan.md).

## Lynx ARI Queue

### `LYNX-01` Miew + Crop-Black Local Channel Discovery

- Track: materialized at [experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff)
- Base config: [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/config.yaml)
- Readiness: `ready-to-run`
- Current state:
  - proposal, pinned base config, discovery launcher, generated-config materializer, and comparison tooling now live under `002`
  - scope is intentionally limited to fold-0 discovery on the current reviewed raw Miew anchor with one local channel at a time
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/results.md)
- Sweep:
  - preprocessing arm: `none`, `crop_black`
  - single-channel local arms: `wt_disk_lg`, `wt_aliked_lg`, `wt_superpoint_lg`
  - keep the first pass on one score mode; add a tiny follow-up on `match_ratio` only for the top wildlife-tools channel if it wins cleanly
- Why now:
  - modern Lynx evidence stops at global-only runs: raw Miew is best, while `crop_black + hflip` only won inside the weaker MegaDescriptor branch
  - legacy Lynx wins and the 2025 first-place prior both say the next likely ARI lever after Miew is local verification, not broader TTA
  - `crop_black` is the only reviewed positive Lynx preprocessing signal on disk and should be tested on the stronger Miew branch instead of left isolated on MegaDescriptor
- Capture:
  - `ari_selected` first
  - pair-benchmark `pr_auc`, `roc_auc`, and runtime per pair if a pair-bench phase is used
  - largest-cluster share, singleton rate, and validation pairwise recall
- Promotion gate:
  - promote only if a single-channel Miew-based config beats raw Miew `ari_selected=0.1940`
  - if `crop_black` does not help the winning channel, revert to raw Miew as the base for later Lynx local/fusion work

## SeaTurtle ARI Queue

### `TURT-01` Raw + Crop-Black Multiview Retrieval Sweep

- Track: materialized at [experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep)
- Base config: [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/config.yaml)
- Readiness: `ready-to-run`
- Current state:
  - proposal, pinned base config, discovery launcher, CV launcher, config materializer, and comparison tooling now live under `002`
  - the first pass is intentionally limited to `raw` and `crop_black`
  - SeaTurtle-specific SAM3 prompts and a dataset-agnostic visual QA script now exist in checked-in code, but segmentation-backed turtle multiviews are still deferred until masks are visually reviewed and a local/cached `sam3_model_id` is available
- Source of truth:
  - [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/proposal.md)
  - [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/03-global-embeddings/002-seaturtle-multiview-retrieval-sweep/results.md)
- Sweep:
  - `control`
  - `crop-black-only`
  - `raw-plus-crop-black-avg`
  - `raw-plus-crop-black-max`
- Why now:
  - SeaTurtle is already the strongest reviewed species under the raw MegaDescriptor baseline, so the next cheap upstream test is a small multiview rather than a broad architecture change
  - literature support is strongest for part-aware or side-aware turtle views, but `crop_black` is the only currently trustworthy code-safe complementary view in the checked-in pipeline
  - including `crop-black-only` prevents misattributing a win to multiview pooling if `crop_black` is simply the better single view
- Capture:
  - `ari_selected` first
  - pairwise / BCubed F1
  - recall at `10/20/50`
  - graph diagnostics and cluster profile
- Promotion gate:
  - promote only if the multiview winner beats the raw `0.7389` SeaTurtle anchor on reviewed CV
  - if `crop-black-only` beats the pooled variants, treat that as a preprocessing result, not a multiview result

### `MAT-01` Cross-Species Pair-Benchmark Channel Bakeoff

- Materialized experiment path: [experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff)
- Base configs:
  - Lynx: [base-lynx-miew.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-lynx-miew.yaml)
  - Salamander: [base-salamander-tta-vflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-salamander-tta-vflip.yaml)
  - SeaTurtle: [base-seaturtle-megadescriptor.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-cross-species-pair-benchmark-bakeoff/configs/base-seaturtle-megadescriptor.yaml)
- Sweep:
  - one single-channel config per `species x channel` for exact runtime:
    - `wt_aliked_lg`, `wt_superpoint_lg`, `wt_disk_lg`, `wt_sift_lg`
    - `kornia_keynet_adalam`, `kornia_keynet_smnn`, `kornia_disk_adalam`, `kornia_disk_smnn`
  - slow follow-up stage:
    - `wt_loftr`
- Why now:
  - this is the cheapest rigorous way to narrow the descriptor space before paying for full CV
  - the codebase already supports all of these channels
  - the audited runner only reports exact runtime per channel in single-channel runs, so multi-channel configs are no longer acceptable for timing-based comparison
- Capture:
  - `pr_auc`, `roc_auc`, runtime per pair
  - finite-score rate
  - positive vs negative score separation
  - pair-set consistency and global-baseline consistency across all compared variants
- Promotion gate:
  - top `3` channels per species by `pr_auc`
  - keep one extra runtime-efficient challenger if it is close enough to the leaders to matter

### `MAT-02` Species-Level Single-Channel Operating-Point Sweep

- Proposed experiment path: `experiments/05-local-matching/<next>-species-operating-point-sweep`
- Base config: winning pair-benchmark channels from `MAT-01`, one species at a time
- Sweep:
  - wildlife-tools keypoints: `512`, `768`, `1024`, `1536`, `2048`
  - Kornia keypoints: `1024`, `2048`, `3072`
  - `local.local_resize_long_edge`: `384`, `448`, `512`, `640`
  - `local.match_score_mode`: `matches`, `match_ratio`
  - wildlife-tools threshold follow-up: `[0.25]`, `[0.30]`, `[0.35]`, `[0.40]`
- Why now:
  - this is the stage that answers "how many keypoints should I use?" with ARI evidence instead of matcher folklore
- Capture:
  - mean/std CV ARI
  - pair-benchmark metrics for promoted finalists
  - runtime and cluster profile
- Promotion gate:
  - promote only if the mean ARI beats the species anchor or effectively ties while clearly lowering runtime or merge risk

### `MAT-03` Shortlist, Gating, and Rerank Interaction

- Proposed experiment path: `experiments/04-retrieval-graph/<next>-cross-species-shortlist-interaction`
- Base config: best single-channel operating point from `MAT-02`
- Sweep:
  - `retrieval.k / retrieval.b`: `50/50`, `100/50`, `150/75`, `200/100`
  - rerank: `none`, `k_reciprocal_jaccard`
  - gating: `off`, `0.15-0.85`, `0.20-0.90`
- Why now:
  - the 2025 winner was shortlist-first, so a weak shortlist can make the wrong matcher look bad
- Capture:
  - ARI first
  - largest-cluster share and singleton rate
  - rerank metadata and effective shortlist coverage
- Promotion gate:
  - keep only settings that improve or preserve ARI while not making cluster safety materially worse

### `MAT-04` Finalist Fusion and Calibration

- Proposed experiment path: `experiments/07-fusion/<next>-cross-species-finalist-fusion`
- Base config: best single-channel winner and best diverse pair from `MAT-02` and `MAT-03`
- Sweep:
  - `calibration.method`: `none`, `platt`, `isotonic`
  - `fusion.method`: `equal_average`, `linear`
  - second stage only if needed: `logistic`, `xgboost`
- Why now:
  - the first-place paper won with weighted aggregation, but this repo should only add extra channels if they beat the single-channel winner on ARI
  - in current `src/`, `wildfusion_average` resolves to the same behavior as `equal_average`, so it is not a separate sweep axis yet
  - in current `src/`, the canonical weighted path is `fusion.method=linear` with `fusion.optimizer` selecting the search strategy
- Capture:
  - mean CV ARI
  - learned coefficients or feature use when applicable
  - runtime and cluster profile
- Promotion gate:
  - a fused stack is only worth keeping if it beats the best single-channel ARI on reviewed CV

### `MAT-05` Species-Specialized Final Confirmation

- Proposed experiment path: `experiments/11-ensembles/<next>-species-specialized-final-stack`
- Base config:
  - best reviewed Lynx stack
  - best reviewed Salamander stack
  - best reviewed SeaTurtle stack
  - Texas fallback chosen from transfer priors plus cautious public-LB checks
- Sweep:
  - final per-species stack assembly
  - final clustering backend confirmation if unresolved
  - optional LB tie-breakers for Texas-sensitive choices
- Why now:
  - "absolute best ARI" likely means species-specialized winners rather than a single universal local stack
- Capture:
  - labeled-species CV ARI summary
  - final submission composition
  - Texas-specific assumptions and LB caveats
- Promotion gate:
  - only mark the final recipe as current-best when the full species-specialized configuration has reviewed artifacts and clear decision impact

### `RET-01` Cross-Species Global Shortlist Coverage Audit

- Track: materialized at [experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit)
- Base configs:
  - [megadescriptor.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/configs/megadescriptor.yaml)
  - [miew.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/configs/miew.yaml)
- Readiness: `ready-to-run`
- Sweep:
  - backbones: `MegaDescriptor-L-384`, `MiewID-MSV3`
  - datasets: `SalamanderID2025`, `LynxID2025`, `SeaTurtleID2022`
  - shortlist budgets: `B = 10, 20, 50, 100, 300` at fixed `k = 300`
  - protocol: `full_labeled_train` by default, optional `pipeline_val` follow-up for exact clustering-fold comparability
- Why now:
  - recent Salamander work made it clear that missing same-ID pairs and mutual-pruning losses need to be measured directly before more local or fusion work
  - this is the fastest way to tell whether the real fix is backbone choice, reranking, larger `k`, or a less aggressive shortlist policy
- Capture:
  - directed precision-recall curve through top-`300`
  - one-way and mutual same-ID pair precision / recall at `B = 10, 20, 50, 100, 300`
  - `mAP@10`, `mAP@100`, `mAP@300`
  - mean query recall at `10`, `100`, `300`
  - missing true-pair CSVs at `B = 300`
- Promotion gate:
  - use this to choose later retrieval and shortlist follow-up work, not as a working-knowledge promotion on its own

## Current Execution Order

Run in this order unless a user asks otherwise:

1. `SAL-16`
2. `SAL-17`
3. `SAL-18`
4. `SAL-15`
5. `SAL-02`
6. `SAL-08`
7. `SAL-11`
8. `LYNX-01`
9. `TURT-01`
10. `MAT-01`
11. `MAT-02`
12. `SAL-03`
13. `SAL-06`
14. `SAL-07`
15. `MAT-03`
16. `MAT-04`
17. `SAL-09`
18. `SAL-13`
19. `SAL-10`
20. `SAL-14`
21. `SAL-28`
22. `MAT-05`
23. `RET-01`
24. `RET-03`
25. `RET-04`
26. `RET-05`
27. `RET-07`
28. `RET-08`

### `RET-02` Dual-Global Fusion vs Concat Shortlist Audit

- Track: materialized at [experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit)
- Base experiment: [008-global-backbone-shortlist-coverage-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit)
- Readiness: `ready-to-run`
- Sweep:
  - `SalamanderID2025`: `megadescriptor`, `miew`, `mega+miew similarity_fuse`, `mega+miew concat`
  - `LynxID2025`: same four variants on the `crop_black + hflip` branch
  - `SeaTurtleID2022`: same four variants on raw preprocessing
- Why now:
  - RET-01 established species-specific backbone tradeoffs, but it did not answer whether combining MegaDescriptor and Miew improves shortlist coverage.
  - The repo already supports `primary_model + secondary_model` late fusion, so the missing comparison is dual-global combination policy rather than new backbone plumbing.
- Capture:
  - same-ID shortlist pair recall / precision at `B = 10, 20, 50, 100, 300`
  - `mAP@10`, `mAP@100`, `mAP@300`, mean query recall, missing-pair CSVs, and artifact-health caveats
  - explicit comparison of `similarity_fuse` vs `concat`
- Promotion gate:
  - promote only if a dual-global mode beats both single-model controls for the relevant species and the artifacts remain review-clean.
  - treat concat as exploratory unless it wins by a meaningful margin, because the model spaces are heterogeneous.

### `RET-03` XFeat Shortlist Augmentation Audit

- Track: materialized at [experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit)
- Base experiments:
  - [008-global-backbone-shortlist-coverage-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit)
  - [009-dual-global-combination-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit)
- Readiness: `partial-run`
- Current state:
  - the prior `2026-03-21` high-detail rerun showed deterministic CUDA OOM at `top_k=4096` and `pair_batch_size=2048`
  - the active rerun keeps `top_k=4096` but lowers `pair_batch_size` to `256`, and the old artifacts were cleared before relaunch
  - array `28628` is now running; tasks `0` and `1` started immediately and `2-5` are queued behind the `%2` limit
- Sweep:
  - `SalamanderID2025`: `global`, `xfeat_only`, `global_xfeat_union_rrf` on `miewid-msv3 + sam3_masked_rgb_square_pad`
  - `LynxID2025`: same three retrieval modes on `miewid-msv3 + crop_black + hflip`
  - `SeaTurtleID2022`: same three retrieval modes on raw `megadescriptor-l-384`
- Why now:
  - RET-01 showed a real shortlist-recall bottleneck on Salamander and Lynx, and XFeat is an orthogonal local-feature signal rather than another holistic embedding.
  - The official XFeat docs expose sparse descriptors and mutual-NN matching directly, which makes it feasible to test a shortlist-rescue branch before modifying the main pipeline.
- Capture:
  - same-ID shortlist pair recall / precision at `B = 10, 20, 50, 100, 300`
  - `mAP@10`, `mAP@100`, `mAP@300`, mean query recall, missing-pair CSVs, and runtime
  - complementarity diagnostics at `B=300`: new pairs and new true pairs versus the matched global control
- Promotion gate:
  - only promote XFeat into a downstream follow-up if `global_xfeat_union_rrf` beats the matched global control on shortlist recall and the added pairs are not mostly noise.
  - keep the pooled-XFeat vector experiment-local until reviewed artifacts justify broader integration.

### `RET-04` Tiled Global Shortlist Audit

- Track: materialized at [experiments/04-retrieval-graph/011-tiled-global-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit)
- Base controls:
  - [configs/salamander-miew-squarepad.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/configs/salamander-miew-squarepad.yaml)
  - [configs/lynx-miew-cropblack-hflip.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/configs/lynx-miew-cropblack-hflip.yaml)
  - [configs/seaturtle-mega-raw.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/011-tiled-global-shortlist-audit/configs/seaturtle-mega-raw.yaml)
- Readiness: `ready-to-run`
- Sweep:
  - `tile_grid`: start with `2x2`
  - `tile_overlap`: start with `0.25`
  - `fuse_mode`: `rrf` first, then `similarity_mean` / `similarity_max` only if needed
  - datasets: same current retrieval controls as `RET-01` / `RET-02`
- Why now:
  - `RET-01` to `RET-03` showed the shortlist bottleneck clearly but did not test a region-retrieval branch.
  - `SAL-05` showed that naive whole-image multiview pooling is unstable, so the next retrieval view test should be regional rather than another whole-frame mix.
- Capture:
  - same-ID shortlist pair recall / precision at `B = 10, 20, 50, 100, 300`
  - `mAP@10`, `mAP@100`, `mAP@300`, mean query recall
  - true pairs newly recovered at `B=300` versus the matched global control
  - per-tile and fused artifact metadata
- Promotion gate:
  - only promote if the fused tiled branch improves one-way `R@300` over the matched control and the recovered extra pairs are not mostly noise.

### `RET-05` Salamander Spot Shortlist Audit

- Track: materialized at [experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit)
- Base control:
  - [configs/salamander-miew-squarepad.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/012-salamander-spot-shortlist-audit/configs/salamander-miew-squarepad.yaml)
- Readiness: `done`
- Sweep:
  - `variant`: `geometry_rrf`, `geometry_similarity`, `spot_global_rrf`, `spot_global_similarity`
  - `geometry_channel`: `both`, optional `constellation`, optional `delaunay`
  - protocol: `full_labeled_train` first, then `pipeline_val` only for promising variants
- Why now:
  - the repo already has cached SAM3 spot artifacts and geometry descriptors, but the retrieval-side complementarity question has not been tested directly
  - prior negative Salamander spot results were downstream equal-average fusion or spot-only masking results, not shortlist-recall audits
- Capture:
  - control, auxiliary-only, and fused shortlist metrics at `B = 10, 20, 50, 100, 300`
  - `mAP@10`, `mAP@100`, `mAP@300`
  - true pairs newly recovered by the fused branch at `B=300`
  - artifact-health review of the spot cache and branch runtime
- Promotion gate:
  - only promote if a fused spot branch improves one-way `R@300` over the global control; branch-only weakness is acceptable only if fused recall improves.
- Outcome:
  - reviewed on `2026-03-21`
  - `geometry_rrf` regressed Salamander shortlist quality (`R@300 0.4778` vs control `0.4847`; `mAP@300 0.1084`) and should not be pursued further
  - `spot_global_rrf` gave a small positive shortlist gain (`R@300 0.4915`, `mAP@300 0.2185`, `+44` newly recovered true pairs, net `+15` true pairs) and is the only spot-derived retrieval branch worth one narrow downstream check
