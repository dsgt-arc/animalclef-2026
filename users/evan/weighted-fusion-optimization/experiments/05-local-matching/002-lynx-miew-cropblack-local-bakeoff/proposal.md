# Proposal: 002-lynx-miew-cropblack-local-bakeoff

**Status**: ready-to-run
**Created**: 2026-03-15
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `LynxID2025`
- Decision target: whether the next Lynx ARI gain comes from adding a single local verification channel on top of MiewID, and whether `crop_black` belongs in that stack

## Hypothesis

Current reviewed Lynx evidence says two things at once:

1. raw `miewid-msv3` is the strongest reviewed global-only modern Lynx anchor
2. `crop_black` helps on the weaker MegaDescriptor branch, while only `hflip` helps there and `vflip` does not

The most likely next ARI gain is therefore not more global-only TTA. It is a simple Lynx-only local-verification sweep on top of the stronger Miew shortlist anchor, with `crop_black` tested as a preprocessing arm rather than assumed. If Lynx identity signal is currently getting lost in background or under-connected retrieval, at least one single-channel local variant should beat raw Miew `ari_selected=0.1940`.

## Compare Against

- Competition host baseline: [animalclef-2026-baseline.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/examples/animalclef-2026-baseline.py), which uses Miew for Lynx but does not include this repo’s local-matching stack
- Workspace baseline: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/01-baseline/002-baseline-miew/results.md), Lynx `ari_selected=0.1940`
- Previous best-known Lynx preprocessing challenger: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/002-lynx-crop-black-ablation/results.md), where MegaDescriptor `crop_black + hflip` reached `ari_selected=0.1488`
- Working-knowledge entry to confirm or challenge: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Background

The modern workspace has not yet run a Lynx local-matching experiment in the staged pipeline. That is the main evidence gap.

This experiment deliberately does **not** mix in retrieval sweeps, learned fusion, calibration sweeps, or Miew TTA. Those are plausible later steps, but they should not be folded into the first Lynx local discovery run because that would make the result harder to interpret.

Excluded on purpose:

- `tta_vflip`: no reviewed Lynx evidence supports it
- 4-view TTA: too much runtime for a weak prior
- multi-channel fusion: should come only after single-channel ranking
- retrieval `k/b` changes: should come after we know whether local evidence itself helps

## Method

### Approach

Run a Lynx-only discovery matrix with:

1. preprocessing arm: `none` vs `crop_black`
2. control arm: no local matching
3. single-channel arms:
   - `wt_disk_lg`
   - `wt_aliked_lg`
   - `wt_superpoint_lg`

This yields an 8-variant matrix that isolates one question: does local evidence plus optional background suppression beat the current modern Lynx anchor?

### Setup

| Component | Details |
|-----------|---------|
| Base config | [config.yaml](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/config.yaml) |
| Dataset | `LynxID2025` only |
| Global branch | raw `miewid-msv3`, no TTA |
| Retrieval branch | `k=50`, `b=50`, `mutual_knn=true` |
| Local branch | discovery over one wildlife-tools channel at a time |
| Fusion / clustering | `equal_average` with `rank` normalization, `alpha_initial=0.75`, `components` threshold sweep |
| Discovery launcher | [train.sbatch](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/002-lynx-miew-cropblack-local-bakeoff/train.sbatch) |

### Procedure

1. Materialize the 8 discovery configs.
2. Run fold-0 discovery across all variants.
3. Compare ARI first, then pairwise recall and cluster-safety metrics.
4. Promote only the strongest `1-2` variants into a later follow-up for score-mode or retrieval sweeps.

### Discovery Variants

- `raw-control`
- `crop-black-control`
- `raw-wt-disk-lg`
- `raw-wt-aliked-lg`
- `raw-wt-superpoint-lg`
- `crop-black-wt-disk-lg`
- `crop-black-wt-aliked-lg`
- `crop-black-wt-superpoint-lg`

### Variables

- **Independent**:
  - preprocessing mode: `none`, `crop_black`
  - local channel: `none`, `wt_disk_lg`, `wt_aliked_lg`, `wt_superpoint_lg`
- **Dependent**:
  - `ari_selected`
  - `pairwise_f1`
  - `pairwise_recall`
  - `pred_n_clusters`
  - `pred_singleton_rate`
  - `largest_cluster_share_test`
- **Controlled**:
  - global model: `miewid-msv3`
  - TTA: off
  - retrieval: `k=50`, `b=50`, `mutual_knn=true`
  - local scale: `512`
  - local keypoint budget: `1024`
  - score mode: `matches`
  - calibration: off

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| ARI | competition objective and main promotion metric |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| Pairwise F1 | pair-level clustering quality |
| Pairwise recall | whether the local stack is fixing Lynx under-connection |
| BCubed F1 | cluster assignment quality |
| Largest-cluster share | giant-component safety check |
| Singleton rate | fragmentation check |
| Runtime | whether the gain is cheap enough to keep |

### Success Criteria

- Strong success: any local variant beats raw Miew `ari_selected=0.1940`
- Medium success: a local variant matches raw Miew within `0.005` but clearly improves pairwise recall or reduces giant-component behavior
- Preprocessing win: `crop_black` becomes the default Lynx preprocessing only if it helps the winning local variant, not just the control arm
- Reject: no local variant improves ARI or cluster safety enough to justify a Lynx local branch

### Decision Rule

- Promote by ARI first.
- If ARI and safety disagree, keep the ARI winner but record the tradeoff explicitly.
- Do not jump to fusion or retrieval changes until this single-channel result is known.
- If `wt_disk_lg` or another channel wins clearly, the next follow-up should be a tiny operating-point sweep on that channel, not a broad channel expansion.

## Limitations

- This is a discovery experiment, not a fold-confirmed final conclusion.
- `match_ratio` is intentionally deferred to the follow-up because this first pass is about channel ranking, not score calibration.
- Retrieval may still be a bottleneck for Lynx, but that should be tested only after we know whether local verification helps at the current shortlist setting.
