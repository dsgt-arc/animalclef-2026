# Proposal: 013-salamander-xfeat-preproc-threshold-sweep

**Status**: materialized
**Created**: 2026-03-21
**Author**: Codex

## Objective

- Primary metric: same-ID one-way shortlist pair recall at `B=300`
- Target scope: `SalamanderID2025` retrieval-only audit
- Decision target: determine whether Salamander-specific no-training XFeat preprocessing and threshold changes can beat the matched global control or the current high-budget XFeat reference.

## Hypothesis

The current RET-03 XFeat design may be failing partly because its image conditioning is still too scene-matcher-centric for Salamander texture. Without finetuning, the most defensible recovery path is to spend the XFeat budget on better subject-local signal:

1. reduce segmentation margin so the salamander fills more of the XFeat canvas,
2. replace masked-black square-pad inputs with bbox-crop square-pad inputs to avoid black masked regions inside the crop,
3. disable multi-scale dense extraction to test whether Salamander spot texture is cleaner at a single normalized scale, and
4. lower the MNN cosine threshold to admit more plausible cross-view pattern matches.

## Compare Against

- Current Salamander retrieval control: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/008-global-backbone-shortlist-coverage-audit/results.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/009-dual-global-combination-shortlist-audit/results.md)
- Current XFeat audit path: [proposal.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/proposal.md) and [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/results.md)
- Current Salamander preprocessing anchor: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Background

The follow-up question is narrow: can XFeat be made less noisy on Salamander without any training changes? The previous RET-03 audit already isolated XFeat as a retrieval-side auxiliary signal. This experiment keeps that structure fixed and only changes the Salamander-specific XFeat input and pair-filter settings.

Two repo details matter here:

- `sam3_masked_rgb_square_pad` already crops to the mask before padding, so the live question is not “crop or not,” but how much margin to keep and whether masked-black interiors still hurt XFeat.
- `sam3_mask_crop_square_pad` gives a cleaner bbox-crop alternative that removes the masked-black interior effect while still using the same SAM3 localization path.

## Method

### Approach

Reuse the RET-03 audit script and global control, but run a Salamander-only `B=300` sweep with one control and six XFeat variants:

1. matched global-only control
2. high-budget XFeat reference from RET-03 (`masked_rgb_square_pad`, margin `0.08`, multiscale on, `mnn_min_cossim=0.82`)
3. tighter masked-square-pad margin (`0.02`)
4. bbox-crop square-pad preprocessing (`sam3_mask_crop_square_pad`, margin `0.02`)
5. bbox-crop plus single-scale extraction
6. bbox-crop plus single-scale extraction plus `mnn_min_cossim=0.70`
7. bbox-crop plus single-scale extraction plus `mnn_min_cossim=0.65`

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025`, `full_labeled_train` retrieval audit |
| Compute | 7 single-GPU array tasks, default `%2` concurrency, `32G` memory |
| Global branch | `miewid-msv3` on Salamander SAM3 square-pad control |
| XFeat branch | `long_edge=1024`, `top_k=4096`, `knn_k=300`, reciprocal-rank fusion |
| Code | reuse [run_xfeat_shortlist_audit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/04-retrieval-graph/010-xfeat-shortlist-augmentation-audit/scripts/run_xfeat_shortlist_audit.py) from RET-03 |
| Reporting | fixed `--b-values 300` for shortlist-pair comparison, while the script still records `mAP@10/100/300` |

### Procedure

1. Build the Salamander global shortlist control at `k=300`, `b=300`.
2. Run the six XFeat variants with the same global branch and retrieval fusion rule.
3. Compare one-way and mutual same-ID pair recall at `B=300`.
4. Check whether any variant improves recall without another severe `mAP@300` collapse.

### Variables

- **Independent**: preprocessing mode, `seg_crop_margin_frac`, `dense_multiscale`, `mnn_min_cossim`
- **Dependent**: one-way and mutual pair recall / precision at `B=300`, `mAP@10/100/300`, complementarity vs control
- **Controlled**: species, backbone, `k=300`, `b=300`, `long_edge=1024`, `top_k=4096`, `pair_score_mode=match_ratio`, no downstream local matching

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| same-ID one-way pair recall at `B=300` | direct measure of whether the variant brings more true Salamander pairs into the shortlist |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| mutual pair recall / precision at `B=300` | whether recovered pairs survive a stricter graph view |
| `mAP@10`, `mAP@100`, `mAP@300` | ranking quality, especially whether “more recall” is just late-list reshuffling |
| new true pairs vs global control | complementarity check |
| runtime | whether the cleaner variant is still practical |

### Success Criteria

- Any XFeat variant beats both the matched global control and the RET-03 Salamander high-budget XFeat reference on one-way `R@300`.
- The best variant does not pay for small recall gains with another catastrophic `mAP@300` collapse.

### Decision Rule

- Promote a Salamander-only XFeat follow-up only if one of these no-training variants materially improves shortlist coverage at `B=300`.
- If none beat the reference, treat this as a negative closure on the current no-training XFeat salvage path.

## Limitations

- Retrieval-only; no ARI claim
- The sweep is Salamander-only and should not be generalized to Lynx or SeaTurtle
- Margin is tested only at the aggressive `0.02` endpoint; a narrower interpolation can wait until a direction wins
