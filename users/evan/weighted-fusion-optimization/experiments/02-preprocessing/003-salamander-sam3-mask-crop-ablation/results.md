# Results: 003-salamander-sam3-mask-crop-ablation

**Date Completed**: 2026-03-12  
**Author**: evan

## Summary

Four matched Salamander-only runs completed successfully with the same local stack as the later salamander local ablations (`wt_aliked_lg` + `kornia_keynet_adalam`).

`sam3_masked_rgb_square_pad` is the clear winner.

It improves validation `ari_selected` from `0.1543` on the raw control to `0.2752` while also improving pairwise and BCubed F1 and sharply reducing singleton-heavy predictions.

**Verdict**: promote `sam3_masked_rgb_square_pad` to the default Salamander global preprocessing base for any experiment that is trying to maximize absolute ARI.

## Sweep Table

| Setting | Salamander preprocessing mode | Wall time (s) | Salamander ARI | Delta vs raw | Salamander Pairwise F1 | Salamander BCubed F1 | Salamander val clusters | Salamander val singletons | Salamander singleton rate | Notes |
|---------|-------------------------------|---------------|----------------|--------------|------------------------|----------------------|-------------------------|----------------------------|---------------------------|-------|
| control-raw | `none` | 285 | 0.1543 | 0.0000 | 0.1616 | 0.5382 | 54 | 47 | 0.8704 | No segmentation (raw baseline) |
| salamander-sam3-mask-crop | `sam3_masked_rgb` | 2664 | 0.1844 | +0.0301 | 0.1942 | 0.5581 | 51 | 42 | 0.8235 | Segment -> black background -> direct resize |
| salamander-sam3-mask-crop-square-pad | `sam3_masked_rgb_square_pad` | 2791 | 0.2752 | +0.1209 | 0.2883 | 0.6127 | 44 | 29 | 0.6591 | Segment -> black background -> crop-to-mask -> square pad |
| salamander-sam3-mask-crop-square-pad-fullframe | `sam3_masked_rgb_square_pad_fullframe` | 2653 | 0.2534 | +0.0991 | 0.2642 | 0.5930 | 47 | 33 | 0.7021 | Segment -> black background -> full-frame square pad |

## Analysis

### Main finding

The crop-to-mask square-pad variant is the best result in this sweep by a wide margin:

- `sam3_masked_rgb_square_pad`: `0.2752`
- `sam3_masked_rgb_square_pad_fullframe`: `0.2534`
- `sam3_masked_rgb`: `0.1844`
- raw control: `0.1543`

That means:

- crop-to-mask square padding beats the raw control by `+0.1209` ARI
- crop-to-mask square padding beats direct masked resize by `+0.0909` ARI
- crop-to-mask square padding beats full-frame square padding by `+0.0218` ARI

The gain is not just ARI. The winning variant also improves:

- pairwise F1 from `0.1616` to `0.2883`
- BCubed F1 from `0.5382` to `0.6127`
- singleton rate from `0.8704` to `0.6591`

This is a strong signal that the improvement is structural, not a fragile threshold artifact.

### What the ablation says about the preprocessing design

- `sam3_masked_rgb` helps a little, so removing background is directionally correct.
- `sam3_masked_rgb_square_pad_fullframe` helps much more, so preserving aspect ratio matters.
- `sam3_masked_rgb_square_pad` is best, so the critical step is not just padding to square. The main gain comes from cropping tightly to the salamander before padding and resizing.

This strongly argues against using direct masked resize as the default Salamander view.

### Relationship to later salamander experiments already on disk

The later salamander local ablations do not overturn this result:

- experiment `004` (`sam3_mask_crop`) reaches only `0.1543` ARI, so the text-box / mask-crop path is not competitive with the square-pad path
- experiment `005` body-masked local improves over its raw local control (`0.1384` vs `0.1177`), but both are still far below `0.2752`
- experiment `006` tops out at `0.1923` (`raw-ratio`) and `0.1896` (`body-ratio`), also well below `0.2752`

So, if the goal is best absolute ARI, the current strongest base is still this experiment's `sam3_masked_rgb_square_pad` preprocessing, not any of the already-run follow-up local-mask variants in their current form.

## Pipeline QA

The 003 pipeline run itself looks clean.

- All four runs completed and wrote `summary.json`, `submission.csv`, and registry entries.
- No exceptions, tracebacks, or segmentation fallback warnings appeared in the SLURM logs or per-run logs.
- The only submission warning is expected: these are Salamander-only partial-dataset runs, so missing benchmark rows were filled with `cluster_error_0`. These submissions are debug artifacts, not final competition submissions.

Two details are easy to misread but are not errors:

- In `salamander-sam3-mask-crop`, `val.components_threshold=0.92` while `cluster_params.threshold=0.94`.
- The logs show this is expected from nested tuning with deployment refit on the full validation pool: selection happened at `0.92`, then the deployment refit chose `0.94`.

Operationally, the masked variants are much slower than raw:

- raw control wall time: `285s`
- best variant wall time: `2791s`

Most of that extra cost comes from the masked global embedding pass and the masked local channels, not from clustering.

## Artifacts

| Type | Location |
|------|----------|
| Logs | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/slurm-27984_*.{out,err}` |
| Run outputs | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/{control-raw,salamander-sam3-mask-crop,salamander-sam3-mask-crop-square-pad,salamander-sam3-mask-crop-square-pad-fullframe}` |
| Registry | `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/artifacts/experiment_registry.jsonl` |
| SLURM array | `27984_[0-3]` |

## Next Steps

- If you only care about best absolute ARI, treat `sam3_masked_rgb_square_pad` as the new Salamander preprocessing default.
- If experiments `005` and `006` were meant only as diagnostic local ablations, do not change them.
- If experiments `005` and `006` were meant to search for the best absolute ARI, then their current base is no longer the right one. Rerun only the strongest follow-up variants on top of `sam3_masked_rgb_square_pad`, not on top of raw or direct masked resize.
- The only follow-up local variants worth carrying forward for that purpose are the promising ones: `005` body-masked local and, secondarily, the `match_ratio` scoring variants from `006`.
- Do not spend more time on `sam3_masked_rgb`, `sam3_masked_rgb_square_pad_fullframe`, `sam3_mask_crop`, or spot-masked local if the objective is purely best absolute ARI.
