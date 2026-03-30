# Reference: DataBoom 1st Place AnimalCLEF 2025 Walkthrough

**Source**:
- https://ceur-ws.org/Vol-4038/paper_251.pdf
- https://ceur-ws.org/Vol-4038/paper_231.pdf
**Date Captured**: 2026-03-15
**Type**: paper
**Why It Matters Here**: This is the closest public description of a winning global-plus-local AnimalCLEF stack. This note is a detailed non-verbatim markdown walkthrough of the full paper so the repo keeps the method structure locally without relying on chat memory.

## Summary

DataBoom's winning 2025 system is not "just add more matchers." The paper describes a staged system: stronger global retrieval, a top-`B` candidate shortlist, multiple local extractor-matcher pairs, weighted score aggregation, and a novelty threshold. The strongest transferable lesson for this workspace is the pipeline shape, not the exact 2025 objective, because the paper optimized open-set GeoMean while this repo is ARI-first.

## Key Takeaways

- Their winning pipeline kept the coarse-to-fine structure: global shortlist first, local rescoring second, fusion third.
- They explicitly replaced the baseline global embedder with `miewid-msv3` for candidate selection.
- They widened the local search space beyond baseline ALIKED + LightGlue by adding Kornia-based affine-aware pipelines and more high-keypoint local matchers.
- Salamander segmentation was not a side detail; it was one of the named steps in the gain ladder.
- Their shortlist operating point was `B = 50`, which matches this repo's current `b = 50` default closely enough to use as a starting anchor.
- Their fusion weights were optimized with Powell, but against 2025 GeoMean, not ARI. That metric mismatch matters.

## Evidence Or Claims Worth Testing

- `miewid-msv3` may be the better shortlist model even when a different global backbone wins as a standalone embedder on a specific species.
- Multi-channel local fusion should be evaluated only after single-channel ranking and operating-point tuning are clear.
- High keypoint budgets can matter, but only after confirming that retrieval recall and local runtime remain defensible.
- Salamander segmentation should remain enabled during local-matcher studies rather than treated as a preprocessing branch disconnected from matching.

## Connections

- Related experiments: [experiments/05-local-matching/001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point), [experiments/02-preprocessing/008-salamander-squarepad-tta-sweep](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/02-preprocessing/008-salamander-squarepad-tta-sweep), [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt the system structure, test the hyperparameters, ignore the 2025 selection metric as the final decision rule.
- Concrete follow-up: run pair-benchmark pruning first, then species-level ARI sweeps for keypoint budget, shortlist size, fusion, and clustering.

## Confidence And Limits

- Confidence: high
- Main limitation: the paper reports a winning recipe for 2025 GeoMean, not a directly reusable recipe for 2026 ARI.

## Paper Walkthrough

This walkthrough is intentionally non-verbatim. It tracks every section of the paper in markdown form so future experiment planning can use the content without re-opening the PDF.

### Title, Scope, and Framing

- The paper presents the system as an open-set wildlife recognition pipeline for AnimalCLEF 2025.
- The framing is "mapping-oriented" and progressive: reduce the candidate set first, then spend compute on detailed local verification.
- The authors emphasize robustness to clutter, occlusion, and shooting-condition changes rather than a single species-specific trick.

### Abstract

- The abstract lays out four stages: global filtering, local feature matching with multiple detector-descriptor pairs, weighted score synthesis, and calibrated novelty filtering.
- The method claim is balanced accuracy on both known and unseen individuals, not maximum closed-set identity accuracy.
- For this repo, the useful abstraction is: local evidence is treated as a second-pass verifier, not as a full all-pairs replacement for global retrieval.

### Section 1: Introduction

- The introduction motivates animal re-identification as non-invasive monitoring under variable field conditions.
- It highlights a familiar failure mode for this repo: models can latch onto background and capture conditions instead of identity cues.
- The challenge framing is open set: test images may belong to known or unseen individuals.
- Transfer for this workspace:
  - background suppression matters when it changes the identity signal seen by local matchers;
  - novelty handling is part of the final decision, even if local ARI experiments do not expose the same 2025 metric directly.

### Section 2: Related Work

- The paper names the ingredients it combines: global descriptors, local keypoint matching, and isotonic calibration.
- The related-work framing is light, but the implication is strong: the system was assembled from known robust blocks rather than from one new backbone.
- That matches this repo's current architecture and argues for disciplined composition search rather than a rush to write new model code.

### Section 3: Evaluation

- The 2025 evaluation used `BAKS`, `BAUS`, and their geometric mean.
- This is an important mismatch with this workspace. A channel that helps open-set GeoMean is not automatically the one that maximizes ARI after graph construction and clustering.
- Transfer rule for this repo:
  - keep their pipeline ideas;
  - re-run selection under `ari_selected`;
  - treat 2025 thresholds and fusion weights as priors, not defaults.

### Section 4.1: Data Preprocessing and Segmentation Strategy

- The paper explicitly calls out salamander images as cluttered and partially occluded by human hands.
- They built an extra salamander segmentation dataset with `817` annotated images and fine-tuned `YOLOv11m-seg`.
- Reported segmentation metrics:

| Metric | Value |
|---|---:|
| `mAP50` | `0.95` |
| `mAP50-90` | `0.90` |
| `Recall` | `0.91` |
| `Precision` | `0.95` |

- The argument is practical: better salamander localization improved downstream re-identification by reducing background noise.
- This lines up cleanly with the current workspace evidence that Salamander preprocessing is one of the biggest ARI levers.

### Section 4.2: Baseline Description

- The baseline they start from is WildFusion with:
  - `MegaDescriptor-L-384` global embeddings,
  - ALIKED local features,
  - MatchLightGlue matching,
  - simple fusion,
  - isotonic calibration.
- This matters because their wins are described as incremental improvements over a baseline family that this repo already resembles.
- In other words, the gap between this workspace and the public 2025 winner is not conceptual. It is mostly in operating-point search, channel search, and objective alignment.

### Section 4.3: Baseline Disadvantages

- The paper says the baseline is limited by:
  - only one matching method,
  - a global embedder that may not suit all species,
  - naive averaging of similarity matrices,
  - missing salamander segmentation.
- That list maps almost directly to the search space this repo still needs to close:
  - per-species backbone choice,
  - broader local channel ranking,
  - better fusion selection,
  - salamander-specialized handling.

### Section 5: Methodology Overview

- Their four explicit stages are:

| Stage | Role |
|---|---|
| `1` | initial candidate selection |
| `2` | local feature matching |
| `3` | weighted aggregation |
| `4` | novelty detection |

- This is the correct order for this workspace too. The main experiment mistake to avoid is trying to optimize fusion or clustering before shortlist and local channel quality are stable.

### Section 5.1: Selection of Most Relevant Instances

- They compute global embeddings, cosine distances to train items, and retain the top-`B` candidates.
- The paper states they replaced `MegaDescriptor-L-384` with `miewid-msv3`.
- Reported shortlist size in the main ablation table is `B = 50`.
- Transfer to this repo:
  - `retrieval.b = 50` is a justified anchor;
  - `retrieval.k` and `retrieval.b` still need ARI sweeps because clustering is more sensitive than 2025 identity selection.

### Section 5.2: Local Feature Matching

- The paper broadens the local extractor set to:
  - `KeyNetAffNetHardNet`
  - `DISK (Kornia)`
  - `SuperPoint`
  - `ALIKED`
  - `DISK (wildlife_tools)`
- The matcher set is:
  - `AdaLAM`
  - `GADMatcher`
  - `MatchLightGlue`
- The paper's justification for Kornia is especially relevant here: it gave them affine-aware models and a broader comparison set than wildlife-tools alone.
- This repo already exposes most of the important families:
  - wildlife-tools + LightGlue channels,
  - Kornia `keynet` and `disk` channels with `AdaLAM` and `SMNN`,
  - optional `LoFTR`.
- Practical implication:
  - the codebase already supports the core public winner search space;
  - the missing work is disciplined benchmarking, not a library migration.

### Section 5.3: Weighted Aggregation

- The paper replaced plain averaging with weighted aggregation over extractor-matcher combinations.
- The weights were optimized with `scipy.optimize.minimize(..., method="Powell")`.
- This is structurally close to `fusion.method = "powell_linear"` in this repo.
- The major caveat is the objective: they optimized for 2025 GeoMean, whereas this repo should optimize for validation ARI.
- Transfer rule:
  - Powell-style fusion is a legitimate prior;
  - weight optimization should be judged only by ARI gains on comparable CV.

### Section 5.4: Novelty Detection

- They pick the highest-scoring candidate and apply a threshold `tau` to decide whether the sample is a new individual.
- Thresholds are tuned on validation.
- For clustering-first AnimalCLEF 2026 work, the exact open-set rule does not transfer directly, but the broader lesson does:
  - confidence calibration and threshold tuning cannot be treated as afterthoughts.

### Section 6: Results

- The paper reports an ablation ladder at `B = 50`:

| Step | Reported score |
|---|---:|
| baseline embedding only | `0.369` |
| replace embedder with `miewid-msv3` | `0.412` |
| add local matching | `0.624` |
| add segmentation | `0.639` |
| add embedder in local matchers | `0.648` |
| optimize fusion weights | `0.668` |

- It then states the final system selected `B` and added high-point-limit local matchers, reaching final `GeoMean = 0.713`.
- Species thresholds reported in the paper:

| Species | `tau*` | GeoMean |
|---|---:|---:|
| Eurasian Lynx | `0.119` | `0.795` |
| Salamander | `0.054` | `0.735` |
| Loggerhead Sea Turtle | `0.080` | `0.882` |

- The big message is not that one local matcher won. It is that a strong system came from stacking several improvements that each attacked a different bottleneck.

### Section 7: Discussion

- The authors mention exploring `CLIP`, `DINOv2`, and `LoFTR`, but their species-specific pipeline was the most consistent.
- That supports a two-part conclusion for this repo:
  - new backbones are worth testing, but not before current matcher/fusion space is better explored;
  - species-specialized winners are plausible and should not be treated as a last resort.

### What This Paper Changes For This Workspace

- Do not frame the search as "pick one best matcher globally."
- First determine the best single local channel per species.
- Then test whether multi-channel fusion beats that single-channel winner on ARI.
- Keep shortlist quality, segmentation, and fusion in the same study plan because the paper's gains were cumulative across those stages.

