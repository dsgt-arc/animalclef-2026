# Proposal: 001-salamander-orientation-canonicalization

**Status**: ready-to-run
**Created**: 2026-03-13
**Author**: Codex

## Objective

- Primary metric: `ARI`
- Target scope: `SalamanderID2025` species-specific preprocessing and view normalization
- Decision target: whether metadata-driven orientation canonicalization should become part of the default Salamander pipeline on top of the current `sam3_masked_rgb_square_pad` + MegaDescriptor + raw `wt_aliked_lg` stack

## Current Setup Status

- `src/` support for phase-1 metadata-driven orientation canonicalization is implemented.
- This experiment now has a pinned base config plus runnable discovery and CV launcher scripts.
- The next action is no longer code work; it is launching the fold-0 discovery matrix and reviewing the aggregate comparison outputs.

## Hypothesis

The current Salamander winner still asks the global and local stages to compare the same individual across two dominant pose frames: `top` and `right`. If we rotate images into a shared canonical frame before embedding and local matching, retrieval should keep more same-ID neighbors and local `match_ratio` scores should become more comparable across views. If that nuisance variance is real, the canonicalized pipeline should beat the non-canonical baseline on validation `ari_selected` while preserving or improving pairwise and BCubed F1.

## Compare Against

- Competition host baseline: `examples/animalclef-2026-baseline.py` Salamander path, which uses MegaDescriptor and DBSCAN without this workspace's later Salamander-specific preprocessing or local channel stack.
- Workspace baseline: `experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md`, where `sam3_masked_rgb_square_pad` established the current best global preprocessing base at `ari_selected=0.2752`.
- Previous best-known for target species/stage: `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md`, where fold-0 `tta-vflip` reached `ari_selected=0.3647` on top of the `007` raw-ALIKED square-pad stack. This is the current best reviewed Salamander result, but outer-fold confirmation is still running.
- Working-knowledge entry to confirm or challenge: `docs/concepts/working-knowledge.md` Salamander row and Salamander preprocessing notes.

## Background

### Public prior from AnimalCLEF 2025

The public `dongyeonkim10` participant note is the most directly relevant external signal for this idea. It reports Salamander orientation normalization plus TTA as part of a species-specific pipeline, and the search snippet plus linked repository indicate the normalization rule was metadata-driven rather than learned. In that setup, Salamander `right` images were rotated `90` degrees counter-clockwise, `bottom` images `180` degrees, and `left` images `90` degrees clockwise so the canonical target frame became `top`.

Sources:

- `dongyeonkim10` paper: `https://ceur-ws.org/Vol-4038/paper_245.pdf`
- accompanying public repository: `https://github.com/dongyeon1031/AnimalCLEF2025`

This is not proof that the exact same trick will win here, but it is a credible public prior and it aligns unusually well with the direction this repo is already taking: Salamander-specific preprocessing, strong local matching, and TTA.

### Relation to newer UV-unwrapping literature

Two additional papers are relevant, but they support a later phase rather than changing the first SAL-13 run:

- `Normal-guided Garment UV Prediction for Human Re-texturing` (`arXiv:2303.06504`) provides the methodological basis for self-supervised, normal-guided canonical UV mapping.
- `Unsupervised Pelage Pattern Unwrapping for Animal Re-identification` (`arXiv:2506.15369`) applies that kind of geometry-aware unwrapping directly to animal re-identification and reports up to `5.4%` accuracy improvement on seals and leopards.

These papers strengthen the overall canonicalization thesis, but they do not argue for skipping the cheap experiment. They argue for sequencing:

1. run metadata-driven orientation canonicalization first,
2. only build UV-style texture unwrapping if the simple canonicalization direction already shows value.

### Why this is attractive in this repo

- Salamander orientation metadata coverage is effectively complete in the local challenge files.
- The dominant labels are `top` and `right`, so a simple `90` degree rotation policy can remove a large source of gross pose variance without needing a new model.
- The current best Salamander stack already depends on species-specific preprocessing. Orientation canonicalization is therefore a continuation of the winning direction rather than a random branch.
- The current best TTA setting is `vflip`, which suggests the model still benefits from pose normalization. Canonicalization may either amplify that gain or make some of the TTA redundant.

### How the current winner was set up

Experiment `008` is the immediate template for this work. It took the `007` winner and changed only the TTA policy.

| Component | Current winning setup |
|-----------|------------------------|
| Base config path | `experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/config.yaml` |
| Dataset scope | `SalamanderID2025` only |
| Split protocol | outer fold `0` discovery, `5`-fold grouped CV with nested threshold tuning |
| Preprocessing | `sam3_masked_rgb_square_pad` |
| Global branch | `MegaDescriptor-L-384` |
| Local branch | single raw `wt_aliked_lg` channel |
| Local scoring | `match_ratio` |
| Fusion | `equal_average` with `uncalibrated_local_normalization=rank` |
| Clustering | `components` with tuned threshold grid up to `0.96` |
| Discovery sweep mechanics | one pinned base YAML, materialized into per-variant configs by `scripts/materialize_tta_configs.py` |
| Discovery variants | `tta-off`, `tta-hflip`, `tta-vflip`, `tta-hflip-vflip` |
| Comparison outputs | `comparison_tta_variants.json` and `comparison_tta_variants.md` |
| CV confirmation mechanics | launcher job plus one GPU per selected variant via `confirm_cv.sbatch` |

That setup is worth preserving here. The cleanest SAL-13 design is to keep the same baseline stack, change only orientation handling, and reuse the same discovery-plus-confirmation pattern.

## Recommended Implementation Strategy

### Recommended path: metadata-aware on-the-fly canonicalization in `src/`

This is the preferred implementation. The rotation rule is deterministic, cheap, and reusable. Adding it to the pipeline once is better than maintaining a side dataset of pre-rotated images.

Recommended phase-1 policy:

- Strategy: metadata-driven label rotation
- Canonical target: `top`
- Rotation map:
  - `top` -> `0` degrees
  - `right` -> `90` degrees counter-clockwise
  - `bottom` -> `180` degrees
  - `left` -> `90` degrees clockwise
- Unknown or missing labels: passthrough with counters in diagnostics
- Apply point: immediately after image load, before segmentation-backed preprocessing, global embedding transforms, and local feature extraction

This order matters. If the image is rotated before `sam3_masked_rgb_square_pad`, then segmentation, masking, global embeddings, and local matching all operate in the same canonical frame.

### Fast prototype fallback: precompute canonicalized images outside `src/`

This is possible, but it is not the recommended long-term path.

- Pros:
  - no production `src/` changes required for the first proof-of-concept
  - easy to inspect raw rotated images on disk
- Cons:
  - duplicates dataset state
  - makes stage-specific toggles awkward
  - is easier to let go stale
  - does not generalize to later metadata-aware preprocessing work

Use this only if you want an emergency one-off proof before touching the pipeline.

### Heavier phase-2 extension: UV-space texture canonicalization

If SAL-13 phase 1 works, the next research jump is not "more flips"; it is likely canonical texture unwrapping. That would move beyond `top/right/left/bottom` label rotation into a learned mapping from each Salamander image to a pattern-preserving UV-like space.

That path is supported by the two papers above, but it should not be folded into the first run because it would require:

- a Salamander mask or silhouette path robust enough for UV prediction
- surface-normal estimation or an equivalent geometry cue
- a learned UV-mapping model or adaptation of an existing one
- a canonical texture renderer or cached unwrapped outputs
- a decision about whether the unwrapped view replaces or augments the current square-pad image view

## Required `src/` Changes

The main constraint is architectural: current preprocessing transforms are image-only, while orientation canonicalization depends on per-row metadata. The experiment therefore needs a metadata-aware preprocessing path.

| Area | Files | Planned change | Why |
|------|-------|----------------|-----|
| Config schema | `src/animalclef_pipeline/config.py` | Add an `OrientationCanonicalizationConfig` nested under `PreprocessingConfig`, with fields such as `enabled`, `datasets`, `strategy`, `canonical_target`, `apply_to_global`, `apply_to_local`, and `fallback_mode`. Add validation for allowed targets and strategies. | The experiment needs a real config surface rather than hard-coded experiment scripts. |
| Metadata-aware preprocessing core | `src/animalclef_pipeline/preprocess/orientation.py` | Add a new module that converts metadata orientation labels into PIL rotations and exposes a small callable object for row-aware image canonicalization. | Keeps the logic isolated and reusable. |
| Preprocess builders | `src/animalclef_pipeline/preprocess/__init__.py` | Extend the preprocess builder path so it can return or compose metadata-aware orientation handling in addition to the existing image-only transforms. | Current `build_pre_transform_for_mode()` is not enough on its own. |
| Dataset wrappers | `src/animalclef_pipeline/data/datamodule.py` | Add a metadata-aware dataset wrapper or optional `row_transform` path inside `make_image_dataset()`. | This is the key missing capability. Without it, the pipeline cannot apply metadata-driven transforms before model transforms. |
| Split state | `src/animalclef_pipeline/dataset_split.py` | Store both the ordinary image transform and the metadata-aware orientation transform in the split state, or replace them with a small preprocess bundle abstraction. | Local matching and prediction stages need access to the same resolved orientation policy. |
| Global embedding stage | `src/animalclef_pipeline/stages/embed_stage.py`, `src/animalclef_pipeline/embed/pipeline.py` | Thread the orientation transform through global similarity computation for each preprocessing view mode. | Global retrieval must see the same canonicalized frame being evaluated. |
| Local matching stage | `src/animalclef_pipeline/stages/local_match_stage.py`, `src/animalclef_pipeline/match/wildlife_backend.py`, `src/animalclef_pipeline/match/kornia_backend.py` | Pass the orientation transform into dataset construction for local feature extraction. | Otherwise only the global branch would canonicalize, which is a useful ablation but not the full idea. |
| Pair benchmark and diagnostics | `src/animalclef_pipeline/runners/pair_benchmark.py` | Allow the benchmark path to evaluate orientation-canonicalized pairs and record orientation-aware diagnostics. | Needed to understand whether gains come from better cross-orientation pair handling. |

### Areas that should not need changes for phase 1

- `fusion/`
- `cluster/`
- `submission/`
- calibration logic
- spot-geometry descriptor code, unless SAL-13 later expands beyond the current raw-ALIKED base

Those components should remain fixed in the first SAL-13 run so the experiment isolates orientation handling rather than mixing in extra changes.

### Additional `src/` work that UV unwrapping would require later

This is explicitly out of scope for SAL-13 phase 1, but the papers imply the following extra modules for a future heavy branch:

- normal estimation or geometry-prediction support
- UV-map prediction or canonical texture mapping
- optional artifact caching for unwrapped textures
- a multiview or fusion path that combines raw image space and unwrapped texture space
- species-specific training or adaptation code

## Recommended Internal Abstraction

The smallest workable patch is to add an optional `row_transform` parameter to dataset creation and thread it through the current call sites. The cleaner patch is to introduce a small preprocess bundle abstraction that carries:

- `image_transform`
- `row_transform`
- `mode_name`

Recommended direction: use the cleaner abstraction if you are already touching more than three call sites. Orientation canonicalization is probably the first of several metadata-aware preprocess ideas, and a one-off boolean branch will not age well.

## Proposed Config Surface

Proposed YAML shape once `src/` support exists:

```yaml
preprocessing:
  default_mode: "none"
  dataset_modes:
    SalamanderID2025: "sam3_masked_rgb_square_pad"
  orientation:
    enabled: true
    datasets: ["SalamanderID2025"]
    strategy: "metadata_label_rotation"
    canonical_target: "top"
    apply_to_global: true
    apply_to_local: true
    fallback_mode: "passthrough"
```

Planned phase-1 behavior:

- keep `dataset_modes.SalamanderID2025 = sam3_masked_rgb_square_pad`
- canonicalize first
- then run the existing segmentation-backed square-pad transform

That keeps SAL-13 aligned with the current winner instead of silently changing the view recipe as well.

## Method

### Approach

Run a tightly controlled ablation around the current Salamander winner. The first discovery sweep should test whether metadata-driven canonicalization helps only the global branch or the full global-plus-local stack, and whether the current `vflip` TTA remains beneficial after canonicalization.

### Setup

| Component | Details |
|-----------|---------|
| Data | `SalamanderID2025` only |
| Split protocol | fold-0 discovery first, then outer-fold CV only for the best one or two canonicalized variants |
| Baseline config | `experiments/10-species-specialized/001-salamander-orientation-canonicalization/config.yaml`, pinned today to the current `008` fold-0 winner shape |
| Compute | same order of magnitude as `008`; rotation cost is negligible relative to SAM3 + ALIKED matching |
| Dependencies | no new external model is required for phase 1; PIL and torchvision rotation are sufficient |
| Code | preprocessing, dataset wrapper, global stage, local stage, experiment scripts |

### Procedure

1. Add metadata-aware orientation canonicalization to the pipeline.
2. Build a visual QA script that shows raw, rotated, and post-square-pad views for a stratified set of Salamander rows by orientation label.
3. Materialize a small four-variant discovery sweep from the pinned base config.
4. Run fold-0 discovery with one GPU per variant.
5. Write aggregate comparison outputs and orientation-aware diagnostics.
6. If a canonicalized variant wins, run a small follow-up TTA check only on that winning scope if needed.
7. Confirm the strongest one or two canonicalized variants with outer-fold CV against the non-canonical baseline.

## Discovery Matrix

The first matrix should stay small and answer the three most important questions:

1. does canonicalization help at all,
2. is the gain global-only or full-stack,
3. does canonicalization make `vflip` unnecessary.

Recommended fold-0 matrix:

| Variant | Canonicalization | Apply to global | Apply to local | TTA | Why it belongs |
|---------|-------------------|-----------------|----------------|-----|----------------|
| `canon-off` | disabled | n/a | n/a | current best at run time | control |
| `canon-global-top` | metadata -> `top` | yes | no | current best at run time | isolates retrieval/global effect |
| `canon-global-local-top` | metadata -> `top` | yes | yes | current best at run time | full idea |
| `canon-global-local-top-tta-off` | metadata -> `top` | yes | yes | off | checks whether canonicalization replaces the need for `vflip` |

### Baseline pinning rule

- If `SAL-02` CV finishes before SAL-13 runs, pin `canon-off` to the confirmed `SAL-02` winner.
- If `SAL-02` CV is still in flight while SAL-13 code work lands, develop against the current reviewed `008` fold-0 winner (`tta-vflip`) but do not promote SAL-13 into working knowledge until the non-canonical baseline is confirmed.

### Optional second mini-sweep

Only if a canonicalized variant wins the first matrix:

- retest TTA for the winning canonicalization scope with `tta-off`, `tta-hflip`, and `tta-vflip`
- do not rerun `hflip+vflip` unless the simpler policies are inconclusive

That keeps the job count modest and matches the cluster guidance in `AGENTS.md`.

## Evaluation

### Primary Metric

| Metric | Description |
|--------|-------------|
| `ari_selected` | competition objective and promotion gate |

### Secondary Metrics

| Metric | Description |
|--------|-------------|
| `pairwise_f1` | pair-level clustering quality |
| `bcubed_f1` | cluster assignment quality |
| `largest_cluster_share_test` | giant-cluster risk on unlabeled test |
| runtime | operational cost |
| tuned threshold | whether canonicalization changes the selected graph threshold materially |

### Orientation-aware diagnostics that should be added

- retrieval recall or shortlist retention stratified by orientation match:
  - same-orientation positive pairs
  - cross-orientation positive pairs
- local match count or `match_ratio` distribution for cross-orientation positive pairs
- orientation-label counts before and after canonicalization
- visual QA grid for at least `32` sampled images across `top`, `right`, `left`, and `bottom`

These diagnostics matter because ARI alone will not explain whether the gain comes from the intended mechanism.

### Success Criteria

- Confirm for promotion into CV if fold-0 `ari_selected` beats the matched non-canonical control by at least `0.01`, or by at least `0.005` with cleaner orientation-aware diagnostics and no obvious test giant-cluster regression.
- Reject if ARI is flat or worse, or if the gains appear only in superficial diagnostics while cluster quality does not move.
- Treat UV-unwrapping follow-up as justified only if phase-1 orientation canonicalization shows a real ARI gain or at least a strong cross-orientation retrieval gain.

### Decision Rule

- Adopt as the new Salamander default only if the best canonicalized variant wins mean CV ARI against the best non-canonical baseline.
- Keep as diagnostic if it improves cross-orientation retrieval but does not move ARI enough to matter.
- If canonicalization helps global-only but hurts local matching, keep the idea alive as a global-view specialization rather than forcing it into the full stack.

## Failure Modes And QA Checklist

- Wrong rotation mapping:
  - verify the exact `right -> 90 CCW`, `bottom -> 180`, `left -> 90 CW` policy visually before scoring runs
- Metadata label mismatch:
  - count label frequencies and inspect samples from each label bucket
- Silent stage mismatch:
  - confirm the chosen scope really applies to both global and local paths when expected
- Double normalization:
  - if Salamander spot-geometry channels are later re-enabled, review whether their existing orientation-aware descriptor logic would become redundant
- Segmentation interaction:
  - verify `sam3_masked_rgb_square_pad` still produces sensible crops after rotation

## Deliverables

- experiment-local base config and proposal
- materialized generated configs for the discovery sweep
- `comparison_orientation_variants.json`
- `comparison_orientation_variants.md`
- `orientation_visual_qa.md` or equivalent grid outputs
- outer-fold comparison bundle if promotion to CV happens

## Limitations

- `SAL-02` confirmation is still the final non-canonical anchor, so SAL-13 should not skip that comparison discipline.
- Metadata-driven orientation canonicalization removes coarse `90` degree pose variance, not fine body bend or camera tilt.
- The current best Salamander stack does not use spot-geometry channels, so SAL-13 phase 1 should stay focused on the winning raw-ALIKED path.
