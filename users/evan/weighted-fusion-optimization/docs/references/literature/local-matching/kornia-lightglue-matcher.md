# Reference: Kornia LightGlueMatcher

**Source**:
- https://kornia.readthedocs.io/en/stable/feature.html
- https://github.com/kornia/kornia/blob/v0.8.2/kornia/feature/integrated.py
**Date Captured**: 2026-03-17
**Type**: documentation
**Why It Matters Here**: This is the implementation reference for the repo's first `kornia + LightGlue` channel, `kornia_disk_lg`.

## Summary

Kornia exposes `LightGlueMatcher` as a geometry-aware matcher that consumes descriptors plus LAFs and image size metadata. The docs and the `v0.8.2` integrated matcher source confirm that `DISK` is a supported feature family and that the matcher works directly on the descriptor/LAF representation the repo already builds in `kornia_backend.py`. That makes `kornia_disk_lg` the clean first LightGlue-backed Kornia extension for this workspace.

## Key Takeaways

- `LightGlueMatcher` is already part of Kornia's integrated local-feature API.
- `DISK` is an officially supported LightGlue feature family in Kornia.
- The matcher takes descriptors, LAFs, and image size metadata, which matches the data already produced by the repo's `KorniaLocalChannel`.
- This is a much safer first implementation than a speculative `KeyNet + LightGlue` branch.

## Evidence Or Claims Worth Testing

- `kornia_disk_lg` should be compared directly against `kornia_disk_adalam` and `kornia_disk_smnn` on the same Salamander raw-A0 branch.
- If `kornia_disk_lg` is competitive, only then consider exposing more LightGlue-backed Kornia variants.

## Connections

- Related experiments: [004-salamander-a0-wildfusion-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/004-salamander-a0-wildfusion-ladder)
- Related working-knowledge entries: [working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as implementation guidance, test the actual ARI impact.
- Concrete follow-up: use `kornia_disk_lg` in the Salamander raw-A0 ladder before broadening the Kornia-LightGlue search surface.

## Confidence And Limits

- Confidence: high
- Main limitation: the docs justify the implementation surface, not the AnimalCLEF ARI outcome.
