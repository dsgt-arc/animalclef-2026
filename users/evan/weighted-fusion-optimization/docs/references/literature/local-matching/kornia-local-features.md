# Reference: Kornia Local Features and Image Matching

**Source**:
- https://kornia.readthedocs.io/en/stable/feature.html
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: Kornia is the repo's second local-matching surface and is the closest public implementation path to the affine-aware matcher expansion described in the 2025 first-place paper.

## Summary

Kornia's feature module covers detector-based and detector-free matching, including `KeyNet`, `DISK`, `HardNet`, `AdaLAM`, `LightGlue`, and `LoFTR`. The docs include benchmark guidance showing `DISK-LightGlue` as strong on outdoor matching tasks and `LoFTR` as strongest on indoor scenes, while `AdaLAM` and classical-affine pipelines remain viable geometry-aware baselines. For this workspace, Kornia is the right place to test whether affine robustness and non-wildlife-tools matchers can beat the current wildlife-tools defaults.

## Key Takeaways

- Kornia supports both learned and geometry-aware local matching families relevant to wildlife imagery.
- The docs explicitly recommend `DISK-LightGlue` and similar learned methods for outdoor scenes, which is the closest public proxy to field wildlife conditions.
- `LoFTR` is a detector-free semi-dense matcher and should be treated as a special slow challenger, not the default search branch.
- `AdaLAM` remains a reasonable affine-aware baseline and matches the first-place paper's rationale for bringing Kornia into the stack.

## Evidence Or Claims Worth Testing

- `kornia_disk_adalam` and `kornia_keynet_adalam` deserve to be in the first serious cross-species bakeoff, especially for SeaTurtle and Lynx.
- The code-supported `SMNN` variants (`kornia_keynet_smnn`, `kornia_disk_smnn`) should be included in pair-benchmark even though the template config does not list them by default.
- Kornia channels need their own keypoint-budget sweep through `local.kornia_max_kp`; they should not inherit wildlife-tools assumptions blindly.

## Connections

- Related experiments: [docs/experiments/backlog.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/experiments/backlog.md), [src/animalclef_pipeline/match/kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test.
- Concrete follow-up: include the four code-supported Kornia variants in the cross-species pair benchmark, then push only the best one or two to full ARI sweeps.

## Confidence And Limits

- Confidence: medium
- Main limitation: Kornia's published benchmarks are not wildlife benchmarks and therefore are only directional priors.

## Raw Notes

- The repo currently wires `AdaLAM` and `SMNN` through `KorniaLocalChannel`.
- If Kornia wins on pair-benchmark but not ARI, shortlist quality or clustering may be the limiting stage rather than the matcher itself.

