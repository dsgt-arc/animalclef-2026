# Reference: ALIKED

**Source**:
- https://github.com/Shiaoming/ALIKED
- https://arxiv.org/pdf/2304.03608.pdf
**Date Captured**: 2026-03-15
**Type**: documentation
**Why It Matters Here**: `wt_aliked_lg` is currently the strongest reviewed Salamander local channel in this workspace, so the official ALIKED interface and limitations matter for the next round of tuning.

## Summary

ALIKED is presented as a lighter and more robust upgrade over ALIKE, using a sparse deformable descriptor head to improve descriptor quality efficiently. The official repo exposes model variants (`aliked-t16`, `aliked-n16`, `aliked-n16rot`, `aliked-n32`) and detection controls via `top_k`, score threshold, and `n_limit`. For this workspace, the most important point is that ALIKED has more operating-point freedom than the current config surface exposes, and one of those variants is explicitly trained to be more rotation stable.

## Key Takeaways

- ALIKED is explicitly positioned as both more robust and more efficient than ALIKE.
- The public interface supports either threshold-based detection or top-`K` detection, with `n_limit` defaulting to `5000`.
- The repository exposes multiple model variants, including a rotation-augmented `aliked-n16rot`.
- The limitations section says ALIKED is still detector-based and can struggle with large rotations compared with detector-free methods.

## Evidence Or Claims Worth Testing

- Current `local_max_kp` sweeps are valid, but they are not the full ALIKED operating-point space because model variant and detector-threshold choices are still fixed.
- If orientation variability remains a bottleneck after current Salamander sweeps, exposing ALIKED model choice, especially rotation-aware variants, is worth a code-backed follow-up.
- For species with stable viewpoint and fine texture, plain `aliked-n16` or `aliked-n32` may remain better than a heavier detector-free alternative.

## Connections

- Related experiments: [experiments/05-local-matching/001-salamander-aliked-operating-point](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/05-local-matching/001-salamander-aliked-operating-point), [experiments/10-species-specialized/001-salamander-orientation-canonicalization](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: adopt as a current top prior, test its operating point more aggressively, and keep model-variant exposure as a second-stage code option.
- Concrete follow-up: finish the current ALIKED operating-point sweep, then compare ALIKED against DISK, SuperPoint, and Kornia challengers under matched retrieval and clustering settings.

## Confidence And Limits

- Confidence: high
- Main limitation: the official README is not an AnimalCLEF benchmark and does not say which ALIKED variant is best for wildlife imagery.

## Raw Notes

- This workspace currently controls ALIKED mainly through `local_max_kp`, image resize, and downstream score mode.
- If `wt_aliked_lg` remains near the top after the broader bakeoff, exposing ALIKED model choice is justified.

