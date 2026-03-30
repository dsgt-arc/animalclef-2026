# Reference: Viewpoint-Constrained Retrieval for Animal Re-ID

**Source**: Eom et al., "Viewpoint-constrained retrieval and pose-guided heatmap encoder for animal re-identification" (Expert Systems with Applications, 2025), https://www.sciencedirect.com/science/article/pii/S0957417424022048
**Date Captured**: 2026-03-16
**Type**: paper
**Why It Matters Here**: This is the clearest directly relevant paper I found arguing that viewpoint-aware retrieval improves animal re-identification under pose variation.

## Summary

The paper proposes viewpoint-constrained retrieval and a pose-guided encoder, reporting meaningful gains on Hanwoo cattle re-identification. The core idea is simple: retrieval quality improves when candidates are compared within compatible viewpoints rather than forcing one global embedding to absorb all pose variation. That maps well to this workspace's multiview and orientation-metadata setup.

## Key Takeaways

- Pose and viewpoint mismatch are major retrieval errors in animal re-identification.
- Constraining retrieval by viewpoint can help even before more complex local matching.
- A multiview stack should separate complementary viewpoints instead of collapsing them into one unstructured representation.
- Pooling strategy matters because bad viewpoint mixtures can dilute strong same-view signals.

## Evidence Or Claims Worth Testing

- Lynx should test side-conditioned retrieval instead of only raw-vs-crop preprocessing.
- SeaTurtle should test profile-specific or part-specific view banks when orientation metadata is present.
- If viewpoint labels are noisy, average pooling across a small set of curated views is a safer first pass than max pooling across many views.

## Connections

- Related experiments: `experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/`, `experiments/10-species-specialized/001-salamander-orientation-canonicalization/`
- Related working-knowledge entries: `docs/concepts/working-knowledge.md` Salamander and Lynx entries

## Action For This Workspace

- Default to adopt / test / ignore: `test`
- Concrete follow-up: for species with orientation metadata, try viewpoint-conditioned retrieval or small curated viewpoint multiviews before larger backbone changes.

## Confidence And Limits

- Confidence: `medium`
- Main limitation: the paper is on cattle, so the exact gains will not transfer directly to Lynx or SeaTurtle.

## Raw Notes

- The useful transplant here is the retrieval constraint idea, not the exact architecture.
- This supports treating multiview as structured viewpoint management rather than as generic augmentation.
