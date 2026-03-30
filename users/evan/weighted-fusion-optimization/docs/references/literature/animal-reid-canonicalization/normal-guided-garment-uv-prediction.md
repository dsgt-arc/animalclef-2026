# Reference: Normal-guided Garment UV Prediction for Human Re-texturing

**Source**: https://arxiv.org/abs/2303.06504
**Date Captured**: 2026-03-13
**Type**: paper
**Why It Matters Here**: This is the methodological precursor for geometry-aware, self-supervised UV unwrapping. It is not an animal re-identification paper, but it explains the core idea that later animal work builds on.

## Summary

This paper proposes geometry-aware UV prediction for deformable garments without requiring ground-truth UV maps. The core idea is to preserve approximate surface isometry by using predicted surface normals to guide mapping from image space into a canonical UV space. For this repo, the relevance is architectural rather than benchmark-specific: it shows a plausible way to canonicalize highly deformable patterned surfaces without 3D reconstruction.

## Key Takeaways

- Geometry-aware UV mapping can be learned without ground-truth UV annotations.
- Surface normals are used as the main cue for preserving local geometric consistency during unwrapping.
- The method is substantially heavier than simple orientation normalization and implies a new model component, not just a preprocessing flag.

## Evidence Or Claims Worth Testing

- If coarse Salamander orientation normalization helps, a later texture-unwrapping branch could be justified.
- A fully canonical texture view may reduce pose deformation more than label rotation alone on heavily bent or curved salamanders.

## Connections

- Related experiments: [experiments/10-species-specialized/001-salamander-orientation-canonicalization](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/10-species-specialized/001-salamander-orientation-canonicalization)
- Related working-knowledge entries: [docs/concepts/working-knowledge.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/docs/concepts/working-knowledge.md)

## Action For This Workspace

- Default to adopt / test / ignore: test later.
- Concrete follow-up: treat this as design inspiration for a future UV-unwrapping branch only after the lightweight SAL-13 orientation experiment is run.

## Confidence And Limits

- Confidence: medium
- Main limitation: human garment re-texturing is not the same task as open-set animal clustering, so this is only a methodological prior.

## Raw Notes

- The abstract says the method estimates a geometry-aware UV map, aims to preserve isometry, uses predicted surface normals, and works in a self-supervised setting without UV labels.
