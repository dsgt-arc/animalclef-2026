# Experiment 006: Horned Lizard Scale Detection

## Goal

Build tooling to segment horned lizards from backgrounds (SAM3) and
automatically detect individual belly scales using classical CV methods
(blob detection, watershed, Canny contours). This provides the foundation
for scale-lattice-based re-ID of Texas horned lizards (274 test images,
pure discovery task).

## Approach

1. **SAM3 segmentation** — text-prompted instance segmentation to isolate
   the lizard from background
2. **Patch extraction** — crop belly region, split into overlapping patches
   for better scale visibility
3. **Scale detection** — three complementary methods (blob, watershed, Canny)
   plus ensemble with NMS
4. **Coordinate stitching** — map patch-local detections back to full-image
   coordinates with deduplication
5. **Visualization** — overlay detected scales on original images for
   quality assessment

## Success Criteria

- Detected scale centroids visually align with actual scale boundaries
- Ensemble method produces fewer false positives than individual methods
- Pipeline runs end-to-end on all 274 TexasHornedLizards images
