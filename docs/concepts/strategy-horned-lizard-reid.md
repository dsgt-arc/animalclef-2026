# Concept: Horned Lizard Re-ID Strategy — Scale Lattice Unwrapping + Triangle Matching

**Status**: developing
**Created**: 2026-02-17
**Updated**: 2026-02-17

## Idea

Texas horned lizards (*Phrynosoma cornutum*) are the **pure discovery** species
— no training data, no gallery, just 274 test images to cluster. The belly
shows a regular lattice of scales with distinctive dark spots. Two
complementary approaches:

1. **Scale lattice unwrapping**: The belly scales form a semi-regular grid.
   Detect the lattice structure, unwrap to a canonical grid, then compare spot
   patterns in grid-normalized space.
2. **Spot detection + triangle matching**: Detect the dark spots/dots, compute
   their relative geometry, and match individuals via the Groth triangle
   matching algorithm (originally from astronomy, adapted for whale sharks).

Both approaches exploit the fact that the belly pattern is a **near-planar
surface** (belly shots looking straight up/down), making 2D methods sufficient
without full 3D reconstruction.

```
Image → Belly Detection → Scale Lattice Detection → Grid Unwrap
     → Spot Detection → Triangle Formation → Groth Matching → Clustering
```

## Motivation

### Why this is tractable despite zero training data

- **Only 274 images** — small enough for O(n^2) pairwise comparison
- **Belly shots** are the dominant view — nearly planar, minimal pose variation
- Horned lizard belly scales form a **regular lattice** — like a natural
  coordinate grid
- Dark spots on light belly are **high-contrast** — easy to detect
- The triangle matching algorithm is **unsupervised** — no training needed

### The scale lattice insight

The belly scales of horned lizards tile in a semi-regular hexagonal/rectangular
pattern. This lattice provides:
- A natural **coordinate system** (row, column in scale-space)
- **Built-in scale normalization** (count scales between landmarks)
- **Deformation resilience** (local lattice structure is preserved even if the
  belly bulges or folds)
- **Age signal**: Younger lizards have fewer, larger scales; older lizards have
  more, smaller ones. The scale count itself may help cluster by age cohort.

### The Groth triangle algorithm

Originally developed for matching star fields in astronomy
([Groth 1986](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/j.1365-2664.2005.01117.x)),
adapted for whale shark spot identification:

1. Extract (x, y) coordinates of spots/dots
2. Form all possible 3-point triangles
3. Index triangles by **shape** (side ratios), not absolute position
   - Invariant to translation, rotation, and scale
4. Compare triangle sets between two images
5. **Voting**: Each matching triangle pair votes for point correspondences
6. High vote count → same individual

This was proven on whale sharks with 90%+ accuracy. Horned lizard belly spots
are arguably easier (more planar, higher contrast, more regular spacing).

## Method

### Approach A: Scale Lattice Unwrapping

**Goal**: Detect the scale grid, establish a canonical grid coordinate system,
then compare textures in grid-normalized space.

#### Step 1: Belly Region Detection
- Detect the lizard belly bounding box (or segment foreground)
- For belly-up images, the entire image may be the belly

#### Step 2: Scale Lattice Detection
- **Edge detection**: Canny or structured edge detector to find scale
  boundaries
- **Line/grid detection**: Hough transform or learned lattice detector
- **Lattice fitting**: Fit a deformable 2D grid to detected scale edges
  - Could use a deformable mesh (spring model) or template matching
  - The lattice may be hexagonal (most lizard scales) or roughly rectangular

#### Step 3: Grid Normalization
- Warp the image so that scale boundaries align with a regular grid
- Each cell in the grid corresponds to one scale
- Result: a canonical **scale-space texture** (N×M grid of scale colors/
  patterns)

#### Step 4: Pattern Comparison
- Compare canonical scale textures between images
- Simple: per-cell color histogram correlation
- Advanced: SuperPoint on the unwrapped grid texture
- Each scale acts like a "pixel" in a low-resolution identity image

### Approach B: Spot Detection + Triangle Matching

**Goal**: Detect belly spots, match them geometrically across images.

#### Step 1: Spot Detection
- **Blob detection**: Laplacian of Gaussian (LoG), Difference of Gaussians
  (DoG), or trained detector
- **Color thresholding**: Dark spots on light belly → threshold in grayscale
  or HSV
- **Output**: List of (x, y, radius) for each detected spot

#### Step 2: Triangle Formation (Groth Algorithm)
- Form all 3-point combinations (or limit to nearest-neighbor triples for
  efficiency)
- For each triangle, compute shape descriptor:
  - Ratio of shortest to longest side
  - Ratio of medium to longest side
  - (These two ratios fully characterize triangle shape up to similarity)
- Filter out degenerate triangles (very elongated, side ratio > 10)

#### Step 3: Triangle Matching
- For each pair of images, find matching triangle shapes
- Each matching triangle pair votes for 3 point correspondences
- Accumulate votes in a correspondence matrix
- Threshold: require ≥K correspondences to declare a match

#### Step 4: Pairwise Scoring
- Score = number of voted correspondences (or fraction of spots matched)
- Build 274×274 pairwise similarity matrix
- Account for partial visibility (score relative to minimum spot count)

#### Step 5: Clustering
- Feed pairwise similarity matrix to HDBSCAN
- `allow_single_cluster=True` for potential single-group detection
- Tune `min_cluster_size` and `min_samples` on synthetic data or by visual
  inspection of dendrogram

### Hybrid: Lattice + Triangles

The two approaches are complementary:
- **Lattice unwrapping** normalizes geometry → enables texture-based matching
- **Triangle matching** works without geometric normalization → handles cases
  where lattice detection fails
- **Combined score**: weighted average of lattice-texture similarity and
  triangle-vote count

## Dataset Characteristics

| Property | Value |
|----------|-------|
| Train images | 0 |
| Test images | 274 |
| Identities | Unknown (pure discovery) |
| Orientations | Unknown (no metadata) |
| Image resolution | 607×809+ (full-resolution field photos) |
| Expected view | Mostly ventral (belly-up) |

### What we know about the images

- File sizes 309KB–1.9MB — full-resolution, unprocessed field photos
- Likely citizen science or research field photos
- No standardized protocol — expect variable framing, lighting, background
- Some images may show dorsal (top) view, not belly — need to handle both

## Implementation Sketch

```python
import cv2
import numpy as np
from scipy.spatial import Delaunay

def detect_spots(image, mask=None):
    """Detect dark spots on belly using LoG blob detection."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        gray = gray * (mask / 255)

    # LoG blob detection for dark spots
    blobs = cv2.SimpleBlobDetector_create(params)
    keypoints = blobs.detect(255 - gray)  # invert for dark blobs

    return [(kp.pt[0], kp.pt[1], kp.size) for kp in keypoints]


def triangle_descriptors(spots, max_ratio=10.0):
    """Compute shape descriptors for all spot triangles."""
    from itertools import combinations
    triangles = []
    for i, j, k in combinations(range(len(spots)), 3):
        sides = sorted([
            np.linalg.norm(np.array(spots[i][:2]) - np.array(spots[j][:2])),
            np.linalg.norm(np.array(spots[j][:2]) - np.array(spots[k][:2])),
            np.linalg.norm(np.array(spots[i][:2]) - np.array(spots[k][:2])),
        ])
        if sides[2] == 0:
            continue
        r1 = sides[0] / sides[2]  # short/long ratio
        r2 = sides[1] / sides[2]  # medium/long ratio
        if 1.0 / r1 > max_ratio:
            continue  # skip degenerate triangles
        triangles.append((r1, r2, (i, j, k)))
    return triangles


def match_triangles(tri_a, tri_b, tolerance=0.05):
    """Match triangles by shape and accumulate correspondence votes."""
    votes = {}  # (idx_a, idx_b) -> count
    for r1a, r2a, (i, j, k) in tri_a:
        for r1b, r2b, (p, q, r) in tri_b:
            if abs(r1a - r1b) < tolerance and abs(r2a - r2b) < tolerance:
                # This triangle pair votes for 3 correspondences
                for pair in [(i, p), (j, q), (k, r)]:
                    votes[pair] = votes.get(pair, 0) + 1
    return votes
```

**Note**: The combinatorial complexity of all-pairs triangles is O(n^3) per
image. For belly photos with ~20-50 spots this is manageable (~20K-125K
triangles per image). For denser patterns, use Delaunay triangulation to limit
to local triangles (O(n) triangles instead of O(n^3)).

## Open Questions

- What fraction of the 274 images are belly-up vs other views?
- How many distinct spots per belly are typical? (Need to check actual images)
- Is the scale lattice regular enough for automated grid detection, or is it
  too irregular/noisy?
- Can we distinguish age from scale count, and if so, should age cohorts
  inform clustering priors?
- How many individuals are in the 274 images? (Affects expected cluster count
  for HDBSCAN)
- Are there temporal clusters (photos from same field session likely same
  individuals)?
- How robust is the Groth algorithm to partially visible bellies (some spots
  occluded)?

## Testable Hypotheses

1. **Triangle matching works on horned lizards**: The Groth algorithm applied
   to belly spot coordinates will produce pairwise scores that correctly
   separate same-individual from different-individual image pairs

2. **Scale lattice improves over raw matching**: Unwrapping the belly to a
   canonical grid before feature matching will improve ARI over matching on raw
   images

3. **Belly spots are individually unique**: No two individuals in the test set
   share an identical belly spot pattern (the pattern is a fingerprint)

4. **Partial visibility is manageable**: Triangle matching will tolerate up to
   40% spot occlusion (only need 3 matching spots to form a triangle)

5. **Scale count correlates with age/size**: Older/larger lizards will have
   measurably more scales per unit area, which may help constrain which
   individuals could plausibly be the same

6. **274 images contains ~30-80 individuals**: Based on typical mark-recapture
   studies, expect moderate recapture rate

## Connections

- **Related to**:
  - [AnimalCLEF 2026 clustering task](animalclef2026-clustering-task.md)
  - [Canonical representations](canonical-representations-for-animal-reid.md)
  - [Local feature matching for wildlife](local-feature-matching-for-wildlife.md)
  - [Strategy: Salamander re-ID](strategy-salamander-reid.md) (similar spot
    pattern matching)
  - [Strategy: Sea turtle re-ID](strategy-sea-turtle-reid.md) (similar scale-
    based features)
- **Based on**:
  - [Groth triangle matching for whale sharks](https://besjournals.onlinelibrary.wiley.com/doi/full/10.1111/j.1365-2664.2005.01117.x) (Arzoumanian et al. 2005)
  - [Spot the match — information-theoretic photo-ID](https://frontiersinzoology.biomedcentral.com/articles/10.1186/1742-9994-4-2) (Speed et al. 2007)
  - [Species-agnostic patterned animal re-ID](https://link.springer.com/article/10.1007/s11263-024-02071-1)
  - [Improved triangular star pattern recognition](https://www.sciencedirect.com/science/article/pii/S1319157818310954)
    (J. King Saud Univ. — the foundational triangle algorithm adapted for
    low-density point fields)
- **Could lead to**: General-purpose spot-pattern matching module reusable
  across species, scale lattice detection library

## Notes

### Why Groth works well here

The original Groth algorithm was designed for matching star catalogs where:
- Points are sparse (tens to hundreds)
- Position measurement has noise
- Only a subset of points may be visible in both images
- No color/texture — pure geometry

Horned lizard belly spots share all these properties. The key difference is
that belly spots can move slightly due to breathing/posture, but the tolerance
parameter handles this.

### Efficiency considerations

For 274 images with all-pairs comparison:
- 274 × 273 / 2 = 37,401 pairs to compare
- At ~20-50 spots per image, triangle matching per pair takes ~0.1-1s
- Total: ~1-10 hours on CPU, or minutes on GPU with batched comparison
- Very feasible without any GPU requirement

### Fallback: pure global descriptor

If spot detection proves unreliable (bad image quality, non-belly views):
- MegaDescriptor-L-384 features → pairwise cosine similarity → HDBSCAN
- This is the experiment 004 WildFusion fallback
- Expected to work reasonably but miss the fine-grained spot-pattern signal

### Connection to scale aging

The observation that scale count could indicate age is a bonus signal:
- If two images show similar scale density, they're more likely the same
  individual (or at least same age cohort)
- This could be used as a soft prior in HDBSCAN (reduce distance for
  similar-age pairs)
- Not a primary matching signal, but could break ties
