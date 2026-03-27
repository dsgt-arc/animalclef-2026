# Design: Parameterized Turtle Head Mesh

## Motivation

The ellipsoid doesn't capture turtle head anatomy — the beak is the most
distinctive feature and has no analog on an ellipsoid. MagicPony can't learn
the shape from tight crops. We need something in between: a **hand-designed
base mesh** with turtle-specific topology that can be **deformed by a small
number of learned parameters**.

## Concept

```
Fixed topology turtle head mesh (template)
  + ~15 learned deformation parameters
  + UV unwrap centered on scute-bearing surfaces
  = per-image mesh that looks like THAT turtle's head
```

This is like a 3D Morphable Model (3DMM) for faces, but:
- Much simpler (15 params vs 200 PCA components)
- Hand-designed topology (not learned from scans)
- Deformation is anatomically constrained (beak can extend, head can widen,
  but the mesh can't turn inside out)

## Template Mesh: Programmatic Turtle Head

Build the mesh procedurally in Python (no Blender needed). Compose from
geometric primitives:

```
        ┌──── beak (cone/wedge)
        │
    ┌───▼───┐
    │       │ ← cranium (flattened sphere)
    │   O   │ ← eye sockets (indentations)
    │       │
    └───┬───┘
        │
        └──── neck (cylinder, tapers)
```

### Mesh regions and their UV allocation

| Region | Shape | % of UV area | Why |
|--------|-------|-------------|-----|
| Beak/nose | Cone/wedge | 25% | Most distinctive scutes, always visible |
| Left cheek | Curved surface | 20% | Side-view scutes |
| Right cheek | Curved surface | 20% | Side-view scutes |
| Crown/top | Flattened dome | 20% | Top-view scutes |
| Chin/throat | Curved underside | 10% | Rarely photographed |
| Neck | Cylinder | 5% | Usually occluded |

**Key**: the beak and cheeks get 65% of UV space because that's where
the identifying scute patterns are AND where the cameras point.

### Programmatic construction (~100 lines)

```python
def create_turtle_head(
    # Cranium
    head_width=1.0,      # lateral extent
    head_height=0.7,     # dorsal-ventral
    head_length=1.2,     # anterior-posterior

    # Beak
    beak_length=0.6,     # how far the beak protrudes
    beak_width=0.4,      # width at base
    beak_angle=15.0,     # downward angle (degrees)
    beak_hook=0.1,       # curvature of the hook

    # Eyes (for topology, not geometry detail)
    eye_spacing=0.6,     # distance between eyes
    eye_height=0.1,      # vertical position on head

    # Overall
    neck_width=0.6,      # where head meets neck
    top_flatness=0.3,    # how flat the top of the head is (0=sphere, 1=flat)
):
    """Build a turtle head mesh from anatomical parameters."""
    ...
```

The mesh is built by:
1. Create a UV sphere for the cranium, flatten top
2. Extrude front vertices to form the beak cone
3. Apply hook curvature to beak tip
4. Indent eye socket regions
5. Taper back vertices for neck transition
6. Assign UV coordinates: unwrap with scute regions centered

### Deformation parameters (what the policy predicts)

| Parameter | Range | What it controls |
|-----------|-------|-----------------|
| `head_width` | 0.8–1.2 | Overall head width |
| `head_height` | 0.5–0.9 | Dorsal-ventral height |
| `head_length` | 1.0–1.5 | Anterior-posterior length |
| `beak_length` | 0.3–0.9 | Beak protrusion |
| `beak_width` | 0.3–0.6 | Beak width at base |
| `beak_angle` | 5–30 | Downward angle of beak |
| `beak_hook` | 0.0–0.3 | Hook curvature |
| `top_flatness` | 0.1–0.5 | How flat the crown is |
| `mouth_open` | 0.0–0.3 | Jaw separation |
| `head_tilt` | -15–15 | Pitch (looking up/down) |
| `head_turn` | -10–10 | Yaw within the pose bin |

~11 parameters. The policy MLP predicts these from DINO features:

```
DINO features (256-dim) → MLP (2 layers, 128 hidden) → 11 params (tanh scaled to ranges)
```

### How deformation works

Each mesh vertex has a **Jacobian** with respect to the parameters, computed
analytically from the construction function. Small parameter changes produce
smooth, predictable vertex displacements.

Alternatively (simpler): just rebuild the mesh from scratch for each parameter
vector. With ~2K vertices this is <1ms and fully differentiable via PyTorch
autograd on the construction function.

## UV Unwrap: Scute-Centered

Instead of cylindrical projection (which wastes UV space on the back and
tears at the seam), use a custom unwrap:

```
UV Layout:
┌────────────────────────────────┐
│          crown/top             │
│     ┌──────────────────┐      │
│     │                  │      │
│ left│    beak/nose     │right │
│cheek│    (centered)    │cheek │
│     │                  │      │
│     └──────────────────┘      │
│          chin/throat          │
└────────────────────────────────┘
```

The beak is at the center of UV space. Left/right cheeks flank it.
Crown is above, chin below. This means:
- Front views project to the center of the UV map
- Left views project to the left half
- Right views project to the right half
- No seam tearing in the most-photographed region

## Integration with Pose Pipeline

The full pipeline becomes:

```
Image → DINO features
  ├→ Pose MLP → (azimuth, elevation, roll) + hypothesis selection
  └→ Shape MLP → 11 deformation parameters → turtle head mesh
                                                    │
                                              ┌─────▼─────┐
                                              │ UV unwrap  │
                                              │ (fixed     │
                                              │  topology) │
                                              └─────┬──────┘
                                                    │
                              project image pixels onto mesh
                                                    │
                                              ┌─────▼──────┐
                                              │ UV texture  │
                                              │ (scute map) │
                                              └─────┬──────┘
                                                    │
                                              match / cluster
```

The shape parameters are per-image but can be averaged per-identity
(same as MagicPony's shape averaging, but with 11 numbers instead of
a full SDF).

## Training

**Phase 1: Pose only (fixed default mesh)**
- Freeze shape params at defaults
- Train pose MLP with orientation labels + texture consistency
- Validates that projection works before adding shape complexity

**Phase 2: Joint pose + shape**
- Unfreeze shape MLP
- Texture consistency loss now also refines shape
- Same identity from different views should produce consistent UV textures
  — if the head shape is wrong, the textures won't align

**Shape regularization**:
- L2 penalty on parameter deviation from defaults (keep shapes near the mean)
- Smoothness: similar DINO features → similar shapes

## Why this is better than the alternatives

| Approach | Shape quality | Pose quality | Complexity |
|----------|-------------|-------------|------------|
| MagicPony (full) | Bad (tight crops) | Decent | Very high |
| Fixed ellipsoid | Wrong (no beak) | Decent | Low |
| **Parameterized mesh** | **Good (anatomical)** | **Decent** | **Medium** |
| Fixed 3D scan | Best (if available) | Decent | Low but rigid |

The parameterized mesh gives us anatomically correct shape with
per-individual adaptation, without needing to learn shape from scratch
or find a 3D scan.

## Implementation

| File | Lines | Description |
|------|-------|-------------|
| `mesh.py` | ~150 | Parameterized turtle head construction + UV unwrap |
| `pose.py` | ~200 | Pose MLP (reuse from MagicPony) |
| `shape.py` | ~60 | Shape MLP: DINO features → 11 params |
| `project.py` | ~150 | Rasterize + project + UV texture |
| `train.py` | ~250 | Two-phase training |
| `match.py` | ~100 | UV texture matching |

## Next steps

1. **Build `create_turtle_head()`** and visualize the default mesh
2. **Define the UV unwrap** — verify scute regions get most UV area
3. **Manual projection test v2** — project images onto the turtle mesh
   instead of the ellipsoid. Are scutes better resolved?
4. If yes → build the full pipeline
