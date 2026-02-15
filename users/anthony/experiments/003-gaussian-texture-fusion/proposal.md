# Proposal: Gaussian Texture Fusion on Fauna Meshes

**Status**: proposed
**Created**: 2026-02-15
**Author**: anthony

## Hypothesis

Placing 3D Gaussians at Fauna mesh vertices, accumulating high-resolution pixel
colors weighted by viewing angle, and rendering with PyTorch3D's point cloud
renderer will produce sharper, more complete texture representations than the
UV-grid scatter approach in experiment 002 — without requiring full 3DGS
optimization.

## Background

Experiment 002 showed that Fauna gives good geometry but blobby MLP textures.
The hybrid UV mode projects real pixels into a 512x512 cylindrical UV grid, but:

- Input images are downscaled to 256x256 for Fauna — texture detail is lost
  before projection even starts
- UV binning causes discretization artifacts (multiple screen pixels scatter to
  the same UV bin and get averaged)
- Multi-view fusion is naive (mean/median blending in UV space)
- Background contamination leaks in without segmentation masks

The [decoupled pipelines concept](../../../docs/concepts/decoupled-geometry-texture-pipelines.md)
proposed separating geometry (Fauna at 256x256) from texture (high-res pixels).
This experiment implements the simplest version of that idea.

### Key insight

This is NOT full 3DGS. Positions are fixed (from Fauna's mesh), shapes are fixed
(oriented along surface normals). We only accumulate color observations. This
makes it:

- **No optimization** — just weighted averaging per vertex
- **No SH fitting** — store mean RGB + confidence per vertex
- **Native rendering** — PyTorch3D's `PointsRenderer` / Pulsar handles splatting

## Method

### Approach

**Pipeline A (geometry)**: Image → resize 256x256 → Fauna → mesh + pose + MVP
(reuse experiment 002 outputs)

**Pipeline B (texture)**: Original high-res image → rasterize mesh at full
resolution → per-vertex color from source pixels → accumulate across views with
angular weighting → render via PyTorch3D ellipsoid splatting

### Setup

| Component | Details |
|-----------|---------|
| Data | CzechLynx, same individuals as 002 (lynx_006 pilot) |
| Compute | 1x GPU (RTX 6000), ~minutes per individual |
| Dependencies | Fauna (geometry only), PyTorch3D (rendering), nvdiffrast (rasterization) |
| Code | Small — vertex color accumulation + PyTorch3D render wrapper |

### Pipeline

```
PHASE 1: Per-Image (GPU, re-runs Fauna for mesh + MVP)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Original Image (e.g. 1920x1080)                               │
│       │                                                         │
│       ├──── resize 256x256 ──── Fauna ──── mesh + MVP + normals │
│       │                           │        (geometry only)       │
│       │                           ▼                              │
│       │                    nvdiffrast.rasterize(                  │
│       │                      mesh, MVP,                          │
│       │                      resolution=ORIGINAL   ◄── key diff  │
│       │                    )                                     │
│       │                           │                              │
│       │                    per-pixel: face_id, barycentrics,     │
│       │                              vertex_ids, surface_normal  │
│       │                           │                              │
│       └── sample colors ──────────┤                              │
│           at visible pixels       │                              │
│                                   ▼                              │
│                     per-vertex accumulation:                     │
│                       color  += pixel_rgb * weight               │
│                       weight += dot(normal, view_dir)            │
│                                                                  │
│  Output: vertex_colors.npz per image — (V, 3) RGB + (V,) wt    │
└─────────────────────────────────────────────────────────────────┘

PHASE 2: Per-Individual Merge (CPU, no Fauna needed)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Load all vertex_colors.npz for individual                     │
│       │                                                         │
│       ▼                                                         │
│  Weighted merge across views:                                   │
│    final_rgb[v] = Σ(color_i[v] * w_i[v]) / Σ(w_i[v])          │
│    confidence[v] = Σ(w_i[v])                                    │
│       │                                                         │
│       ▼                                                         │
│  Colored point cloud: (V, 3) positions + (V, 3) RGB            │
│                      + (V,) confidence                          │
└─────────────────────────────────────────────────────────────────┘

PHASE 3: Render (GPU, PyTorch3D)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  pytorch3d.PointsRenderer(                                      │
│    points  = mesh.v_pos,     # from any Fauna output            │
│    colors  = merged_rgb,     # from phase 2                     │
│    radii   = edge_lengths,   # adapt to local vertex density    │
│    normals = vertex_normals, # orient ellipsoids along surface  │
│  )                                                              │
│       │                                                         │
│       ▼                                                         │
│  Rendered views at arbitrary angles for re-ID evaluation        │
└─────────────────────────────────────────────────────────────────┘
```

Note: 002 does not serialize the MVP matrix, so phase 1 must re-run Fauna
(~1 sec/image) to get the live mesh + camera. Fauna only needs 256x256 for
geometry — the rasterization step uses the original resolution.

### Procedure

1. **Run Fauna inference** at 256x256 to get mesh, MVP, surface normals
2. **Load original high-res image** (not the 256x256 prepared version)
3. **Rasterize mesh at original resolution** using nvdiffrast with the Fauna MVP
   - Get per-pixel face IDs and barycentric coordinates
   - Interpolate to get per-pixel vertex weights
4. **Sample source image** at visible pixels, assign colors to vertices
   - Weight by `max(0, dot(surface_normal, view_direction))` (Lambert cosine)
   - Optionally weight by distance from silhouette boundary
5. **Accumulate per-vertex Gaussian** across all views of an individual:
   - Running weighted mean RGB
   - Running confidence (sum of weights)
   - Viewing angle distribution (for coverage analysis)
6. **Render** with PyTorch3D `PointsRenderer`:
   - Vertex positions from Fauna mesh
   - Vertex colors from accumulated Gaussians
   - Ellipsoid radii from mesh edge lengths (adapt to local density)
   - Render from arbitrary viewpoints for re-ID comparison

### Variables

- **Independent**: number of views, angular weighting scheme, vertex density
- **Dependent**: texture sharpness (Laplacian variance), re-ID mAP
- **Controlled**: same individuals/images as experiment 002

## Evaluation

### Metrics

| Metric | Description |
|--------|-------------|
| Laplacian variance | Sharpness of rendered texture vs 002 composites |
| Coverage % | Fraction of vertices with confident color estimates |
| Re-render PSNR | Held-out view reconstruction quality |
| Re-ID mAP | DISK + LightGlue on rendered views vs raw baseline |

### Baseline

- Experiment 002 hybrid UV composites (mean blend, sharpest blend)
- Raw camera trap images (no 3D processing)

### Success Criteria

- **Confirm if**: rendered textures are visibly sharper than 002 composites AND
  re-ID mAP improves over raw baseline
- **Reject if**: vertex-level color is too coarse (need denser sampling than mesh
  vertices provide) or PyTorch3D rendering introduces worse artifacts than UV grids

## Limitations

- Vertex density is fixed by Fauna's DMTet resolution (~5K-10K vertices) — may
  be too coarse for fine pelage detail
- No segmentation masking yet (same background contamination issue as 002 unless
  SAM3 masks are added)
- Single-species evaluation (lynx only)
- Assumes Fauna's pose estimation is accurate enough for high-res reprojection
  (small pose errors get amplified at higher resolution)

## Directory Structure

```
003-gaussian-texture-fusion/
├── proposal.md                      # this file
├── results.md                       # metrics + observations
├── logs/                            # slurm job output
│
├── src/
│   └── gaussian_fusion/
│       ├── __init__.py
│       ├── cli.py                   # typer CLI: extract, merge, render
│       ├── extract.py               # phase 1: per-image vertex color extraction
│       ├── merge.py                 # phase 2: per-individual weighted merge
│       └── render.py                # phase 3: PyTorch3D point cloud rendering
│
├── pyproject.toml                   # depends on fauna (002), pytorch3d, nvdiffrast
├── jobs/
│   ├── extract.sbatch               # GPU job: phase 1 over all images
│   └── render.sbatch                # GPU job: phase 3 multiview renders
│
├── tests/
│   ├── test_extract.py              # unit: vertex color from single image
│   ├── test_merge.py                # unit: weighted average across views
│   └── test_render.py               # unit: PyTorch3D point cloud render
│
└── artifacts/
    ├── vertex_colors/               # phase 1 output
    │   └── <individual>/
    │       ├── img_XXXXX.npz        # per-image: colors (V,3), weights (V,)
    │       └── img_YYYYY.npz
    ├── merged/                      # phase 2 output
    │   └── <individual>/
    │       └── merged.npz           # rgb (V,3), confidence (V,), positions (V,3)
    └── renders/                     # phase 3 output
        └── <individual>/
            ├── view_000.png         # rendered from canonical angles
            ├── view_045.png
            ├── ...
            └── comparison.png       # side-by-side with 002 composites
```

Data inputs (not stored here):
- Original high-res images: `~/scratch/animalclef-2026/data/czechlynx/`
- 002 prepared images: `../002-lynx-texture-stitching/artifacts/prepared/`
- Fauna checkpoint: `vendor/3DAnimals/results/fauna/pretrained_fauna/`

## Connections

- **Builds on**: experiment 002 (reuses Fauna inference code, same dataset)
- **Related concept**: [decoupled-geometry-texture-pipelines](../../../docs/concepts/decoupled-geometry-texture-pipelines.md)
- **Could combine with**: SAM3 masking (filter background before color accumulation)
