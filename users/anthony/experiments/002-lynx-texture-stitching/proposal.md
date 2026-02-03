# Lynx 3D Texture Stitching Experiment

## Hypothesis

Using Fauna's 3D reconstruction to extract UV textures from multiple images of the same lynx individual, then blending these into a composite texture atlas, will produce a more complete and consistent representation of the individual's pelage pattern than any single image alone. This composite texture can improve re-identification accuracy by providing a viewpoint-invariant representation.

## Motivation

- Camera trap images capture lynxes from varying angles and lighting conditions
- Single images often show only partial views of distinguishing pattern features
- Fauna's consistent mesh topology enables direct UV-space comparison across images
- Composite textures aggregate information from multiple observations

## Methods

### Phase 1: Single-Image Fauna Inference

1. **Data Preparation**
   - Load CzechLynx dataset via `wildlife_datasets.CzechLynx`
   - Resize images to 256x256 (Fauna's expected input)
   - Generate foreground masks using SAM3 or existing masks
   - Output: `*_rgb.png`, `*_mask.png` per Fauna conventions

2. **Fauna Inference**
   - Load pretrained Fauna checkpoint (quadruped model)
   - For each image: predict mesh, pose, articulation, texture
   - Save: OBJ mesh, pose parameters, rendered validation images

3. **UV Texture Extraction**
   - Use Fauna's `render_uv()` to rasterize mesh in UV space
   - Sample original image colors at visible mesh vertices
   - Output: Per-image UV texture atlas (512x512)

### Phase 2: Multi-View Texture Stitching

1. **Visibility Computation**
   - Rasterize posed mesh with nvdiffrast to get face IDs
   - Map face visibility to UV pixel coverage
   - Track which UV regions are observed from each view

2. **Quality Weighting**
   - Sharpness: Laplacian variance of texture patch
   - View angle: normal · view_direction (prefer frontal views)
   - Boundary distance: distance from mask edge (avoid occlusion boundaries)

3. **Blending**
   - Weighted average baseline (per-pixel)
   - Fallback: Fauna's texture MLP for unobserved regions
   - Optional: Poisson blending for seamless transitions

## Success Criteria

### Phase 1
- Mesh IoU > 0.85 (predicted vs GT mask)
- Texture PSNR > 25 dB (re-rendered vs input image)
- Visual inspection: reasonable quadruped reconstruction for lynx

### Phase 2
- UV coverage > 80% (fraction of UV pixels with valid observations)
- Blend consistency std < 0.1 (per-pixel std across blended views)
- Re-render quality: novel view PSNR > 20 dB

## Data

- **Dataset**: CzechLynx (219 individuals, ~37k images)
- **Test set**: 3 individuals with 10+ images each for validation
- **Pilot**: 5-10 images for initial debugging

## Dependencies

- Fauna (vendor/3DAnimals)
- nvdiffrast (CUDA differentiable rendering)
- pytorch3d (mesh operations)
- wildlife-datasets (CzechLynx loader)

## Timeline

- Phase 1: Validate single-image reconstruction
- Phase 2: Implement multi-view stitching
- Phase 3: Evaluate re-ID impact
