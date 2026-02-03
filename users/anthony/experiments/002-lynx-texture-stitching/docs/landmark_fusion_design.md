# Landmark-Based Texture Fusion

## Problem

Given N images of the same lynx, each with:
- Fauna 3D prediction (pose, UV texture)
- 20 pose keypoints from CzechLynx metadata
- Pairwise feature matches via LightGlue

Produce a geometrically consistent composite texture by fusing observations with
proper uncertainty handling.

## State Space

```
x = [θ, δ, T]

where:
  θ ∈ ℝ^(N×6)  — per-image pose (axis-angle + translation)
  δ ∈ ℝ^(K×2)  — UV deformation field (K control points)
  T ∈ ℝ^(H×W×3) — texture RGB
```

## Observation Models

### 1. Fauna 3D Prediction

Fauna provides noisy pose and texture observations:

```
z_fauna = [θ̂_i, T̂_i]

θ̂_i ~ N(θ_i, Σ_fauna)
T̂_i(u,v) ~ N(T(warp(u,v; δ)), σ²_fauna(u,v))
```

where `σ²_fauna` comes from Fauna's confidence map.

### 2. Pose Keypoints

CzechLynx provides 20 2D keypoints with known 3D locations on canonical mesh:

```
p_k^(2D) = π(R(θ_i) · P_k^(3D) + t(θ_i)) + ε_k

where:
  P_k^(3D) — canonical 3D location of keypoint k
  π(·)     — camera projection
  ε_k      ~ N(0, σ²_kpt)
```

The observation model is:

```
z_kpts = H_kpts(θ_i) + ε

H_kpts(θ) = [π(R(θ)P_1 + t(θ)), ..., π(R(θ)P_20 + t(θ))]^T
```

### 3. LightGlue Matches

Feature matches between images i and j constrain relative pose:

```
For match (p_i, p_j) with confidence c:

  p_j ≈ π(T_{j←i} · π⁻¹(p_i, d_i))

where:
  T_{j←i} = T_j · T_i⁻¹  — relative transformation
  d_i     — depth at p_i from Fauna
```

Reprojection error:

```
e_match = ||p_j - π(T_{j←i} · π⁻¹(p_i, d_i))||²

weighted by match confidence c
```

## Fusion Algorithm

### Extended Kalman Filter

**Predict** (identity for static scene):
```
x̂⁻ = x̂⁺
P⁻ = P⁺ + Q
```

**Update** for each observation z with model h(x):
```
y = z - h(x̂⁻)                    # innovation
H = ∂h/∂x |_{x̂⁻}                 # Jacobian
S = H P⁻ Hᵀ + R                  # innovation covariance
K = P⁻ Hᵀ S⁻¹                    # Kalman gain
x̂⁺ = x̂⁻ + K y                   # state update
P⁺ = (I - KH) P⁻                 # covariance update
```

### Texture Update (Per-Pixel Bayesian)

For each visible pixel, fuse new observation with running estimate:

```
Given:
  μ, σ²     — current texture estimate
  z, r²     — new observation and noise variance

Update:
  K = σ² / (σ² + r²)
  μ' = μ + K(z - μ)
  σ'² = (1 - K) σ²
```

This is equivalent to Kalman update with H=I.

## Non-Rigid Deformation

### Thin-Plate Spline (TPS)

Deformation field parameterized by K control points with displacements δ:

```
warp(u, v; δ) = [u, v]ᵀ + Σ_k  w_k · φ(||[u,v] - c_k||)

where:
  c_k     — control point location
  w_k     — weight (solved from δ)
  φ(r)    = r² log(r)  — TPS radial basis
```

Solve for weights:
```
[K + λI] w = δ

K_ij = φ(||c_i - c_j||)
```

### Deformation Estimation

Minimize reprojection error over all keypoint observations:

```
δ* = argmin_δ  Σ_i Σ_k ||p_k^(i) - π(R_i · P_k(warp(·; δ)) + t_i)||²
```

## Pipeline

```
INITIALIZE:
  T_mean ← 0,  T_var ← ∞
  θ ← [],  P_θ ← []
  δ ← 0

FOR each image i:
  # 1. Initialize pose from Fauna
  θ_i ← fauna_pose(i)
  P_θ_i ← Σ_fauna

  # 2. Refine pose with keypoints (EKF update)
  FOR each visible keypoint k:
    z ← observed_2d_location(k)
    h ← project(canonical_3d(k), θ_i)
    θ_i, P_θ_i ← kalman_update(θ_i, P_θ_i, z, h, σ²_kpt)

  # 3. Refine pose with LightGlue matches (EKF update)
  FOR each previous image j:
    matches ← lightglue(image_i, image_j)
    FOR each match (p_i, p_j, conf) with conf > threshold:
      z ← p_j
      h ← reproject(p_i, depth_i, θ_i, θ_j)
      θ_i, P_θ_i ← kalman_update(θ_i, P_θ_i, z, h, 1/conf)

  # 4. Update texture (per-pixel Bayesian)
  uv_warped ← warp(uv_grid, δ)
  texture_obs ← sample(fauna_texture(i), uv_warped)
  visibility ← fauna_visibility(i)
  noise_var ← quality_uncertainty(texture_obs, visibility)

  FOR each pixel (u,v) where visibility > 0:
    T_mean[u,v], T_var[u,v] ← bayesian_update(
      T_mean[u,v], T_var[u,v],
      texture_obs[u,v], noise_var[u,v]
    )

  # 5. Update deformation field (batch optimization)
  IF i % batch_size == 0:
    δ ← optimize_tps(all_keypoints, all_poses, δ)

RETURN T_mean, T_var, θ, δ
```

## Noise Models

| Observation | Noise Variance |
|-------------|----------------|
| Fauna pose | Σ_fauna ≈ diag(0.1², 0.1², 0.1², 0.05², 0.05², 0.05²) |
| Fauna texture | σ²_fauna(u,v) = 1 / (confidence(u,v) + ε) |
| Keypoints | σ²_kpt ≈ 10² pixels |
| LightGlue | σ²_match = 1 / (match_confidence + ε) |

## Comparison to Current Pipeline

| Aspect | Current | Landmark Fusion |
|--------|---------|-----------------|
| Alignment | Trust Fauna | Keypoints + matches |
| Pose | Fixed | EKF refined |
| Deformation | None | TPS non-rigid |
| Blending | Weighted average | Bayesian fusion |
| Uncertainty | Heuristic quality | Propagated variance |

## References

- Thin-Plate Splines: Bookstein, "Principal Warps" (1989)
- EKF for Vision: Davison, "Real-Time SLAM" (2003)
- LightGlue: Lindenberger et al. (2023)
