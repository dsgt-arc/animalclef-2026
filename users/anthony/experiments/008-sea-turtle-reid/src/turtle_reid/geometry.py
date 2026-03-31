"""Constrained turtle head SDF geometry for MagicPony.

Drop-in replacement for DMTetGeometry that uses an analytic SDF parameterized
by learnable anatomical values instead of a free-form CoordMLP (330K params).

v3 (full ellipsoid): 9 parameters, closed egg shape.
v4 (quarter dome): 4 parameters, open back/bottom — matches visible geometry.

The SDF uses inverse coordinate warps evaluated against a base shape,
with smooth half-space intersections to remove invisible regions (back/bottom).
All ops are differentiable PyTorch tensors.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ---- v3: Full ellipsoid (legacy, kept for checkpoint compat) ----

# Anatomical parameter definitions: (name, default, min, max)
PARAM_DEFS = [
    ("head_length", 1.00, 0.85, 1.15),
    ("head_width", 0.82, 0.68, 0.95),
    ("head_height", 0.62, 0.50, 0.75),
    ("beak_length", 0.18, 0.08, 0.30),
    ("beak_hook", 0.04, 0.01, 0.12),
    ("beak_width", 0.50, 0.35, 0.65),
    ("temporal_bulge", 0.05, 0.00, 0.15),
    ("top_flatness", 0.20, 0.05, 0.40),
]

PARAM_NAMES = [d[0] for d in PARAM_DEFS]
PARAM_DEFAULTS = torch.tensor([d[1] for d in PARAM_DEFS])
PARAM_MINS = torch.tensor([d[2] for d in PARAM_DEFS])
PARAM_MAXS = torch.tensor([d[3] for d in PARAM_DEFS])


# ---- v4: Quarter dome ----

DOME_PARAM_DEFS = [
    ("radius", 0.95, 0.70, 1.20),  # overall head size
    ("snout_length", 0.20, 0.05, 0.40),  # snout extrusion along +Z
    ("beak_hook", 0.04, 0.01, 0.12),  # tip curves downward
    ("aspect_ratio", 0.85, 0.65, 1.00),  # width/height ratio (< 1 = taller than wide)
    ("flatness", 0.75, 0.50, 1.00),  # height/length ratio (< 1 = flatter dome)
]

DOME_PARAM_NAMES = [d[0] for d in DOME_PARAM_DEFS]
DOME_PARAM_DEFAULTS = torch.tensor([d[1] for d in DOME_PARAM_DEFS])
DOME_PARAM_MINS = torch.tensor([d[2] for d in DOME_PARAM_DEFS])
DOME_PARAM_MAXS = torch.tensor([d[3] for d in DOME_PARAM_DEFS])


def _smooth_clamp(x: torch.Tensor, k: float = 10.0) -> torch.Tensor:
    """Smooth approximation of clamp(x, 0, 1) using sigmoid."""
    return torch.sigmoid(k * x)


class TurtleHeadGeometry(nn.Module):
    """Analytic turtle head SDF with 9 learnable anatomical parameters.

    Implements the same interface as DMTetGeometry so it can be used as a
    drop-in replacement in MagicPony's BasePredictorBase.
    """

    def __init__(
        self,
        grid_res: int = 64,
        spatial_scale: float = 5.0,
        symmetrize: bool = True,
        jitter_grid: float = 0.0,
        # Accept and ignore DMTetGeometry kwargs for compatibility
        **kwargs,
    ):
        super().__init__()

        self.grid_res = grid_res
        self.grid_scale = spatial_scale
        self.symmetrize = symmetrize
        self.jitter_grid = jitter_grid

        # DMTet marching tetrahedra (reuse from vendor)
        from model.geometry.dmtet import DMTet

        self.marching_tets = DMTet()

        # Load tetrahedral grid (same as DMTetGeometry)
        self.load_tets(grid_res, spatial_scale)

        # 9 anatomical parameters as learnable raw values
        # sigmoid(raw) maps to [0, 1], then scaled to [min, max]
        # raw=0 → sigmoid=0.5 → center of range (≈ default values)
        self.raw_params = nn.Parameter(torch.zeros(len(PARAM_DEFS)))

        # Store ranges as buffers (not parameters)
        self.register_buffer("param_mins", PARAM_MINS.clone())
        self.register_buffer("param_maxs", PARAM_MAXS.clone())

        # Cached values (set by getMesh)
        self.current_sdf = None
        self.mesh_verts = None

    def load_tets(self, grid_res=None, scale=None):
        """Load tetrahedral grid from npz file (same as DMTetGeometry)."""
        if grid_res is not None:
            self.grid_res = grid_res
        if scale is not None:
            self.grid_scale = scale
        tets = np.load(f"data/tets/{self.grid_res}_tets.npz")
        self.verts = (
            torch.tensor(tets["vertices"], dtype=torch.float32, device="cuda") * self.grid_scale
        )
        self.indices = torch.tensor(tets["indices"], dtype=torch.long, device="cuda")
        self.generate_edges()

    def generate_edges(self):
        """Compute unique edges for SDF regularization."""
        with torch.no_grad():
            edges = torch.tensor(
                [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3], dtype=torch.long, device="cuda"
            )
            all_edges = self.indices[:, edges].reshape(-1, 2)
            all_edges_sorted = torch.sort(all_edges, dim=1)[0]
            self.all_edges = torch.unique(all_edges_sorted, dim=0)

    def get_params(self) -> dict[str, torch.Tensor]:
        """Map raw parameters through sigmoid to anatomical ranges."""
        t = torch.sigmoid(self.raw_params)  # [0, 1]
        values = self.param_mins + t * (self.param_maxs - self.param_mins)
        return {name: values[i] for i, name in enumerate(PARAM_NAMES)}

    def get_sdf(self, pts=None, total_iter=0, feats=None):
        """Evaluate the analytic turtle head SDF at given points.

        Args:
            pts: (N, 3) query points. If None, use tet grid vertices.
            total_iter: unused (kept for interface compatibility)
            feats: unused (kept for interface compatibility)

        Returns:
            (N, 1) SDF values. Positive = inside object.
        """
        if pts is None:
            pts = self.verts

        params = self.get_params()
        hl = params["head_length"]
        hw = params["head_width"]
        hh = params["head_height"]
        bl = params["beak_length"]
        bh = params["beak_hook"]
        bw = params["beak_width"]
        tb = params["temporal_bulge"]
        tf = params["top_flatness"]

        # Scale factor: map anatomical units to spatial_scale
        # The ellipsoid radii are in anatomical units (~1.0)
        # The tet grid spans [-spatial_scale/2, spatial_scale/2]
        # We need the head to be a reasonable fraction of the grid
        head_scale = self.grid_scale * 0.3  # head occupies ~60% of grid

        rx = hw / 2 * head_scale
        ry = hh / 2 * head_scale
        rz = hl / 2 * head_scale

        x, y, z = pts.unbind(-1)

        # Symmetrize: mirror left to right
        if self.symmetrize:
            x = x.abs()

        # --- Inverse coordinate warps ---
        # Each warp transforms coordinates so that the deformed shape's
        # isosurface maps back to a simple ellipsoid test.

        # 1. Crown flattening: dorsal (y > 0) region is compressed
        # Inverse: expand y in dorsal region before ellipsoid test
        dorsal = _smooth_clamp(y / ry, k=8)  # ~1 when y > 0, ~0 when y < 0
        y_warped = y * (1.0 + tf * dorsal * 0.5)

        # 2. Snout extrusion: front (+z) region extends forward
        # Inverse: pull z back in the frontal region
        front = _smooth_clamp(z / rz, k=6)  # ~1 at front, ~0 at back
        # Vertical and horizontal masks for snout region
        vert_mask = torch.exp(-0.5 * (y / (ry * 0.7)) ** 2)
        horiz_mask = torch.exp(-0.5 * (x / (bw / 2 * head_scale)) ** 2)
        snout_mask = front * vert_mask * horiz_mask
        z_warped = z - snout_mask * bl * head_scale

        # 3. Beak hook: tip curves downward
        # Inverse: push y up in the snout tip region
        tip_mask = snout_mask**2
        y_warped = y_warped + tip_mask * bh * head_scale

        # 4. Temporal bulge: widen at posterior-lateral region (cheeks)
        # Inverse: narrow x in that region before ellipsoid test
        posterior = _smooth_clamp(-z / rz * 0.5 + 0.3, k=6)
        lateral = _smooth_clamp(x / rx - 0.3, k=6)
        mid_height = torch.exp(-0.5 * ((y - 0.05 * ry) / (ry * 0.5)) ** 2)
        bulge_mask = posterior * lateral * mid_height
        x_warped = x / (1.0 + tb * bulge_mask * 2.0)

        # 5. Posterior taper: narrow at the back (neck transition)
        back = _smooth_clamp(-z / rz - 0.3, k=6)
        neck_factor = 1.0 + back * 0.3
        x_warped = x_warped * neck_factor
        y_warped = y_warped * neck_factor

        # --- Ellipsoid SDF on warped coordinates ---
        # SDF = 1 - ||warped_point / radii|| (positive inside)
        dist = torch.sqrt((x_warped / rx) ** 2 + (y_warped / ry) ** 2 + (z_warped / rz) ** 2 + 1e-8)
        sdf = 1.0 - dist

        return sdf.unsqueeze(-1)  # (N, 1)

    def get_sdf_reg_loss(self, feats=None):
        """Regularization losses for the turtle head SDF.

        Returns dict with:
        - sdf_bce_reg_loss: boundary sharpness (same as DMTet)
        - sdf_gradient_reg_loss: L2 on raw_params (stay near defaults)
        """
        from model.geometry.dmtet import sdf_bce_reg_loss

        losses = {}

        # Boundary sharpness regularization (reuse from DMTet)
        if self.current_sdf is not None:
            losses["sdf_bce_reg_loss"] = sdf_bce_reg_loss(self.current_sdf, self.all_edges).mean()
        else:
            losses["sdf_bce_reg_loss"] = torch.tensor(0.0, device=self.raw_params.device)

        # L2 toward defaults (raw_params=0 → center of range)
        losses["sdf_gradient_reg_loss"] = (self.raw_params**2).mean()

        return losses

    def getMesh(self, material=None, total_iter=0, jitter_grid=True, feats=None):
        """Extract mesh from the analytic SDF using marching tetrahedra.

        Returns Mesh object with same format as DMTetGeometry.getMesh().
        """
        from model.render import mesh as mesh_module

        v_deformed = self.verts
        if jitter_grid and self.jitter_grid > 0:
            jitter = (
                (torch.rand(1, device=v_deformed.device) * 2 - 1)
                * self.jitter_grid
                * self.grid_scale
            )
            v_deformed = v_deformed + jitter

        self.current_sdf = self.get_sdf(v_deformed, total_iter=total_iter, feats=feats)
        self.marching_tets = self.marching_tets.to(v_deformed.device)
        verts, faces, uvs, uv_idx = self.marching_tets(v_deformed, self.current_sdf, self.indices)
        self.mesh_verts = verts

        return mesh_module.make_mesh(verts[None], faces[None], uvs[None], uv_idx[None], material)

    @torch.no_grad()
    def getAABB(self):
        return torch.min(self.verts, dim=0).values, torch.max(self.verts, dim=0).values

    def print_params(self):
        """Print current anatomical parameters (for debugging)."""
        params = self.get_params()
        for name in PARAM_NAMES:
            print(f"  {name}: {params[name].item():.4f}")


def _smooth_min(a: torch.Tensor, b: torch.Tensor, k: float = 16.0) -> torch.Tensor:
    """Smooth minimum (soft intersection) of two SDF values.

    k controls sharpness: higher = sharper transition.
    """
    h = (0.5 + 0.5 * (b - a) / (1e-6 + (b - a).abs().clamp(max=1.0 / k))).clamp(0, 1)
    return a * h + b * (1 - h) - k * h * (1 - h) * 0.25


class QuarterDomeGeometry(nn.Module):
    """Quarter-dome SDF: visible portion of a turtle head.

    A sphere with smooth half-space intersections to remove:
    - Bottom (throat/chin): y < y_cut
    - Back (neck/shell transition): z < z_cut

    This leaves the front-top quadrant — the region visible in ~95% of
    photos (left, right, topleft, topright, top, front orientations).

    4 learnable parameters: radius, snout_length, beak_hook, aspect_ratio.
    Same DMTet interface as TurtleHeadGeometry for drop-in replacement.
    """

    def __init__(
        self,
        grid_res: int = 64,
        spatial_scale: float = 5.0,
        symmetrize: bool = True,
        jitter_grid: float = 0.0,
        **kwargs,
    ):
        super().__init__()

        self.grid_res = grid_res
        self.grid_scale = spatial_scale
        self.symmetrize = symmetrize
        self.jitter_grid = jitter_grid

        from model.geometry.dmtet import DMTet

        self.marching_tets = DMTet()
        self.load_tets(grid_res, spatial_scale)

        # 4 learnable parameters (sigmoid-mapped to ranges)
        self.raw_params = nn.Parameter(torch.zeros(len(DOME_PARAM_DEFS)))

        self.register_buffer("param_mins", DOME_PARAM_MINS.clone())
        self.register_buffer("param_maxs", DOME_PARAM_MAXS.clone())

        self.current_sdf = None
        self.mesh_verts = None

    def load_tets(self, grid_res=None, scale=None):
        if grid_res is not None:
            self.grid_res = grid_res
        if scale is not None:
            self.grid_scale = scale
        tets = np.load(f"data/tets/{self.grid_res}_tets.npz")
        self.verts = (
            torch.tensor(tets["vertices"], dtype=torch.float32, device="cuda") * self.grid_scale
        )
        self.indices = torch.tensor(tets["indices"], dtype=torch.long, device="cuda")
        self.generate_edges()

    def generate_edges(self):
        with torch.no_grad():
            edges = torch.tensor(
                [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3], dtype=torch.long, device="cuda"
            )
            all_edges = self.indices[:, edges].reshape(-1, 2)
            all_edges_sorted = torch.sort(all_edges, dim=1)[0]
            self.all_edges = torch.unique(all_edges_sorted, dim=0)

    def get_params(self) -> dict[str, torch.Tensor]:
        t = torch.sigmoid(self.raw_params)
        values = self.param_mins + t * (self.param_maxs - self.param_mins)
        return {name: values[i] for i, name in enumerate(DOME_PARAM_NAMES)}

    def get_sdf(self, pts=None, total_iter=0, feats=None):
        """Evaluate the quarter-dome SDF.

        The SDF is: smooth_min(sphere, floor_plane, back_plane)
        with snout extrusion and beak hook deformations.
        """
        if pts is None:
            pts = self.verts

        params = self.get_params()
        radius = params["radius"]
        snout = params["snout_length"]
        hook = params["beak_hook"]
        aspect = params["aspect_ratio"]
        flatness = params["flatness"]

        # Scale to spatial grid
        head_scale = self.grid_scale * 0.3

        rx = radius * aspect * head_scale  # width (X)
        ry = radius * flatness * head_scale  # height (Y) — flatness < 1 = shorter
        rz = radius * head_scale  # length (Z)

        x, y, z = pts.unbind(-1)

        # Symmetrize
        if self.symmetrize:
            x = x.abs()

        # --- Snout extrusion: push front (+Z) forward ---
        front = _smooth_clamp(z / rz, k=6)
        vert_mask = torch.exp(-0.5 * (y / (ry * 0.6)) ** 2)
        horiz_mask = torch.exp(-0.5 * (x / (rx * 0.5)) ** 2)
        snout_mask = front * vert_mask * horiz_mask
        z_warped = z - snout_mask * snout * head_scale

        # --- Beak hook: snout tip curves downward ---
        tip_mask = snout_mask**2
        y_warped = y + tip_mask * hook * head_scale

        # --- Posterior taper: narrow at the back ---
        back = _smooth_clamp(-z / rz - 0.3, k=6)
        neck_factor = 1.0 + back * 0.3
        x_warped = x * neck_factor
        y_warped = y_warped * neck_factor

        # --- Base sphere SDF (positive = inside) ---
        dist = torch.sqrt((x_warped / rx) ** 2 + (y_warped / ry) ** 2 + (z_warped / rz) ** 2 + 1e-8)
        sdf_sphere = 1.0 - dist

        # --- Floor cut: remove bottom (y < -0.2 * ry) ---
        # Smooth half-space: positive above the cut plane
        y_cut = -0.25 * ry
        sdf_floor = (y - y_cut) / (0.3 * ry)

        # --- Back cut: remove back (z < -0.4 * rz) ---
        # Gradual — head tapers into neck, not a hard wall
        z_cut = -0.4 * rz
        sdf_back = (z - z_cut) / (0.4 * rz)

        # --- Smooth intersection of all three ---
        sdf = torch.min(sdf_sphere, torch.min(sdf_floor, sdf_back))

        return sdf.unsqueeze(-1)

    def get_sdf_reg_loss(self, feats=None):
        from model.geometry.dmtet import sdf_bce_reg_loss

        losses = {}
        if self.current_sdf is not None:
            losses["sdf_bce_reg_loss"] = sdf_bce_reg_loss(self.current_sdf, self.all_edges).mean()
        else:
            losses["sdf_bce_reg_loss"] = torch.tensor(0.0, device=self.raw_params.device)

        losses["sdf_gradient_reg_loss"] = (self.raw_params**2).mean()
        return losses

    def getMesh(self, material=None, total_iter=0, jitter_grid=True, feats=None):
        from model.render import mesh as mesh_module

        v_deformed = self.verts
        if jitter_grid and self.jitter_grid > 0:
            jitter = (
                (torch.rand(1, device=v_deformed.device) * 2 - 1)
                * self.jitter_grid
                * self.grid_scale
            )
            v_deformed = v_deformed + jitter

        self.current_sdf = self.get_sdf(v_deformed, total_iter=total_iter, feats=feats)
        self.marching_tets = self.marching_tets.to(v_deformed.device)
        verts, faces, uvs, uv_idx = self.marching_tets(v_deformed, self.current_sdf, self.indices)
        self.mesh_verts = verts

        return mesh_module.make_mesh(verts[None], faces[None], uvs[None], uv_idx[None], material)

    @torch.no_grad()
    def getAABB(self):
        return torch.min(self.verts, dim=0).values, torch.max(self.verts, dim=0).values

    def print_params(self):
        params = self.get_params()
        for name in DOME_PARAM_NAMES:
            print(f"  {name}: {params[name].item():.4f}")
