"""Unit tests for TurtleHeadGeometry.

Run on GPU node: sbatch jobs/run-script.sbatch -m pytest tests/test_geometry.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Setup vendor path
repo_root = Path(__file__).parents[5]
sys.path.insert(0, str(repo_root / "vendor" / "3DAnimals"))
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import os  # noqa: E402

os.chdir(repo_root / "vendor" / "3DAnimals")


@pytest.fixture
def geometry():
    from turtle_reid.geometry import TurtleHeadGeometry

    return TurtleHeadGeometry(grid_res=64, spatial_scale=5.0, symmetrize=True)


def test_sdf_positive_inside(geometry):
    """SDF should be positive at origin (inside the head)."""
    origin = torch.tensor([[0.0, 0.0, 0.0]], device="cuda")
    sdf = geometry.get_sdf(origin)
    assert sdf.item() > 0, f"SDF at origin should be positive (inside), got {sdf.item()}"


def test_sdf_negative_outside(geometry):
    """SDF should be negative far from origin (outside the head)."""
    far = torch.tensor([[10.0, 10.0, 10.0]], device="cuda")
    sdf = geometry.get_sdf(far)
    assert sdf.item() < 0, f"SDF far away should be negative (outside), got {sdf.item()}"


def test_get_mesh_produces_valid_mesh(geometry):
    """getMesh should produce a mesh with reasonable vertex/face counts."""
    mesh = geometry.getMesh(total_iter=0, jitter_grid=False)
    n_verts = mesh.v_pos.shape[1]
    n_faces = mesh.t_pos_idx.shape[1]
    assert n_verts > 500, f"Expected >500 vertices, got {n_verts}"
    assert n_faces > 1000, f"Expected >1000 faces, got {n_faces}"
    assert mesh.v_pos.shape == (1, n_verts, 3)
    assert mesh.t_pos_idx.shape == (1, n_faces, 3)


def test_gradients_flow_to_params(geometry):
    """Gradients should flow from SDF output back to the 9 anatomical params."""
    pts = torch.tensor([[0.0, 0.0, 0.5]], device="cuda")
    sdf = geometry.get_sdf(pts)
    sdf.sum().backward()
    assert geometry.raw_params.grad is not None, "No gradient on raw_params"
    assert geometry.raw_params.grad.abs().sum() > 0, "Gradient is all zeros"


def test_all_params_affect_sdf(geometry):
    """Changing each parameter should change the SDF output."""
    pts = torch.tensor([[0.3, 0.1, 0.4]], device="cuda")
    base_sdf = geometry.get_sdf(pts).item()

    for i in range(len(geometry.raw_params)):
        with torch.no_grad():
            old_val = geometry.raw_params[i].item()
            geometry.raw_params[i] = 2.0  # push to high end of range
        new_sdf = geometry.get_sdf(pts).item()
        with torch.no_grad():
            geometry.raw_params[i] = old_val  # restore

        assert abs(new_sdf - base_sdf) > 1e-6, (
            f"Parameter {i} ({geometry.get_params().keys().__iter__().__next__()}) "
            f"didn't change SDF: {base_sdf} vs {new_sdf}"
        )


def test_symmetry(geometry):
    """SDF should be symmetric across x=0 when symmetrize=True."""
    pt_pos = torch.tensor([[0.3, 0.1, 0.2]], device="cuda")
    pt_neg = torch.tensor([[-0.3, 0.1, 0.2]], device="cuda")
    sdf_pos = geometry.get_sdf(pt_pos).item()
    sdf_neg = geometry.get_sdf(pt_neg).item()
    assert abs(sdf_pos - sdf_neg) < 1e-6, f"Asymmetric: {sdf_pos} vs {sdf_neg}"


def test_reg_loss(geometry):
    """Regularization loss should be computable."""
    geometry.getMesh(jitter_grid=False)  # populates current_sdf
    losses = geometry.get_sdf_reg_loss()
    assert "sdf_bce_reg_loss" in losses
    assert "sdf_gradient_reg_loss" in losses
    assert losses["sdf_gradient_reg_loss"].item() >= 0


def test_param_ranges(geometry):
    """Parameters should be within anatomical ranges."""
    params = geometry.get_params()
    from turtle_reid.geometry import PARAM_DEFS

    for name, default, pmin, pmax in PARAM_DEFS:
        val = params[name].item()
        assert pmin <= val <= pmax, f"{name}={val} outside [{pmin}, {pmax}]"
