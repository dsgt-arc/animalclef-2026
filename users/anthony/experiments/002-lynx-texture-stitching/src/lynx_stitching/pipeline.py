"""End-to-end pipeline orchestration."""

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

logger = logging.getLogger(__name__)


class LynxPipeline:
    """End-to-end lynx texture stitching pipeline."""

    def __init__(self, config: dict[str, Any]):
        """Initialize the pipeline.

        Args:
            config: Configuration dictionary with keys:
                - paths: checkpoint, dataset root, output directories
                - data: image size, mask settings
                - fauna: model settings
                - uv: texture size
                - stitching: blending method, weights
        """
        self.config = config
        self._fauna = None

    @property
    def fauna(self):
        """Lazy-load Fauna inference."""
        if self._fauna is None:
            from .inference import FaunaInference

            checkpoint = Path(self.config["paths"]["fauna_checkpoint"])
            self._fauna = FaunaInference(checkpoint)

        return self._fauna

    def prepare_data(self) -> dict[str, list[str]]:
        """Prepare CzechLynx data for Fauna inference.

        Returns:
            Dictionary mapping individual IDs to list of prepared image names.
        """
        from .data import prepare_czechlynx

        cfg = self.config
        root = Path(cfg["paths"]["czechlynx_root"])
        output_dir = Path(cfg["paths"]["output_dir"]) / "prepared"
        size = cfg["data"]["image_size"]

        logger.info(f"Preparing data from {root}")
        prepared = prepare_czechlynx(
            root=root,
            output_dir=output_dir,
            size=size,
        )

        logger.info(f"Prepared {len(prepared)} individuals")
        return prepared

    def run_inference(self, individuals: dict[str, list[str]] | None = None):
        """Run Fauna inference on prepared images.

        Args:
            individuals: Optional dict of individual -> image names to process.
                        If None, processes all prepared images.
        """
        from .inference import extract_uv_texture
        from .inference.uv_extract import save_uv_texture, save_visibility_mask

        cfg = self.config
        output_dir = Path(cfg["paths"]["output_dir"])
        prepared_dir = output_dir / "prepared"
        fauna_dir = output_dir / "fauna_outputs"
        uv_dir = output_dir / "uv_textures"

        uv_size = cfg["uv"]["texture_size"]

        # Find images to process
        if individuals is None:
            rgb_files = list(prepared_dir.rglob("*_rgb.png"))
        else:
            rgb_files = []
            for identity, names in individuals.items():
                for name in names:
                    rgb_files.append(prepared_dir / identity / f"{name}_rgb.png")

        logger.info(f"Processing {len(rgb_files)} images")

        for rgb_path in tqdm(rgb_files, desc="Fauna inference"):
            if not rgb_path.exists():
                logger.warning(f"Image not found: {rgb_path}")
                continue

            # Determine output paths
            rel_path = rgb_path.relative_to(prepared_dir)
            fauna_out = fauna_dir / rel_path.parent
            uv_out = uv_dir / rel_path.parent
            name = rgb_path.stem.replace("_rgb", "")

            # Load image
            image = self.fauna.load_image(rgb_path)

            # Run Fauna inference
            try:
                outputs = self.fauna.infer(image)
            except Exception as e:
                logger.error(f"Inference failed for {rgb_path}: {e}")
                continue

            # Save mesh and pose
            self.fauna.save_mesh_obj(outputs["shape"], fauna_out / f"{name}_mesh.obj")
            self.fauna.save_pose(outputs["pose"], fauna_out / f"{name}_pose.txt")

            # Render validation
            renders = self.fauna.render(outputs, ["shaded"])
            self.fauna.save_render(renders["shaded"], fauna_out / f"{name}_render.png")

            # Extract UV texture
            uv_outputs = extract_uv_texture(
                image.squeeze(1),
                outputs,
                self.fauna.ctx,
                uv_resolution=(uv_size, uv_size),
            )

            # Save UV outputs
            save_uv_texture(uv_outputs["uv_texture"], uv_out / f"{name}_uv.png")
            save_visibility_mask(uv_outputs["visibility"], uv_out / f"{name}_vis.png")

        logger.info("Inference complete")

    def stitch_textures(self):
        """Stitch UV textures for each individual."""
        from .stitching import (
            weighted_blend,
            poisson_blend,
            fill_missing_regions,
            compute_quality_weights,
        )
        from .stitching.blender import save_composite_texture, save_coverage_heatmap

        cfg = self.config
        output_dir = Path(cfg["paths"]["output_dir"])
        uv_dir = output_dir / "uv_textures"
        composite_dir = output_dir / "composite_textures"

        method = cfg["stitching"]["method"]
        weights_cfg = cfg["stitching"]["weights"]

        # Find individuals
        individuals = [d for d in uv_dir.iterdir() if d.is_dir()]
        logger.info(f"Stitching {len(individuals)} individuals")

        composite_dir.mkdir(parents=True, exist_ok=True)

        for individual_dir in tqdm(individuals, desc="Stitching"):
            identity = individual_dir.name

            # Load UV textures
            uv_files = sorted(individual_dir.glob("*_uv.png"))
            vis_files = sorted(individual_dir.glob("*_vis.png"))

            if len(uv_files) == 0:
                logger.warning(f"No UV textures for {identity}")
                continue

            textures = []
            visibility = []

            for uv_file, vis_file in zip(uv_files, vis_files):
                uv_img = Image.open(uv_file).convert("RGB")
                uv_tensor = torch.from_numpy(np.array(uv_img)).float() / 255.0
                textures.append(uv_tensor.unsqueeze(0))

                vis_img = Image.open(vis_file).convert("L")
                vis_tensor = torch.from_numpy(np.array(vis_img)).float() / 255.0
                visibility.append(vis_tensor.unsqueeze(0).unsqueeze(-1))

            # Compute quality weights
            weights = []
            for tex, vis in zip(textures, visibility):
                metrics = compute_quality_weights(tex, vis, weights=weights_cfg)
                weights.append(metrics.combined)

            # Blend
            if method == "poisson":
                composite = poisson_blend(textures, weights, visibility)
                total_weight = sum((v.squeeze(-1) > 0.5).float() for v in visibility)
            else:
                composite, total_weight = weighted_blend(textures, weights)

            # Fill missing regions
            uv_mask = torch.ones_like(visibility[0])
            composite = fill_missing_regions(composite, total_weight, uv_mask)

            # Save
            save_composite_texture(
                composite, composite_dir / f"{identity}_composite.png"
            )
            save_coverage_heatmap(
                total_weight, composite_dir / f"{identity}_coverage.png"
            )

            logger.info(f"  {identity}: {len(uv_files)} views -> composite")

        logger.info("Stitching complete")

    def run(self):
        """Run the full pipeline."""
        logger.info("Starting lynx texture stitching pipeline")

        # Phase 1: Data preparation
        individuals = self.prepare_data()

        # Phase 2: Fauna inference + UV extraction
        self.run_inference(individuals)

        # Phase 3: Texture stitching
        self.stitch_textures()

        logger.info("Pipeline complete")

    def evaluate(self):
        """Evaluate composite textures."""

        cfg = self.config
        output_dir = Path(cfg["paths"]["output_dir"])
        composite_dir = output_dir / "composite_textures"
        uv_dir = output_dir / "uv_textures"

        results = []

        for composite_file in composite_dir.glob("*_composite.png"):
            identity = composite_file.stem.replace("_composite", "")
            individual_uv_dir = uv_dir / identity

            # Count views
            num_views = len(list(individual_uv_dir.glob("*_uv.png")))

            # Load coverage
            coverage_file = composite_dir / f"{identity}_coverage.png"
            if coverage_file.exists():
                coverage_img = Image.open(coverage_file).convert("L")
                coverage = np.array(coverage_img).astype(float) / 255.0
                avg_coverage = (coverage > 0.1).mean()
            else:
                avg_coverage = None

            results.append(
                {
                    "identity": identity,
                    "num_views": num_views,
                    "coverage": avg_coverage,
                }
            )

        return results
