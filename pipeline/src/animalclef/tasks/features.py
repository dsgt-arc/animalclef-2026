"""Global feature extraction — Luigi task + extraction loop.

Stage 1 of the DAG. Produces one tensor of L2-normalised global embeddings
per ``(species, backbone, split)`` triple.

::

    (data_root, species, split, backbone) ──► ExtractGlobalFeatures
                                                    │
                                                    ├──► load_dataset()      (data.py)
                                                    ├──► get_species_meta()  (data.py)
                                                    ├──► get_model(backbone) (models.py, cached)
                                                    ├──► get_global_transform
                                                    ▼
                                          extract_global_features()
                                                    │  (AMP + bf16/fp16,
                                                    │   horizontal-flip TTA,
                                                    │   L2 normalise)
                                                    ▼
                                    {artifact_root}/{species}/features/
                                        {backbone}_{split}.pt
                                    payload = {"features", "image_ids", "paths"}

Downstream consumers
--------------------
- ``retrieval.TopKRetrieval`` (per-species, both test/train splits).
- ``calibration.FitPairModel`` (global, train split only, every
  ``SPECIES_WITH_TRAIN``).

Requires CUDA at runtime for the actual extraction loop, but the module
imports cleanly on CPU-only machines.
"""

from __future__ import annotations

import contextlib
from typing import List

import luigi
import pandas as pd
import torch
from tqdm.auto import tqdm

from ..data import PathImageDataset, get_species_meta, load_dataset, make_loader
from .preprocessing import (
    PreprocessSplitImages,
    has_chain_preprocess_steps,
)
from ..models import get_global_transform, get_model
from ..timing import timed_event
from .base import BaseTask, atomic_write_path


def extract_global_features(
    model,
    dataset,
    model_type: str,
    image_size: int,
    *,
    batch_size: int = 96,
    use_channels_last: bool = True,
    amp_enabled: bool = True,
):
    """AMP + channels-last + pinned-memory feature extraction loop."""
    device = next(model.parameters()).device
    pin_memory = device.type == "cuda"

    dataset.transform = get_global_transform(model_type, image_size)
    loader = make_loader(dataset, batch_size=batch_size, pin_memory=pin_memory)

    all_features: List[torch.Tensor] = []

    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda"
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
        else torch.float16
    )

    with torch.inference_mode():
        for batch in tqdm(loader, leave=False):
            images = batch[0]
            images = images.to(device, non_blocking=pin_memory)
            if use_channels_last and images.ndim == 4 and device.type == "cuda":
                # NHWC layout for better GPU conv performance on modern CUDA kernels
                images = images.contiguous(memory_format=torch.channels_last)

            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=amp_dtype)
                if amp_enabled and device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                feats = model(images) + model(torch.flip(images, dims=[3]))

            feats = torch.nn.functional.normalize(feats.float(), p=2, dim=1)
            all_features.append(feats.cpu().half())

    if not all_features:
        return torch.empty((0, 0), dtype=torch.float16)
    return torch.cat(all_features, dim=0)


class ExtractGlobalFeatures(BaseTask):
    """Extract L2-normalized global features for one species / backbone / split.

    Phase B: ``run()`` will load the dataset, subset to the requested split,
    call ``extract_global_features``, and save to
    ``features/{backbone}_{split}.pt``.
    """

    backbone = luigi.Parameter()  # one of BACKBONE_NAMES
    split = luigi.Parameter(default="test")

    resources = {"gpu": 1}

    def _preprocess_task(self):
        cfg = self.species_cfg()
        # Side-effect ops (canonical UV, etc.) leave processed_path on the
        # source image, so global feature extraction doesn't need the
        # preprocessing manifest. Only depend on it when a chain step exists.
        if not has_chain_preprocess_steps(cfg):
            return None
        return PreprocessSplitImages(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
            limit=self.limit,
            split=self.split,
        )

    def requires(self):
        return self._preprocess_task() or {}

    def output(self):
        return self.output_path("features", f"{self.backbone}_{self.split}.pt")

    def run(self):
        cfg = self.species_cfg()
        image_size = int(cfg.get("image_size", 512))

        dataset = load_dataset(str(self.data_root))
        sp_meta = get_species_meta(
            dataset.metadata, str(self.species), str(self.split), limit=int(self.limit)
        )
        if len(sp_meta) == 0:
            raise RuntimeError(
                f"No metadata rows for species={self.species} split={self.split}"
            )

        preprocess_task = self._preprocess_task()
        if preprocess_task is not None:
            manifest_df = pd.read_parquet(preprocess_task.output().path)
            merge_left = sp_meta.assign(image_id=sp_meta["image_id"].astype(str))
            merge_right = manifest_df[["image_id", "processed_path"]].assign(
                image_id=manifest_df["image_id"].astype(str)
            )
            merged = merge_left.merge(
                merge_right,
                on="image_id",
                how="left",
                validate="one_to_one",
            )
            if merged["processed_path"].isna().any():
                raise RuntimeError(
                    f"Missing preprocessed paths for species={self.species} split={self.split}"
                )
            subset = PathImageDataset(merged["processed_path"].astype(str).tolist())
        else:
            subset = dataset.get_subset(sp_meta["orig_index"].values)

        model = get_model(str(self.backbone))
        with timed_event(
            "extract_global_features",
            species=str(self.species),
            split=str(self.split),
            backbone=str(self.backbone),
            n_rows=int(len(sp_meta)),
            image_size=int(image_size),
            preprocessing_enabled=int(preprocess_task is not None),
        ):
            feats = extract_global_features(
                model,
                subset,
                str(self.backbone),
                image_size,
            )

        payload = {
            "features": feats,
            "image_ids": sp_meta["image_id"].astype(str).tolist(),
            "paths": sp_meta["path"].astype(str).tolist(),
        }
        with atomic_write_path(self.output().path) as tmp_path:
            torch.save(payload, tmp_path)
