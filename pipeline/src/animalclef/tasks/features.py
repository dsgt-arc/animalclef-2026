"""Global feature extraction — Luigi task + extraction loop.

``extract_global_features`` is the AMP-enabled per-backbone extraction loop
(CUDA-required). The Luigi task is a Phase B stub that will wire up caching
and the config-driven backbone choice.
"""

from __future__ import annotations

from typing import List

import luigi

from .base import BaseTask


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
    """AMP + channels-last + pinned-memory feature extraction loop.

    Imported inline so the module can be loaded on CPU-only test machines.
    """
    import torch
    from tqdm.auto import tqdm

    from ..data import make_loader
    from ..models import get_global_transform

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
                images = images.contiguous(memory_format=torch.channels_last)

            if amp_enabled and device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    feats = model(images) + model(torch.flip(images, dims=[3]))
            else:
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

    def output(self):
        return self.output_path("features", f"{self.backbone}_{self.split}.pt")

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "ExtractGlobalFeatures.run() will be implemented in Phase B. "
            "See openspec/changes/promote-pipeline-package/tasks.md section 4."
        )
