from typing import Tuple

import timm
import torch
import torchvision.transforms as T

from .config import MEGA_MEAN, MEGA_STD


def megadescriptor_transform(img_size: int) -> T.Compose:
    # Paper/model-card aligned normalization for MegaDescriptor.
    return T.Compose(
        [
            T.Resize(size=(img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=MEGA_MEAN, std=MEGA_STD),
        ]
    )


def simple_transform(img_size: int, mean: Tuple[float, float, float], std: Tuple[float, float, float]) -> T.Compose:
    return T.Compose(
        [
            T.Resize(size=(img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def timm_eval_transform(model: torch.nn.Module):
    """
    Return timm-recommended eval transforms (resize/normalize) for a created model.
    Uses timm.data.resolve_model_data_config + timm.data.create_transform per official model cards.
    """
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    return transform
