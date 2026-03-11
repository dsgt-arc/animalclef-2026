from __future__ import annotations

from .base import build_normalized_rgb_transform

MEGADESCRIPTOR_DEFAULT_NAME = "megadescriptor-l-384"
MEGADESCRIPTOR_ALIASES = ("megadescriptor", "megadescriptor-l-384", "mega")
_MEGA_MEAN = (0.5, 0.5, 0.5)
_MEGA_STD = (0.5, 0.5, 0.5)


def build_megadescriptor_model(model_name: str, device: str):
    import timm

    model = timm.create_model(model_name, pretrained=True)
    if hasattr(model, "reset_classifier"):
        model.reset_classifier(0)
    return model.eval().to(device)


def build_megadescriptor_transform(
    image_size: int,
    hflip: bool = False,
    vflip: bool = False,
    resize_mode: str = "stretch",
    pad_fill: int = 0,
):
    return build_normalized_rgb_transform(
        image_size=image_size,
        mean=_MEGA_MEAN,
        std=_MEGA_STD,
        hflip=hflip,
        vflip=vflip,
        resize_mode=resize_mode,
        pad_fill=pad_fill,
    )
