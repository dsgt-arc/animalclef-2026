from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import PreprocessingConfig

DEFAULT_SEG_WEIGHTS = "experiments/salamander-seg/003-yolo-seg-train/artifacts/runs/yolo26s-seg/weights/best.pt"
DEFAULT_SAM3_MODEL_ID = "facebook/sam3"

# Dataset-aware SAM3 prompt profiles. Salamander keeps the reviewed prompt set
# from experiments/salamander-seg/01-masks; SeaTurtle uses a turtle-specific
# profile so the same preprocessing path can be QA'd before adding turtle
# masking into retrieval experiments.
SAM3_PROMPT_PROFILES = {
    "salamanderid2025": {
        "positive": ("salamander", "salamander legs", "salamander tail"),
        "negative": ("background", "hands", "grass", "dirt", "ground", "soil"),
    },
    "seaturtleid2022": {
        "positive": (
            "sea turtle",
            "loggerhead turtle",
            "turtle shell",
            "turtle head",
            "sea turtle body",
        ),
        "negative": (
            "background",
            "water",
            "sand",
            "reef",
            "coral",
            "rocks",
            "person",
            "diver",
            "hand",
        ),
    },
}
SAM3_FALLBACK_PROMPTS = {
    "positive": ("animal", "animal body"),
    "negative": ("background", "person", "hand"),
}
SAM3_INSTANCE_THRESHOLD = 0.5
SAM3_MASK_THRESHOLD = 0.5
SAM3_CLEANUP_OPEN_KERNEL = 5
SAM3_CLEANUP_CLOSE_KERNEL = 7
SAM3_CLEANUP_BLUR_SIGMA = 3.0


def _resolve_path(path_value: str | Path) -> Path:
    p = Path(path_value).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (Path.cwd() / p).resolve()


def _resolve_yolo_device(runtime_device: str | None, explicit_device: str) -> str:
    if explicit_device and explicit_device.strip():
        return str(explicit_device).strip()
    if runtime_device and str(runtime_device).strip().lower() == "cpu":
        return "cpu"
    return "0"


def _resolve_torch_device(runtime_device: str | None, explicit_device: str) -> str:
    requested = str(explicit_device).strip() if explicit_device and str(explicit_device).strip() else ""
    if not requested:
        requested = str(runtime_device).strip() if runtime_device and str(runtime_device).strip() else "cuda:0"
    lowered = requested.lower()
    if lowered == "cuda":
        return "cuda:0"
    if lowered.isdigit():
        return f"cuda:{lowered}"
    return requested


def _normalize_dataset_name(dataset_name: str | None) -> str:
    return str(dataset_name).strip().lower() if dataset_name else ""


def _resolve_sam3_prompts(dataset_name: str | None) -> tuple[list[str], list[str]]:
    profile = SAM3_PROMPT_PROFILES.get(_normalize_dataset_name(dataset_name), SAM3_FALLBACK_PROMPTS)
    positive = [str(x).strip() for x in profile["positive"] if str(x).strip()]
    negative = [str(x).strip() for x in profile["negative"] if str(x).strip()]
    return positive, negative


def resolve_sam3_prompts(dataset_name: str | None) -> tuple[list[str], list[str]]:
    """Return the dataset-aware SAM3 prompt lists used at runtime."""

    return _resolve_sam3_prompts(dataset_name)


def resolve_sam3_prompt_profile_name(dataset_name: str | None) -> str:
    dataset_key = _normalize_dataset_name(dataset_name)
    if dataset_key in SAM3_PROMPT_PROFILES:
        return dataset_key
    return "fallback"


def _sam3_local_files_only(model_id: str | Path) -> bool:
    model_path = Path(str(model_id)).expanduser()
    if model_path.exists():
        return True
    offline_flags = {
        str(os.environ.get("HF_HUB_OFFLINE", "")).strip().lower(),
        str(os.environ.get("TRANSFORMERS_OFFLINE", "")).strip().lower(),
    }
    return any(flag in {"1", "true", "yes", "on"} for flag in offline_flags)


def _move_batch_to_device(batch, device):
    if hasattr(batch, "to"):
        return batch.to(device)
    for k, v in list(batch.items()):
        if hasattr(v, "to"):
            batch[k] = v.to(device)
    return batch


def _to_mask_list(masks) -> list:
    if masks is None:
        return []
    if isinstance(masks, (list, tuple)):
        return list(masks)
    if hasattr(masks, "shape") and len(masks.shape) >= 3:
        try:
            return [masks[i] for i in range(int(masks.shape[0]))]
        except Exception:
            return [masks]
    return [masks]


def _to_binary(raw_mask, h: int, w: int) -> np.ndarray:
    if hasattr(raw_mask, "detach"):
        arr = raw_mask.detach().cpu().numpy()
    else:
        arr = np.asarray(raw_mask)
    arr = np.squeeze(arr)
    if arr.shape != (h, w):
        arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    return (arr > 0.0).astype(np.uint8) * 255


def _largest_component(mask_u8: np.ndarray) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(mask_u8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == best, 255, 0).astype(np.uint8)


def _odd_kernel_size(value: int, fallback: int) -> int:
    k = int(value)
    if k <= 0:
        k = int(fallback)
    if k % 2 == 0:
        k += 1
    return max(1, k)


def _clean_mask_binary(
    mask_u8: np.ndarray,
    *,
    open_kernel_size: int,
    close_kernel_size: int,
    blur_sigma: float,
) -> np.ndarray:
    mask = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)

    open_k = _odd_kernel_size(open_kernel_size, fallback=5)
    close_k = _odd_kernel_size(close_kernel_size, fallback=7)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = _largest_component(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    sigma = float(max(0.0, blur_sigma))
    if sigma > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
    return mask


def _pad_square_rgb(rgb: np.ndarray, fill_value: int) -> np.ndarray:
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h == w:
        return rgb

    side = max(h, w)
    fill = int(np.clip(int(fill_value), 0, 255))
    out = np.full((side, side, 3), fill, dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    out[y0 : y0 + h, x0 : x0 + w] = rgb
    return out


class YoloSegmentPreTransform:
    """Minimal on-the-fly YOLO segmentation transform."""

    def __init__(
        self,
        *,
        weights_path: Path,
        variant: str,
        conf: float,
        iou: float,
        imgsz: int,
        device: str,
        background_value: int,
        crop_margin_frac: float,
        min_mask_area_ratio: float,
        square_pad: bool = False,
        crop_before_square_pad: bool = True,
    ):
        if variant not in {"masked_rgb", "mask_crop"}:
            raise ValueError(f"Unsupported segmentation variant: {variant}")

        self.weights_path = Path(weights_path)
        self.variant = str(variant)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = str(device)
        self.background_value = int(np.clip(int(background_value), 0, 255))
        self.crop_margin_frac = float(max(0.0, crop_margin_frac))
        self.min_mask_area_ratio = float(max(0.0, min_mask_area_ratio))
        self.square_pad = bool(square_pad)
        self.crop_before_square_pad = bool(crop_before_square_pad)
        self._model = None

    def _get_model(self):
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights_path))
        return self._model

    @staticmethod
    def _largest_mask(result, height: int, width: int) -> np.ndarray | None:
        masks_obj = getattr(result, "masks", None)
        data = getattr(masks_obj, "data", None)
        if data is None:
            return None

        if hasattr(data, "detach"):
            arr = data.detach().cpu().numpy()
        else:
            arr = np.asarray(data)

        arr = np.asarray(arr)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3 or arr.shape[0] == 0:
            return None

        areas = arr.reshape(arr.shape[0], -1).sum(axis=1)
        best = arr[int(np.argmax(areas))]
        if best.shape != (height, width):
            best = cv2.resize(best.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        return best > 0.5

    def _predict_mask(self, rgb: np.ndarray) -> np.ndarray | None:
        model = self._get_model()
        results = model.predict(
            source=rgb,
            task="segment",
            imgsz=int(self.imgsz),
            conf=float(self.conf),
            iou=float(self.iou),
            device=str(self.device),
            save=False,
            verbose=False,
        )
        if not results:
            return None

        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        mask = self._largest_mask(results[0], height=h, width=w)
        if mask is None:
            return None
        if float(mask.mean()) < self.min_mask_area_ratio:
            return None
        return mask

    def _masked_rgb(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = rgb.copy()
        out[~mask] = self.background_value
        return out

    def _mask_crop(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            return rgb

        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        mx = int(round(float(bw) * self.crop_margin_frac))
        my = int(round(float(bh) * self.crop_margin_frac))
        cx0 = max(0, x0 - mx)
        cy0 = max(0, y0 - my)
        cx1 = min(w - 1, x1 + mx)
        cy1 = min(h - 1, y1 + my)
        return rgb[cy0 : cy1 + 1, cx0 : cx1 + 1]

    def __call__(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            return img

        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        mask = self._predict_mask(rgb)
        if mask is None:
            return img
        if self.variant == "masked_rgb":
            out = self._masked_rgb(rgb, mask)
            if self.square_pad and self.crop_before_square_pad:
                # Keep subject scale large for square outputs: crop to mask before padding.
                out = self._mask_crop(out, mask)
        else:
            out = self._mask_crop(rgb, mask)
        if self.square_pad:
            out = _pad_square_rgb(out, fill_value=self.background_value)
        return Image.fromarray(out)


class Sam3SegmentPreTransform:
    """SAM3 transform using dataset-aware prompt and cleanup profiles."""

    def __init__(
        self,
        *,
        variant: str,
        device: str,
        background_value: int,
        crop_margin_frac: float,
        min_mask_area_ratio: float,
        square_pad: bool = False,
        crop_before_square_pad: bool = True,
        model_id: str = DEFAULT_SAM3_MODEL_ID,
        dataset_name: str | None = None,
    ):
        if variant not in {"masked_rgb", "mask_crop"}:
            raise ValueError(f"Unsupported segmentation variant: {variant}")

        self.model_id = str(model_id)
        self.variant = str(variant)
        self.device = str(device)
        self.background_value = int(np.clip(int(background_value), 0, 255))
        self.crop_margin_frac = float(max(0.0, crop_margin_frac))
        self.min_mask_area_ratio = float(max(0.0, min_mask_area_ratio))
        self.square_pad = bool(square_pad)
        self.crop_before_square_pad = bool(crop_before_square_pad)
        self.dataset_name = str(dataset_name).strip() if dataset_name else ""
        self.positive_prompts, self.negative_prompts = _resolve_sam3_prompts(dataset_name)

        self._processor = None
        self._model = None

    def _get_model(self):
        import torch
        from transformers import Sam3Model, Sam3Processor

        if self._processor is None or self._model is None:
            from_pretrained_kwargs = {"trust_remote_code": True}
            if _sam3_local_files_only(self.model_id):
                from_pretrained_kwargs["local_files_only"] = True
            self._processor = Sam3Processor.from_pretrained(self.model_id, **from_pretrained_kwargs)
            self._model = Sam3Model.from_pretrained(self.model_id, **from_pretrained_kwargs)
            self._model.to(torch.device(self.device))
            self._model.eval()
        return self._processor, self._model

    def _run_prompt_mask(
        self,
        image: Image.Image,
        prompt: str,
        *,
        vision_embeds=None,
        target_sizes: list[list[int]] | None = None,
    ) -> np.ndarray:
        import torch

        processor, model = self._get_model()
        h, w = int(image.height), int(image.width)

        if vision_embeds is None:
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            inputs = _move_batch_to_device(inputs, torch.device(self.device))
            with torch.no_grad():
                outputs = model(**inputs)
            original_sizes = inputs.get("original_sizes") if hasattr(inputs, "get") else None
            sizes = original_sizes.tolist() if hasattr(original_sizes, "tolist") else [[h, w]]
        else:
            text_inputs = processor(text=prompt, return_tensors="pt")
            text_inputs = _move_batch_to_device(text_inputs, torch.device(self.device))
            with torch.no_grad():
                outputs = model(vision_embeds=vision_embeds, **text_inputs)
            sizes = target_sizes if target_sizes is not None else [[h, w]]

        processed = processor.post_process_instance_segmentation(
            outputs=outputs,
            threshold=SAM3_INSTANCE_THRESHOLD,
            mask_threshold=SAM3_MASK_THRESHOLD,
            target_sizes=sizes,
        )
        if not processed or processed[0] is None:
            return np.zeros((h, w), dtype=np.uint8)

        mask_items = _to_mask_list(processed[0].get("masks", []))
        if not mask_items:
            return np.zeros((h, w), dtype=np.uint8)

        merged = np.zeros((h, w), dtype=np.uint8)
        for raw in mask_items:
            merged = np.maximum(merged, _to_binary(raw, h, w))
        return merged

    def _infer_mask(self, image: Image.Image) -> np.ndarray:
        import torch

        processor, model = self._get_model()
        h, w = int(image.height), int(image.width)

        # Reuse vision embeddings across prompt sweeps when available.
        vision_embeds = None
        target_sizes: list[list[int]] = [[h, w]]
        try:
            img_inputs = processor(images=image, return_tensors="pt")
            img_inputs = _move_batch_to_device(img_inputs, torch.device(self.device))
            original_sizes = img_inputs.get("original_sizes") if hasattr(img_inputs, "get") else None
            if hasattr(original_sizes, "tolist"):
                target_sizes = original_sizes.tolist()
            if hasattr(model, "get_vision_features"):
                pixel_values = img_inputs.get("pixel_values") if hasattr(img_inputs, "get") else None
                if pixel_values is None and hasattr(img_inputs, "pixel_values"):
                    pixel_values = img_inputs.pixel_values
                if pixel_values is not None:
                    with torch.no_grad():
                        vision_embeds = model.get_vision_features(pixel_values=pixel_values)
        except Exception:
            vision_embeds = None

        def _prompt_union(prompts: list[str], *, cached_vision, cached_target_sizes) -> np.ndarray:
            merged = np.zeros((h, w), dtype=np.uint8)
            for prompt in prompts:
                pm = self._run_prompt_mask(
                    image=image,
                    prompt=prompt,
                    vision_embeds=cached_vision,
                    target_sizes=cached_target_sizes,
                )
                merged = np.maximum(merged, pm)
            return merged

        pos_mask = _prompt_union(
            self.positive_prompts,
            cached_vision=vision_embeds,
            cached_target_sizes=target_sizes,
        )
        neg_mask = _prompt_union(
            self.negative_prompts,
            cached_vision=vision_embeds,
            cached_target_sizes=target_sizes,
        )

        final = np.where((pos_mask > 0) & (neg_mask == 0), 255, 0).astype(np.uint8)
        if np.count_nonzero(final) == 0 and np.count_nonzero(pos_mask) > 0:
            final = pos_mask

        return _clean_mask_binary(
            final,
            open_kernel_size=SAM3_CLEANUP_OPEN_KERNEL,
            close_kernel_size=SAM3_CLEANUP_CLOSE_KERNEL,
            blur_sigma=SAM3_CLEANUP_BLUR_SIGMA,
        )

    def _masked_rgb(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = rgb.copy()
        out[mask == 0] = self.background_value
        return out

    def _mask_crop(self, rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return rgb
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        mx = int(round(float(bw) * self.crop_margin_frac))
        my = int(round(float(bh) * self.crop_margin_frac))
        cx0 = max(0, x0 - mx)
        cy0 = max(0, y0 - my)
        cx1 = min(w - 1, x1 + mx)
        cy1 = min(h - 1, y1 + my)
        return rgb[cy0 : cy1 + 1, cx0 : cx1 + 1]

    def __call__(self, img: Image.Image) -> Image.Image:
        if not isinstance(img, Image.Image):
            return img

        pil = img.convert("RGB")
        rgb = np.asarray(pil, dtype=np.uint8)
        mask = self._infer_mask(pil)
        if float(np.count_nonzero(mask)) / float(max(1, mask.size)) < self.min_mask_area_ratio:
            return img
        if self.variant == "masked_rgb":
            out = self._masked_rgb(rgb, mask)
            if self.square_pad and self.crop_before_square_pad:
                # Keep subject scale large for square outputs: crop to mask before padding.
                out = self._mask_crop(out, mask)
        else:
            out = self._mask_crop(rgb, mask)
        if self.square_pad:
            out = _pad_square_rgb(out, fill_value=self.background_value)
        return Image.fromarray(out)


def build_segment_pre_transform(
    *,
    enabled: bool = False,
    cfg: PreprocessingConfig | None = None,
    variant: str = "masked_rgb",
    runtime_device: str | None = None,
    backend_override: str | None = None,
    square_pad: bool = False,
    crop_before_square_pad: bool = True,
    dataset_name: str | None = None,
) -> Callable | None:
    if not enabled:
        return None
    if cfg is None:
        raise ValueError("cfg is required when enabled=True")

    backend_raw = backend_override if backend_override is not None else cfg.seg_backend
    backend = str(backend_raw).strip().lower()

    if backend in {"yolo", "ultralytics"}:
        weights = _resolve_path(cfg.seg_weights or DEFAULT_SEG_WEIGHTS)
        if not weights.exists():
            raise FileNotFoundError(
                f"segmentation weights not found: {weights}. Set preprocessing.seg_weights in your config."
            )
        device = _resolve_yolo_device(runtime_device=runtime_device, explicit_device=str(cfg.seg_device))
        return YoloSegmentPreTransform(
            weights_path=weights,
            variant=variant,
            conf=float(cfg.seg_conf),
            iou=float(cfg.seg_iou),
            imgsz=int(cfg.seg_imgsz),
            device=device,
            background_value=int(cfg.seg_background_value),
            crop_margin_frac=float(cfg.seg_crop_margin_frac),
            min_mask_area_ratio=float(cfg.seg_min_mask_area_ratio),
            square_pad=bool(square_pad),
            crop_before_square_pad=bool(crop_before_square_pad),
        )

    if backend in {"sam3", "sam"}:
        device = _resolve_torch_device(runtime_device=runtime_device, explicit_device=str(cfg.seg_device))
        return Sam3SegmentPreTransform(
            variant=variant,
            device=device,
            background_value=int(cfg.seg_background_value),
            crop_margin_frac=float(cfg.seg_crop_margin_frac),
            min_mask_area_ratio=float(cfg.seg_min_mask_area_ratio),
            square_pad=bool(square_pad),
            crop_before_square_pad=bool(crop_before_square_pad),
            model_id=str(getattr(cfg, "sam3_model_id", DEFAULT_SAM3_MODEL_ID) or DEFAULT_SAM3_MODEL_ID),
            dataset_name=dataset_name,
        )

    raise ValueError(
        f"Unsupported preprocessing.seg_backend '{backend_raw}'. "
        "Supported backends: yolo, sam3."
    )
