from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from ..config import LocalConfig
from ..data import make_image_dataset
from ..logging import log as _log
from ..preprocess import compose_image_transforms
from .base import PairwiseMatcher
from .features import match_count_from_indices, match_score_from_stats, summarize_match_stats
from .lightglue import build_kornia_lightglue_matcher


@dataclass
class KorniaChannelSpec:
    name: str
    extractor_type: str
    matcher_type: str
    lightglue_features: str | None = None


class KorniaLocalChannel(PairwiseMatcher):
    def __init__(
        self,
        spec: KorniaChannelSpec,
        num_features: int,
        resize_long_edge: int,
        device: str,
        *,
        score_mode: str = "matches",
        smnn_threshold: float = 0.95,
        adalam_config: dict[str, Any] | None = None,
        lightglue_params: dict[str, Any] | None = None,
        lightglue_compile: bool = False,
        lightglue_compile_mode: str = "reduce-overhead",
        lightglue_compile_static_lengths: tuple[int, ...] = (256, 512, 768, 1024, 1280, 1536),
    ):
        import kornia.feature as KF

        self.spec = spec
        self.num_features = num_features
        self.resize_long_edge = resize_long_edge
        self.device = device
        self.score_mode = str(score_mode)
        self.smnn_threshold = float(smnn_threshold)
        self.adalam_config = dict(adalam_config or {})
        self._kf = KF
        self.matcher = None

        if spec.extractor_type == "keynet":
            self.extractor = KF.KeyNetAffNetHardNet(
                num_features=num_features,
                upright=False,
                device=torch.device(device),
            ).eval()
            self._disk = None
        elif spec.extractor_type == "disk":
            self.extractor = None
            self._disk = KF.DISK.from_pretrained("depth").to(device).eval()
        else:
            raise ValueError(f"Unknown extractor_type: {spec.extractor_type}")

        if spec.matcher_type == "lightglue":
            if not spec.lightglue_features:
                raise ValueError(
                    f"Channel {spec.name} uses matcher_type='lightglue' but does not define "
                    "spec.lightglue_features"
                )
            self.matcher = build_kornia_lightglue_matcher(
                spec.lightglue_features,
                device=device,
                params=lightglue_params,
                compile_enabled=bool(lightglue_compile),
                compile_mode=str(lightglue_compile_mode),
                compile_static_lengths=lightglue_compile_static_lengths,
            )

        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, tuple[int, int]]] = {}

    @staticmethod
    def _empty_features(device: torch.device, hw: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        lafs = torch.zeros(1, 0, 2, 3, device=device, dtype=torch.float32)
        # HardNet- and DISK-style local descriptors are 128-D.
        desc = torch.zeros(1, 0, 128, device=device, dtype=torch.float32)
        return lafs, desc, hw

    def _resize_if_needed(self, img: torch.Tensor) -> torch.Tensor:
        _, h, w = img.shape
        if max(h, w) <= self.resize_long_edge:
            return img
        scale = self.resize_long_edge / max(h, w)
        new_h = max(1, int(h * scale))
        new_w = max(1, int(w * scale))
        return T.Resize((new_h, new_w))(img)

    @staticmethod
    def _pad_to_multiple(batched: torch.Tensor, multiple: int) -> torch.Tensor:
        """Pad only right/bottom so keypoint coordinates stay in the same frame."""
        _, _, h, w = batched.shape
        pad_h = (-h) % multiple
        pad_w = (-w) % multiple
        if pad_h == 0 and pad_w == 0:
            return batched
        return torch.nn.functional.pad(batched, (0, pad_w, 0, pad_h), mode="replicate")

    @staticmethod
    def _ensure_min_side(batched: torch.Tensor, min_side: int) -> torch.Tensor:
        """Upscale tiny inputs so Kornia keypoint extractors do not fail on padding."""
        _, _, h, w = batched.shape
        if h >= min_side and w >= min_side:
            return batched
        scale = max(min_side / max(h, 1), min_side / max(w, 1))
        new_h = max(min_side, int(round(h * scale)))
        new_w = max(min_side, int(round(w * scale)))
        return torch.nn.functional.interpolate(
            batched,
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        )

    @staticmethod
    def _resize_mask(mask_u8: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
        h, w = int(hw[0]), int(hw[1])
        if mask_u8.shape == (h, w):
            return np.where(mask_u8 > 0, 255, 0).astype(np.uint8)
        resized = cv2.resize(
            mask_u8.astype(np.uint8),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )
        return np.where(resized > 0, 255, 0).astype(np.uint8)

    @staticmethod
    def _filter_lafs_desc_by_mask(
        lafs: torch.Tensor,
        desc: torch.Tensor,
        mask_u8: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if lafs.numel() == 0 or desc.numel() == 0:
            return lafs, desc
        m = np.where(mask_u8 > 0, 1, 0).astype(np.uint8)
        h, w = int(m.shape[0]), int(m.shape[1])
        x = torch.round(lafs[0, :, 0, 2]).detach().cpu().numpy().astype(np.int64)
        y = torch.round(lafs[0, :, 1, 2]).detach().cpu().numpy().astype(np.int64)
        valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        keep = np.zeros((len(x),), dtype=bool)
        keep[valid] = m[y[valid], x[valid]] > 0
        keep_idx = np.where(keep)[0]
        if keep_idx.size == 0:
            dev = lafs.device
            empty_lafs = torch.zeros(1, 0, 2, 3, device=dev, dtype=torch.float32)
            d = int(desc.shape[-1]) if desc.dim() >= 2 else 128
            empty_desc = torch.zeros(1, 0, d, device=dev, dtype=torch.float32)
            return empty_lafs, empty_desc
        idx_t = torch.from_numpy(keep_idx).to(lafs.device)
        return lafs.index_select(1, idx_t), desc.index_select(1, idx_t)

    def _extract_single(
        self,
        img: torch.Tensor,
        *,
        spot_mask_u8: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        import kornia

        mask = None if spot_mask_u8 is None else np.asarray(spot_mask_u8, dtype=np.uint8)
        img = self._resize_if_needed(img)
        if mask is not None:
            mask = self._resize_mask(mask, (int(img.shape[1]), int(img.shape[2])))
        dev = torch.device(self.device)
        batched = img.unsqueeze(0).to(dev)

        with torch.inference_mode():
            if self.spec.extractor_type == "keynet":
                gray = kornia.color.rgb_to_grayscale(batched) if batched.shape[1] == 3 else batched
                gray = self._ensure_min_side(gray, min_side=16)
                mask_t = None
                if mask is not None:
                    mask = self._resize_mask(mask, (int(gray.shape[2]), int(gray.shape[3])))
                    mask_t = torch.from_numpy((mask > 0).astype(np.float32)).to(dev).unsqueeze(0).unsqueeze(0)
                try:
                    lafs, _, desc = self.extractor(gray, mask=mask_t)
                except TypeError:
                    lafs, _, desc = self.extractor(gray)
                if mask is not None:
                    lafs, desc = self._filter_lafs_desc_by_mask(lafs, desc, mask)
                return lafs, desc, tuple(int(x) for x in gray.shape[2:])

            if batched.shape[1] == 1:
                batched = batched.repeat(1, 3, 1, 1)
            # Pretrained DISK U-Net expects H and W to be divisible by 16.
            batched = self._pad_to_multiple(batched, multiple=16)
            if mask is not None:
                mask = self._resize_mask(mask, (int(batched.shape[2]), int(batched.shape[3])))
            try:
                feats = self._disk(batched, n=int(self.num_features))[0]
            except TypeError:
                feats = self._disk(batched)[0]
            kps = feats.keypoints
            desc = feats.descriptors
            n = kps.shape[0]
            lafs = torch.zeros(1, n, 2, 3, device=dev)
            lafs[0, :, 0, 0] = 1.0
            lafs[0, :, 1, 1] = 1.0
            lafs[0, :, 0, 2] = kps[:, 0]
            lafs[0, :, 1, 2] = kps[:, 1]
            desc_out = desc.unsqueeze(0)
            if mask is not None:
                lafs, desc_out = self._filter_lafs_desc_by_mask(lafs, desc_out, mask)
            return lafs, desc_out, tuple(int(x) for x in batched.shape[2:])

    def extract_all(self, dataset, *, spot_masks: list[np.ndarray] | None = None) -> None:
        self._cache.clear()
        n_failed = 0
        first_error: Exception | None = None
        dev = torch.device(self.device)
        for idx in range(len(dataset)):
            img, _ = dataset[idx]
            if isinstance(img, Image.Image):
                img = T.ToTensor()(img)
            spot_mask = None
            if spot_masks is not None:
                spot_mask = spot_masks[idx]
            try:
                self._cache[idx] = self._extract_single(img, spot_mask_u8=spot_mask)
            except Exception as exc:
                n_failed += 1
                if first_error is None:
                    first_error = exc
                h = int(img.shape[-2]) if img.ndim >= 2 else 1
                w = int(img.shape[-1]) if img.ndim >= 1 else 1
                self._cache[idx] = self._empty_features(dev, (h, w))

        if n_failed:
            fail_rate = n_failed / max(1, len(dataset))
            _log(
                f"Kornia channel {self.spec.name}: failed extraction on {n_failed}/{len(dataset)} images "
                f"({fail_rate:.0%}); using empty descriptors for failed samples"
            )
            if fail_rate > 0.2 and first_error is not None:
                raise RuntimeError(
                    f"Kornia channel {self.spec.name} failed on {n_failed}/{len(dataset)} images "
                    f"({fail_rate:.0%} > 20% threshold); aborting to avoid garbage similarity scores"
                ) from first_error

    def score_pair(self, i: int, j: int) -> float:
        lafs_a, desc_a, hw_a = self._cache[i]
        lafs_b, desc_b, hw_b = self._cache[j]

        a = desc_a[0] if desc_a.dim() == 3 else desc_a
        b = desc_b[0] if desc_b.dim() == 3 else desc_b
        if a.shape[0] < 2 or b.shape[0] < 2:
            return 0.0

        with torch.inference_mode():
            if self.spec.matcher_type == "adalam":
                _, idxs = self._kf.match_adalam(
                    a,
                    b,
                    lafs_a,
                    lafs_b,
                    config=self.adalam_config,
                    hw1=(int(hw_a[0]), int(hw_a[1])),
                    hw2=(int(hw_b[0]), int(hw_b[1])),
                )
            elif self.spec.matcher_type == "smnn":
                _, idxs = self._kf.match_smnn(a, b, th=self.smnn_threshold)
            elif self.spec.matcher_type == "lightglue":
                if self.matcher is None:
                    raise RuntimeError(
                        f"Kornia channel {self.spec.name} is missing a LightGlue matcher instance"
                    )
                _, idxs = self.matcher(
                    a,
                    b,
                    lafs_a,
                    lafs_b,
                    hw1=(int(hw_a[0]), int(hw_a[1])),
                    hw2=(int(hw_b[0]), int(hw_b[1])),
                )
            else:
                raise ValueError(f"Unknown matcher_type: {self.spec.matcher_type}")

        stats = summarize_match_stats(
            num_matches=match_count_from_indices(idxs),
            n_features_a=int(a.shape[0]),
            n_features_b=int(b.shape[0]),
            num_inliers=None,
        )
        return match_score_from_stats(stats, mode=self.score_mode)

    def compute_matrix(
        self,
        dataset,
        pairs: list[tuple[int, int]],
        *,
        spot_masks: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        n = len(dataset)
        mat = np.full((n, n), np.nan, dtype=np.float32)
        np.fill_diagonal(mat, 0.0)

        self.extract_all(dataset, spot_masks=spot_masks)
        n_errors = 0
        first_error: Exception | None = None
        for i, j in pairs:
            if np.isfinite(mat[i, j]):
                continue
            try:
                score = self.score_pair(i, j)
            except Exception as exc:
                n_errors += 1
                if first_error is None:
                    first_error = exc
                score = 0.0
            mat[i, j] = score
            mat[j, i] = score

        if n_errors:
            _log(
                f"Kornia channel {self.spec.name}: {n_errors}/{len(pairs)} pair scores failed; "
                "filled with 0.0"
            )
            if n_errors == len(pairs) and first_error is not None:
                raise RuntimeError(
                    f"Kornia channel {self.spec.name} failed on every pair; aborting instead of silently using zeros"
                ) from first_error

        return mat


def build_kornia_channels(cfg: LocalConfig, device: str) -> dict[str, KorniaLocalChannel]:
    requested = set(cfg.kornia_channels)
    out: dict[str, KorniaLocalChannel] = {}
    lightglue_params: dict[str, Any] = {
        "depth_confidence": float(cfg.kornia.lightglue_depth_confidence),
        "width_confidence": float(cfg.kornia.lightglue_width_confidence),
        "filter_threshold": float(cfg.kornia.lightglue_filter_threshold),
        "flash": bool(cfg.kornia.lightglue_flash),
        "mp": bool(cfg.kornia.lightglue_mp),
    }
    if cfg.kornia.lightglue_n_layers is not None:
        lightglue_params["n_layers"] = int(cfg.kornia.lightglue_n_layers)
    adalam_config: dict[str, Any] = {
        "area_ratio": float(cfg.kornia.adalam_area_ratio),
        "search_expansion": int(cfg.kornia.adalam_search_expansion),
        "ransac_iters": int(cfg.kornia.adalam_ransac_iters),
        "min_inliers": int(cfg.kornia.adalam_min_inliers),
        "min_confidence": int(cfg.kornia.adalam_min_confidence),
        "orientation_difference_threshold": float(cfg.kornia.adalam_orientation_difference_threshold),
        "scale_rate_threshold": float(cfg.kornia.adalam_scale_rate_threshold),
        "detected_scale_rate_threshold": float(cfg.kornia.adalam_detected_scale_rate_threshold),
        "refit": bool(cfg.kornia.adalam_refit),
        "force_seed_mnn": bool(cfg.kornia.adalam_force_seed_mnn),
        "device": torch.device(device),
    }

    mapping = {
        "kornia_keynet_adalam": KorniaChannelSpec("kornia_keynet_adalam", "keynet", "adalam"),
        "kornia_keynet_smnn": KorniaChannelSpec("kornia_keynet_smnn", "keynet", "smnn"),
        "kornia_disk_adalam": KorniaChannelSpec("kornia_disk_adalam", "disk", "adalam"),
        "kornia_disk_smnn": KorniaChannelSpec("kornia_disk_smnn", "disk", "smnn"),
        "kornia_disk_lg": KorniaChannelSpec(
            "kornia_disk_lg",
            "disk",
            "lightglue",
            lightglue_features="disk",
        ),
    }

    for name in sorted(requested):
        if name not in mapping:
            continue
        out[name] = KorniaLocalChannel(
            spec=mapping[name],
            num_features=cfg.kornia_max_kp,
            resize_long_edge=cfg.local_resize_long_edge,
            device=device,
            score_mode=cfg.match_score_mode,
            smnn_threshold=cfg.kornia.smnn_threshold,
            adalam_config=adalam_config if mapping[name].matcher_type == "adalam" else None,
            lightglue_params=lightglue_params if mapping[name].matcher_type == "lightglue" else None,
            lightglue_compile=bool(cfg.kornia.lightglue_compile),
            lightglue_compile_mode=str(cfg.kornia.lightglue_compile_mode),
            lightglue_compile_static_lengths=tuple(int(x) for x in cfg.kornia.lightglue_compile_static_lengths),
        )
    return out


def compute_kornia_matrices(
    channels: dict[str, KorniaLocalChannel],
    meta_df,
    root: str,
    pairs: list[tuple[int, int]],
    pre_transform: object | None = None,
    row_transform: object | None = None,
    *,
    spot_masks_fullres: list[np.ndarray] | None = None,
    spot_channel_names: set[str] | None = None,
) -> dict[str, np.ndarray]:
    if not channels:
        return {}

    tensor_transform = T.Compose([T.ToTensor()])
    ds = make_image_dataset(
        metadata=meta_df,
        root=root,
        transform=compose_image_transforms(pre_transform, tensor_transform),
        load_label=True,
        row_transform=row_transform,
    )
    out: dict[str, np.ndarray] = {}
    spot_names = set(spot_channel_names or set())
    for name, channel in channels.items():
        _log(f"Kornia channel start: {name} (pairs={len(pairs)})")
        t0 = time.perf_counter()
        masks = spot_masks_fullres if name in spot_names else None
        out[name] = channel.compute_matrix(ds, pairs, spot_masks=masks)
        _log(f"Kornia channel done: {name} ({time.perf_counter() - t0:.1f}s)")
    return out


__all__ = [
    "KorniaChannelSpec",
    "KorniaLocalChannel",
    "build_kornia_channels",
    "compute_kornia_matrices",
]
