from __future__ import annotations

from dataclasses import dataclass
import time
from datetime import datetime

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from .config import LocalConfig
from .data import make_image_dataset
from .preprocess import compose_image_transforms


def _log(message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}", flush=True)


@dataclass
class KorniaChannelSpec:
    name: str
    extractor_type: str
    matcher_type: str


class KorniaLocalChannel:
    def __init__(self, spec: KorniaChannelSpec, num_features: int, resize_long_edge: int, device: str):
        import kornia.feature as KF

        self.spec = spec
        self.num_features = num_features
        self.resize_long_edge = resize_long_edge
        self.device = device
        self._kf = KF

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

    def _extract_single(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
        import kornia

        img = self._resize_if_needed(img)
        dev = torch.device(self.device)
        batched = img.unsqueeze(0).to(dev)

        with torch.inference_mode():
            if self.spec.extractor_type == "keynet":
                gray = kornia.color.rgb_to_grayscale(batched) if batched.shape[1] == 3 else batched
                gray = self._ensure_min_side(gray, min_side=16)
                lafs, _, desc = self.extractor(gray)
                return lafs, desc, tuple(int(x) for x in gray.shape[2:])

            if batched.shape[1] == 1:
                batched = batched.repeat(1, 3, 1, 1)
            # Pretrained DISK U-Net expects H and W to be divisible by 16.
            batched = self._pad_to_multiple(batched, multiple=16)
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
            return lafs, desc.unsqueeze(0), tuple(int(x) for x in batched.shape[2:])

    def extract_all(self, dataset) -> None:
        self._cache.clear()
        n_failed = 0
        first_error: Exception | None = None
        dev = torch.device(self.device)
        for idx in range(len(dataset)):
            img, _ = dataset[idx]
            if isinstance(img, Image.Image):
                img = T.ToTensor()(img)
            try:
                self._cache[idx] = self._extract_single(img)
            except Exception as exc:
                n_failed += 1
                if first_error is None:
                    first_error = exc
                h = int(img.shape[-2]) if img.ndim >= 2 else 1
                w = int(img.shape[-1]) if img.ndim >= 1 else 1
                self._cache[idx] = self._empty_features(dev, (h, w))

        if n_failed:
            _log(
                f"Kornia channel {self.spec.name}: failed extraction on {n_failed}/{len(dataset)} images; "
                "using empty descriptors for failed samples"
            )
            if n_failed == len(dataset) and first_error is not None:
                raise RuntimeError(
                    f"Kornia channel {self.spec.name} failed on every image; aborting instead of silently using zeros"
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
                    hw1=torch.tensor(hw_a, device=a.device),
                    hw2=torch.tensor(hw_b, device=b.device),
                )
            elif self.spec.matcher_type == "smnn":
                _, idxs = self._kf.match_smnn(a, b, th=0.95)
            else:
                raise ValueError(f"Unknown matcher_type: {self.spec.matcher_type}")

        return float(idxs.shape[0])

    def compute_matrix(self, dataset, pairs: list[tuple[int, int]]) -> np.ndarray:
        n = len(dataset)
        mat = np.full((n, n), np.nan, dtype=np.float32)
        np.fill_diagonal(mat, 0.0)

        self.extract_all(dataset)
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

    mapping = {
        "kornia_keynet_adalam": KorniaChannelSpec("kornia_keynet_adalam", "keynet", "adalam"),
        "kornia_keynet_smnn": KorniaChannelSpec("kornia_keynet_smnn", "keynet", "smnn"),
        "kornia_disk_adalam": KorniaChannelSpec("kornia_disk_adalam", "disk", "adalam"),
        "kornia_disk_smnn": KorniaChannelSpec("kornia_disk_smnn", "disk", "smnn"),
    }

    for name in sorted(requested):
        if name not in mapping:
            continue
        out[name] = KorniaLocalChannel(
            spec=mapping[name],
            num_features=cfg.kornia_max_kp,
            resize_long_edge=cfg.local_resize_long_edge,
            device=device,
        )
    return out


def compute_kornia_matrices(
    channels: dict[str, KorniaLocalChannel],
    meta_df,
    root: str,
    pairs: list[tuple[int, int]],
    pre_transform: object | None = None,
) -> dict[str, np.ndarray]:
    if not channels:
        return {}

    tensor_transform = T.Compose([T.ToTensor()])
    ds = make_image_dataset(
        metadata=meta_df,
        root=root,
        transform=compose_image_transforms(pre_transform, tensor_transform),
        load_label=True,
    )
    out: dict[str, np.ndarray] = {}
    for name, channel in channels.items():
        _log(f"Kornia channel start: {name} (pairs={len(pairs)})")
        t0 = time.perf_counter()
        out[name] = channel.compute_matrix(ds, pairs)
        _log(f"Kornia channel done: {name} ({time.perf_counter() - t0:.1f}s)")
    return out
