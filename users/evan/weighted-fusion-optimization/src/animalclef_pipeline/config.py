from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class ExperimentConfig:
    name: str = "000-template"
    seed: int = 42


@dataclass
class DataConfig:
    root_dir: str = "~/scratch/animalclef2026"
    datasets: list[str] = field(default_factory=list)
    calib_max_per_id: int = 4
    calib_max_total: int = 180
    val_max_per_id: int = 6
    val_max_total: int = 320
    dataset_caps: dict[str, dict[str, int]] = field(default_factory=dict)

    def caps_for_dataset(self, dataset_name: str) -> "DatasetSamplingCaps":
        caps = DatasetSamplingCaps(
            calib_max_per_id=self.calib_max_per_id,
            calib_max_total=self.calib_max_total,
            val_max_per_id=self.val_max_per_id,
            val_max_total=self.val_max_total,
        )
        override = self.dataset_caps.get(dataset_name, {}) or {}
        valid_keys = {f.name for f in fields(DatasetSamplingCaps)}
        for key, value in override.items():
            if key in valid_keys and value is not None:
                setattr(caps, key, int(value))
        return caps


@dataclass
class DatasetSamplingCaps:
    calib_max_per_id: int
    calib_max_total: int
    val_max_per_id: int
    val_max_total: int


@dataclass
class PreprocessingConfig:
    default_mode: str = "none"
    dataset_modes: dict[str, str] = field(default_factory=dict)
    black_threshold: int = 8
    black_padding: int = 0


@dataclass
class GlobalConfig:
    primary_model: str = "miewid-msv3"
    secondary_model: str | None = None
    tta_hflip: bool = False
    miew_model_tag: str = "conservationxlabs/miewid-msv3"
    miew_image_size: int = 440
    mega_model_name: str = "hf-hub:BVRA/MegaDescriptor-L-384"
    mega_image_size: int = 384
    batch_size: int = 64
    num_workers: int = 4


@dataclass
class RetrievalConfig:
    k: int = 200
    b: int = 50
    mutual_knn: bool = True


@dataclass
class LocalConfig:
    wildlife_tools_channels: list[str] = field(
        default_factory=lambda: [
            "wt_superpoint_lg",
            "wt_aliked_lg",
            "wt_disk_lg",
        ]
    )
    kornia_channels: list[str] = field(
        default_factory=lambda: [
            "kornia_keynet_adalam",
            "kornia_disk_adalam",
        ]
    )
    enable_loftr: bool = False
    local_resize_long_edge: int = 512
    local_max_kp: int = 1024
    kornia_max_kp: int = 2048
    pair_batch_size: int = 256
    pair_num_workers: int = 4
    use_ransac_collector: bool = False
    count_thresholds: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])


@dataclass
class CalibrationConfig:
    method: str = "isotonic"
    positive_pairs_per_id: int = 8
    hard_negative_ratio: float = 0.65
    min_pairs_per_channel: int = 50


@dataclass
class FusionConfig:
    method: str = "powell_linear"
    use_connectivity_in_objective: bool = True
    optimize_alpha: bool = True
    alpha_initial: float = 0.50
    alpha_min: float = 0.05
    alpha_max: float = 0.95
    weight_floor: float = 0.01
    entropy_reg: float = 0.005
    num_restarts: int = 2


@dataclass
class ClusteringConfig:
    agglo_threshold_grid: list[float] = field(
        default_factory=lambda: np.linspace(0.10, 0.90, 33).round(4).tolist()
    )


@dataclass
class RuntimeConfig:
    device: str = "cuda"


@dataclass
class LoggingConfig:
    save_dir: str = "./artifacts"
    wandb_project: str | None = None


@dataclass
class PipelineConfig:
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    global_: GlobalConfig = field(default_factory=GlobalConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    local: LocalConfig = field(default_factory=LocalConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def resolve_paths(self) -> None:
        self.data.root_dir = str(Path(self.data.root_dir).expanduser())
        self.logging.save_dir = str(Path(self.logging.save_dir).expanduser())

    @property
    def global_model(self) -> GlobalConfig:
        return self.global_

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["global"] = out.pop("global_")
        return out


def _update_dataclass(dc_obj: Any, patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if not hasattr(dc_obj, key):
            continue
        current = getattr(dc_obj, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(dc_obj, key, value)


def load_config(path: str | Path) -> PipelineConfig:
    cfg = PipelineConfig()
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    translated = dict(data)
    if "global" in translated and "global_" not in translated:
        translated["global_"] = translated.pop("global")

    _update_dataclass(cfg, translated)

    if cfg.runtime.device == "cuda":
        try:
            import torch

            if not torch.cuda.is_available():
                cfg.runtime.device = "cpu"
        except Exception:
            cfg.runtime.device = "cpu"

    cfg.resolve_paths()
    return cfg
