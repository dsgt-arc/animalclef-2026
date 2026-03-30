from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import importlib.util
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ExperimentConfig:
    name: str = "000-template"
    seed: int = 42


@dataclass
class DataConfig:
    root_dir: str = "~/scratch/animalclef2026"
    datasets: list[str] = field(default_factory=list)
    split_strategy: str = "identity_group_kfold"  # {"identity_group_kfold", "single_holdout"}
    cv_n_splits: int = 5
    cv_fold_index: int = 0
    cv_seed: int | None = None
    nested_tuning: bool = False
    inner_cv_n_splits: int = 3
    inner_cv_fold_index: int = 0
    inner_cv_seed: int | None = None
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
class OrientationCanonicalizationConfig:
    enabled: bool = False
    datasets: list[str] = field(default_factory=lambda: ["SalamanderID2025"])
    strategy: str = "metadata_label_rotation"  # {"metadata_label_rotation"}
    canonical_target: str = "top"  # {"top", "right", "bottom", "left"}
    apply_to_global: bool = True
    apply_to_local: bool = True
    fallback_mode: str = "passthrough"  # {"passthrough", "error"}


@dataclass
class PreprocessingConfig:
    default_mode: str = "none"
    dataset_modes: dict[str, str] = field(default_factory=dict)
    black_threshold: int = 8
    black_padding: int = 0
    seg_backend: str = "yolo"  # {"yolo", "sam3"}
    sam3_model_id: str = "facebook/sam3"
    seg_weights: str | None = None
    seg_imgsz: int = 640
    seg_conf: float = 0.25
    seg_iou: float = 0.60
    seg_device: str = ""
    seg_background_value: int = 0
    seg_crop_margin_frac: float = 0.08
    seg_min_mask_area_ratio: float = 0.0005
    multiview_modes: list[str] = field(default_factory=list)
    multiview_pool: str = "average"  # {"average", "max"}
    orientation: OrientationCanonicalizationConfig = field(default_factory=OrientationCanonicalizationConfig)


@dataclass
class GlobalConfig:
    primary_model: str = "miewid-msv3"
    secondary_model: str | None = None
    tta_hflip: bool = False
    tta_vflip: bool = False
    resize_mode: str = "stretch"  # {"stretch", "pad"}
    resize_pad_fill: int = 0
    miew_model_tag: str = "conservationxlabs/miewid-msv3"
    miew_image_size: int = 440
    mega_model_name: str = "hf-hub:BVRA/MegaDescriptor-L-384"
    mega_image_size: int = 384
    batch_size: int = 64
    num_workers: int = 4


@dataclass
class RetrievalRerankConfig:
    method: str = "none"  # {"none", "k_reciprocal_jaccard"}
    k1: int = 20
    k2: int = 6
    lambda_value: float = 0.3


@dataclass
class RetrievalConfig:
    k: int = 200
    b: int = 50
    mutual_knn: bool = True
    rerank: RetrievalRerankConfig = field(default_factory=RetrievalRerankConfig)


@dataclass
class GatingConfig:
    enabled: bool = False
    low_threshold: float = 0.15
    high_threshold: float = 0.85


@dataclass
class SalamanderSpotConfig:
    enabled: bool = False
    datasets: list[str] = field(default_factory=lambda: ["SalamanderID2025"])
    sam3_model_id: str = "facebook/sam3"
    body_prompt: str = "salamander"
    spot_prompt: str = "yellow spots"
    body_instance_threshold: float = 0.5
    body_mask_threshold: float = 0.5
    spot_instance_threshold: float = 0.4
    spot_mask_threshold: float = 0.4
    body_open_kernel: int = 5
    body_close_kernel: int = 7
    body_blur_sigma: float = 3.0
    spot_open_kernel: int = 3
    spot_close_kernel: int = 5
    spot_blur_sigma: float = 0.0
    spot_min_area_ratio: float = 0.0002
    spot_max_area_ratio: float = 0.05
    spot_max_count: int = 80
    geom_pair_dim: int = 128
    geom_edge_dim: int = 96
    cache_enabled: bool = True
    cache_subdir: str = "spot_cache"
    local_mask_mode: str = "spot"  # {"spot", "body"}
    run_spot_geometry: bool = True
    geometry_channels: list[str] = field(default_factory=lambda: ["spot_constellation", "spot_delaunay"])
    run_spot_masked_wildlife: bool = True
    run_spot_masked_kornia: bool = True


@dataclass
class KorniaMatcherConfig:
    lightglue_depth_confidence: float = 0.95
    lightglue_width_confidence: float = 0.99
    lightglue_filter_threshold: float = 0.10
    lightglue_flash: bool = True
    lightglue_mp: bool = False
    lightglue_n_layers: int | None = None
    lightglue_compile: bool = False
    lightglue_compile_mode: str = "reduce-overhead"
    lightglue_compile_static_lengths: list[int] = field(
        default_factory=lambda: [256, 512, 768, 1024, 1280, 1536]
    )
    smnn_threshold: float = 0.95
    adalam_area_ratio: float = 100.0
    adalam_search_expansion: int = 4
    adalam_ransac_iters: int = 128
    adalam_min_inliers: int = 6
    adalam_min_confidence: int = 200
    adalam_orientation_difference_threshold: float = 30.0
    adalam_scale_rate_threshold: float = 1.5
    adalam_detected_scale_rate_threshold: float = 5.0
    adalam_refit: bool = True
    adalam_force_seed_mnn: bool = True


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
    count_thresholds: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    confidence_features: list[str] = field(default_factory=list)
    match_score_mode: str = "matches"  # {"matches", "match_ratio"}
    skip_matching: bool = False
    kornia: KorniaMatcherConfig = field(default_factory=KorniaMatcherConfig)
    gating: GatingConfig = field(default_factory=GatingConfig)
    salamander_spot: SalamanderSpotConfig = field(default_factory=SalamanderSpotConfig)


@dataclass
class CalibrationConfig:
    method: str = "isotonic"
    positive_pairs_per_id: int = 8
    hard_negative_ratio: float = 0.65
    min_pairs_per_channel: int = 50


@dataclass
class FusionConfig:
    method: str = "linear"
    optimizer: str | None = "powell"  # {"powell", "random_dirichlet", "differential_evolution"}
    uncalibrated_local_normalization: str = "none"  # {"none", "minmax", "rank"}
    use_connectivity_in_objective: bool = True
    optimize_alpha: bool = True
    alpha_initial: float = 0.50
    alpha_min: float = 0.05
    alpha_max: float = 0.95
    weight_floor: float = 0.01
    entropy_reg: float = 0.005
    num_restarts: int = 2
    random_search_samples: int = 128
    de_maxiter: int = 40
    de_popsize: int = 12
    de_polish: bool = False
    logistic_c: float = 1.0
    logistic_max_iter: int = 1000
    logistic_class_weight: str | None = "balanced"
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.9
    xgb_colsample_bytree: float = 0.9
    xgb_reg_lambda: float = 1.0


@dataclass
class ClusteringConfig:
    method: str = "agglo"  # {"agglo", "components", "hdbscan", "leiden"}
    agglo_threshold_grid: list[float] = field(
        default_factory=lambda: [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    )
    components_threshold_grid: list[float] = field(
        default_factory=lambda: [0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
    )
    hdbscan_min_cluster_size_grid: list[int] = field(default_factory=lambda: [3, 5, 8, 12, 16])
    hdbscan_min_samples_grid: list[int | None] = field(default_factory=lambda: [None, 2, 4, 8])
    hdbscan_cluster_selection_methods: list[str] = field(default_factory=lambda: ["eom", "leaf"])
    hdbscan_allow_single_cluster: bool = False
    leiden_resolution_grid: list[float] = field(default_factory=lambda: [0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    leiden_objective_function: str = "modularity"
    leiden_n_iterations: int = 2
    leiden_beta: float = 0.01
    leiden_use_connectivity_graph: bool = True
    leiden_min_edge_weight: float = 0.0


@dataclass
class RuntimeConfig:
    device: str = "cuda"


@dataclass
class LoggingConfig:
    save_dir: str = "./artifacts"
    wandb_project: str | None = None


SUPPORTED_WILDLIFE_TOOLS_CHANNELS = {
    "wt_superpoint_lg",
    "wt_aliked_lg",
    "wt_disk_lg",
    "wt_sift_lg",
    "wt_loftr",
}

SUPPORTED_KORNIA_CHANNELS = {
    "kornia_keynet_adalam",
    "kornia_keynet_smnn",
    "kornia_disk_adalam",
    "kornia_disk_smnn",
    "kornia_disk_lg",
}

LEGACY_FUSION_METHOD_TO_OPTIMIZER = {
    "powell_linear": "powell",
}

SUPPORTED_FUSION_METHODS = {
    "linear",
    "powell_linear",
    "equal_average",
    "wildfusion_average",
    "logistic",
    "xgboost",
}

SUPPORTED_LINEAR_FUSION_OPTIMIZERS = {
    "powell",
    "random_dirichlet",
    "differential_evolution",
}


def normalize_fusion_method(method: str) -> str:
    value = str(method).strip().lower()
    if value == "powell_linear":
        return "linear"
    return value


def resolve_fusion_method_optimizer(method: str, optimizer: str | None) -> tuple[str, str | None]:
    raw_method = str(method).strip().lower()
    raw_optimizer = str(optimizer).strip().lower() if optimizer is not None else None

    if raw_method in LEGACY_FUSION_METHOD_TO_OPTIMIZER:
        forced_optimizer = LEGACY_FUSION_METHOD_TO_OPTIMIZER[raw_method]
        if raw_optimizer not in {None, "", forced_optimizer}:
            raise ValueError(
                "fusion.optimizer conflicts with legacy fusion.method alias "
                f"{method!r}: expected {forced_optimizer!r}, got {optimizer!r}"
            )
        return "linear", forced_optimizer

    normalized_method = normalize_fusion_method(raw_method)
    if normalized_method == "linear":
        if raw_optimizer in {None, ""}:
            raw_optimizer = "powell"
        return normalized_method, raw_optimizer
    return normalized_method, raw_optimizer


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
        if self.preprocessing.seg_weights:
            self.preprocessing.seg_weights = str(Path(self.preprocessing.seg_weights).expanduser())

    @property
    def global_model(self) -> GlobalConfig:
        return self.global_

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["global"] = out.pop("global_")
        return out

    def validate(self) -> None:
        errors: list[str] = []

        def _err(msg: str) -> None:
            errors.append(msg)

        # Core retrieval constraints.
        if int(self.retrieval.k) < 1:
            _err(f"retrieval.k must be >= 1, got {self.retrieval.k}")
        if int(self.retrieval.b) < 1:
            _err(f"retrieval.b must be >= 1, got {self.retrieval.b}")
        if int(self.retrieval.b) > int(self.retrieval.k):
            _err(
                f"retrieval.b must be <= retrieval.k, got b={self.retrieval.b}, k={self.retrieval.k}"
            )
        rerank_method = str(self.retrieval.rerank.method).strip().lower()
        supported_rerank = {
            "none",
            "off",
            "disabled",
            "k_reciprocal_jaccard",
            "k-reciprocal-jaccard",
            "k_reciprocal",
        }
        if rerank_method not in supported_rerank:
            _err(
                f"Unsupported retrieval.rerank.method='{self.retrieval.rerank.method}'. "
                f"Supported: {sorted(supported_rerank)}"
            )
        if int(self.retrieval.rerank.k1) < 1:
            _err(f"retrieval.rerank.k1 must be >= 1, got {self.retrieval.rerank.k1}")
        if int(self.retrieval.rerank.k2) < 1:
            _err(f"retrieval.rerank.k2 must be >= 1, got {self.retrieval.rerank.k2}")
        if int(self.retrieval.rerank.k2) > int(self.retrieval.rerank.k1):
            _err(
                "retrieval.rerank.k2 must be <= retrieval.rerank.k1, got "
                f"k2={self.retrieval.rerank.k2}, k1={self.retrieval.rerank.k1}"
            )
        if not (0.0 <= float(self.retrieval.rerank.lambda_value) <= 1.0):
            _err(
                "retrieval.rerank.lambda_value must be in [0, 1], got "
                f"{self.retrieval.rerank.lambda_value}"
            )

        # Split settings.
        strategy = str(self.data.split_strategy).strip().lower()
        if strategy not in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold", "single_holdout", "holdout", "single"}:
            _err(
                f"Unsupported data.split_strategy='{self.data.split_strategy}'. "
                "Use identity_group_kfold or single_holdout variants."
            )
        if strategy in {"identity_group_kfold", "identity_kfold", "group_kfold", "kfold"}:
            if int(self.data.cv_n_splits) < 2:
                _err(f"data.cv_n_splits must be >= 2 for grouped CV, got {self.data.cv_n_splits}")
            if int(self.data.cv_fold_index) < 0 or int(self.data.cv_fold_index) >= int(self.data.cv_n_splits):
                _err(
                    f"data.cv_fold_index must be in [0, {int(self.data.cv_n_splits) - 1}], "
                    f"got {self.data.cv_fold_index}"
                )
        if bool(self.data.nested_tuning):
            if int(self.data.inner_cv_n_splits) < 2:
                _err(f"data.inner_cv_n_splits must be >= 2 when nested_tuning=true, got {self.data.inner_cv_n_splits}")
            if int(self.data.inner_cv_fold_index) < 0:
                _err(f"data.inner_cv_fold_index must be >= 0, got {self.data.inner_cv_fold_index}")

        # Calibration/fusion method constraints.
        if int(self.calibration.min_pairs_per_channel) < 1:
            _err(
                f"calibration.min_pairs_per_channel must be >= 1, got {self.calibration.min_pairs_per_channel}"
            )
        if int(self.calibration.positive_pairs_per_id) < 1:
            _err(
                f"calibration.positive_pairs_per_id must be >= 1, got {self.calibration.positive_pairs_per_id}"
            )
        if not (0.0 <= float(self.calibration.hard_negative_ratio) <= 1.0):
            _err(
                f"calibration.hard_negative_ratio must be in [0, 1], got {self.calibration.hard_negative_ratio}"
            )
        calibration_method = str(self.calibration.method).strip().lower()
        supported_calibration = {
            "isotonic",
            "isotonic_pchip",
            "platt",
            "sigmoid",
            "logistic",
            "none",
            "off",
            "disabled",
        }
        if calibration_method not in supported_calibration:
            _err(
                f"Unsupported calibration.method='{self.calibration.method}'. "
                f"Supported: {sorted(supported_calibration)}"
            )

        fusion_method_raw = str(self.fusion.method).strip().lower()
        if fusion_method_raw not in SUPPORTED_FUSION_METHODS:
            _err(
                f"Unsupported fusion.method='{self.fusion.method}'. "
                f"Supported: {sorted(SUPPORTED_FUSION_METHODS)}"
            )
        else:
            try:
                fusion_method, fusion_optimizer = resolve_fusion_method_optimizer(
                    self.fusion.method,
                    self.fusion.optimizer,
                )
            except ValueError as exc:
                _err(str(exc))
                fusion_method = normalize_fusion_method(self.fusion.method)
                fusion_optimizer = str(self.fusion.optimizer).strip().lower() if self.fusion.optimizer else None

            local_norm = str(self.fusion.uncalibrated_local_normalization).strip().lower()
            supported_local_norm = {"none", "minmax", "rank"}
            if local_norm not in supported_local_norm:
                _err(
                    "fusion.uncalibrated_local_normalization must be one of "
                    f"{sorted(supported_local_norm)}, got {self.fusion.uncalibrated_local_normalization!r}"
                )
            if fusion_method == "linear":
                if fusion_optimizer not in SUPPORTED_LINEAR_FUSION_OPTIMIZERS:
                    _err(
                        "fusion.optimizer must be one of "
                        f"{sorted(SUPPORTED_LINEAR_FUSION_OPTIMIZERS)} when fusion.method is linear, "
                        f"got {self.fusion.optimizer!r}"
                    )
                if int(self.fusion.random_search_samples) < 1:
                    _err(
                        "fusion.random_search_samples must be >= 1, got "
                        f"{self.fusion.random_search_samples}"
                    )
                if int(self.fusion.de_maxiter) < 1:
                    _err(f"fusion.de_maxiter must be >= 1, got {self.fusion.de_maxiter}")
                if int(self.fusion.de_popsize) < 2:
                    _err(f"fusion.de_popsize must be >= 2, got {self.fusion.de_popsize}")
                if int(self.fusion.num_restarts) < 1:
                    _err(f"fusion.num_restarts must be >= 1, got {self.fusion.num_restarts}")
            if fusion_method == "xgboost" and importlib.util.find_spec("xgboost") is None:
                _err(
                    "fusion.method='xgboost' requires the optional dependency 'xgboost' "
                    "(install with `pip install xgboost`)."
                )

        # Clustering constraints.
        clustering_method = str(self.clustering.method).strip().lower()
        supported_cluster_aliases = {
            "agglo",
            "agglomerative",
            "components",
            "connected_components",
            "connected-components",
            "cc",
            "hdbscan",
            "leiden",
        }
        if clustering_method not in supported_cluster_aliases:
            _err(
                f"Unsupported clustering.method='{self.clustering.method}'. "
                f"Supported: {sorted(supported_cluster_aliases)}"
            )
        if clustering_method in {"agglo", "agglomerative"} and not self.clustering.agglo_threshold_grid:
            _err("clustering.agglo_threshold_grid must not be empty when method=agglo")
        if clustering_method in {"components", "connected_components", "connected-components", "cc"}:
            if not self.clustering.components_threshold_grid and not self.clustering.agglo_threshold_grid:
                _err(
                    "clustering.components_threshold_grid must not be empty "
                    "(or provide clustering.agglo_threshold_grid fallback)."
                )
        if clustering_method == "hdbscan" and not self.clustering.hdbscan_min_cluster_size_grid:
            _err("clustering.hdbscan_min_cluster_size_grid must not be empty when method=hdbscan")
        if clustering_method == "leiden":
            if not self.clustering.leiden_resolution_grid:
                _err("clustering.leiden_resolution_grid must not be empty when method=leiden")
            if importlib.util.find_spec("igraph") is None:
                _err(
                    "clustering.method='leiden' requires optional dependency 'igraph' "
                    "(install `igraph>=0.11`)."
                )

        # Preprocessing segmentation constraints.
        seg_backend = str(self.preprocessing.seg_backend).strip().lower()
        if seg_backend not in {"yolo", "ultralytics", "sam3", "sam"}:
            _err(
                f"Unsupported preprocessing.seg_backend='{self.preprocessing.seg_backend}'. "
                "Supported: ['sam3', 'ultralytics', 'yolo']"
            )
        if int(self.preprocessing.seg_imgsz) < 32:
            _err(f"preprocessing.seg_imgsz must be >= 32, got {self.preprocessing.seg_imgsz}")
        if not (0.0 <= float(self.preprocessing.seg_conf) <= 1.0):
            _err(f"preprocessing.seg_conf must be in [0, 1], got {self.preprocessing.seg_conf}")
        if not (0.0 <= float(self.preprocessing.seg_iou) <= 1.0):
            _err(f"preprocessing.seg_iou must be in [0, 1], got {self.preprocessing.seg_iou}")
        if not (0.0 <= float(self.preprocessing.seg_min_mask_area_ratio) <= 1.0):
            _err(
                "preprocessing.seg_min_mask_area_ratio must be in [0, 1], "
                f"got {self.preprocessing.seg_min_mask_area_ratio}"
            )
        if float(self.preprocessing.seg_crop_margin_frac) < 0.0:
            _err(
                "preprocessing.seg_crop_margin_frac must be >= 0, "
                f"got {self.preprocessing.seg_crop_margin_frac}"
            )
        if not (0 <= int(self.preprocessing.seg_background_value) <= 255):
            _err(
                "preprocessing.seg_background_value must be in [0, 255], "
                f"got {self.preprocessing.seg_background_value}"
            )
        orientation = self.preprocessing.orientation
        orientation_strategy = str(orientation.strategy).strip().lower()
        if orientation_strategy not in {"metadata_label_rotation"}:
            _err(
                "preprocessing.orientation.strategy must be one of "
                "['metadata_label_rotation'], got "
                f"{orientation.strategy!r}"
            )
        canonical_target = str(orientation.canonical_target).strip().lower()
        if canonical_target not in {"top", "right", "bottom", "left"}:
            _err(
                "preprocessing.orientation.canonical_target must be one of "
                "['top', 'right', 'bottom', 'left'], got "
                f"{orientation.canonical_target!r}"
            )
        fallback_mode = str(orientation.fallback_mode).strip().lower()
        if fallback_mode not in {"passthrough", "error"}:
            _err(
                "preprocessing.orientation.fallback_mode must be one of "
                "['error', 'passthrough'], got "
                f"{orientation.fallback_mode!r}"
            )
        if bool(orientation.enabled) and not orientation.datasets:
            _err(
                "preprocessing.orientation.datasets must be non-empty when "
                "preprocessing.orientation.enabled=true"
            )

        # Simple bounds checks.
        resize_mode = str(self.global_.resize_mode).strip().lower()
        if resize_mode not in {"stretch", "pad"}:
            _err(
                f"global.resize_mode must be one of ['pad', 'stretch'], got {self.global_.resize_mode!r}"
            )
        if not (0 <= int(self.global_.resize_pad_fill) <= 255):
            _err(
                f"global.resize_pad_fill must be in [0, 255], got {self.global_.resize_pad_fill}"
            )
        if int(self.local.local_resize_long_edge) < 1:
            _err(f"local.local_resize_long_edge must be >= 1, got {self.local.local_resize_long_edge}")
        if int(self.local.local_max_kp) < 1:
            _err(f"local.local_max_kp must be >= 1, got {self.local.local_max_kp}")
        if int(self.local.kornia_max_kp) < 1:
            _err(f"local.kornia_max_kp must be >= 1, got {self.local.kornia_max_kp}")
        if not self.local.count_thresholds:
            _err("local.count_thresholds must be non-empty")
        else:
            bad_thresholds = [
                float(value)
                for value in self.local.count_thresholds
                if not (0.0 <= float(value) <= 1.0)
            ]
            if bad_thresholds:
                _err(
                    "local.count_thresholds must contain only values in [0, 1], got "
                    f"{bad_thresholds}"
                )
        allowed_confidence_features = {"sum_confidence", "mean_confidence"}
        requested_confidence_features = {
            str(value).strip().lower()
            for value in self.local.confidence_features
            if str(value).strip()
        }
        unknown_confidence_features = sorted(
            requested_confidence_features - allowed_confidence_features
        )
        if unknown_confidence_features:
            _err(
                "local.confidence_features has unsupported entries: "
                f"{unknown_confidence_features}. Supported: {sorted(allowed_confidence_features)}"
            )
        kornia_cfg = self.local.kornia
        depth_conf = float(kornia_cfg.lightglue_depth_confidence)
        width_conf = float(kornia_cfg.lightglue_width_confidence)
        if depth_conf != -1.0 and not (0.0 <= depth_conf <= 1.0):
            _err(
                "local.kornia.lightglue_depth_confidence must be -1 or in [0, 1], got "
                f"{kornia_cfg.lightglue_depth_confidence}"
            )
        if width_conf != -1.0 and not (0.0 <= width_conf <= 1.0):
            _err(
                "local.kornia.lightglue_width_confidence must be -1 or in [0, 1], got "
                f"{kornia_cfg.lightglue_width_confidence}"
            )
        if not (0.0 <= float(kornia_cfg.lightglue_filter_threshold) <= 1.0):
            _err(
                "local.kornia.lightglue_filter_threshold must be in [0, 1], got "
                f"{kornia_cfg.lightglue_filter_threshold}"
            )
        if kornia_cfg.lightglue_n_layers is not None and int(kornia_cfg.lightglue_n_layers) < 1:
            _err(
                "local.kornia.lightglue_n_layers must be >= 1 when set, got "
                f"{kornia_cfg.lightglue_n_layers}"
            )
        compile_mode = str(kornia_cfg.lightglue_compile_mode).strip()
        if not compile_mode:
            _err("local.kornia.lightglue_compile_mode must be non-empty")
        static_lengths = list(kornia_cfg.lightglue_compile_static_lengths)
        if not static_lengths:
            _err("local.kornia.lightglue_compile_static_lengths must be non-empty")
        elif any(int(x) < 1 for x in static_lengths):
            _err(
                "local.kornia.lightglue_compile_static_lengths must contain positive integers, got "
                f"{kornia_cfg.lightglue_compile_static_lengths}"
            )
        if float(kornia_cfg.smnn_threshold) <= 0.0:
            _err(f"local.kornia.smnn_threshold must be > 0, got {kornia_cfg.smnn_threshold}")
        if float(kornia_cfg.adalam_area_ratio) <= 0.0:
            _err(f"local.kornia.adalam_area_ratio must be > 0, got {kornia_cfg.adalam_area_ratio}")
        if int(kornia_cfg.adalam_search_expansion) < 1:
            _err(
                "local.kornia.adalam_search_expansion must be >= 1, got "
                f"{kornia_cfg.adalam_search_expansion}"
            )
        if int(kornia_cfg.adalam_ransac_iters) < 1:
            _err(
                "local.kornia.adalam_ransac_iters must be >= 1, got "
                f"{kornia_cfg.adalam_ransac_iters}"
            )
        if int(kornia_cfg.adalam_min_inliers) < 1:
            _err(
                "local.kornia.adalam_min_inliers must be >= 1, got "
                f"{kornia_cfg.adalam_min_inliers}"
            )
        if int(kornia_cfg.adalam_min_confidence) < 1:
            _err(
                "local.kornia.adalam_min_confidence must be >= 1, got "
                f"{kornia_cfg.adalam_min_confidence}"
            )
        if float(kornia_cfg.adalam_orientation_difference_threshold) < 0.0:
            _err(
                "local.kornia.adalam_orientation_difference_threshold must be >= 0, got "
                f"{kornia_cfg.adalam_orientation_difference_threshold}"
            )
        if float(kornia_cfg.adalam_scale_rate_threshold) <= 0.0:
            _err(
                "local.kornia.adalam_scale_rate_threshold must be > 0, got "
                f"{kornia_cfg.adalam_scale_rate_threshold}"
            )
        if float(kornia_cfg.adalam_detected_scale_rate_threshold) <= 0.0:
            _err(
                "local.kornia.adalam_detected_scale_rate_threshold must be > 0, got "
                f"{kornia_cfg.adalam_detected_scale_rate_threshold}"
            )
        requested_wt = {str(x).strip() for x in self.local.wildlife_tools_channels if str(x).strip()}
        unknown_wt = sorted(requested_wt - SUPPORTED_WILDLIFE_TOOLS_CHANNELS)
        if unknown_wt:
            _err(
                "local.wildlife_tools_channels has unsupported entries: "
                f"{unknown_wt}. Supported: {sorted(SUPPORTED_WILDLIFE_TOOLS_CHANNELS)}"
            )
        requested_kornia = {str(x).strip() for x in self.local.kornia_channels if str(x).strip()}
        unknown_kornia = sorted(requested_kornia - SUPPORTED_KORNIA_CHANNELS)
        if unknown_kornia:
            _err(
                "local.kornia_channels has unsupported entries: "
                f"{unknown_kornia}. Supported: {sorted(SUPPORTED_KORNIA_CHANNELS)}"
            )
        if requested_kornia:
            import warnings

            default_local = LocalConfig()
            if int(self.local.pair_batch_size) != int(default_local.pair_batch_size):
                warnings.warn(
                    "local.pair_batch_size only affects wildlife-tools local channels; "
                    "it does not affect Kornia channels.",
                    stacklevel=2,
                )
            if int(self.local.pair_num_workers) != int(default_local.pair_num_workers):
                warnings.warn(
                    "local.pair_num_workers only affects wildlife-tools local channels; "
                    "it does not affect Kornia channels.",
                    stacklevel=2,
                )
            if int(self.local.local_max_kp) != int(default_local.local_max_kp):
                warnings.warn(
                    "local.local_max_kp only affects wildlife-tools local channels; "
                    "Kornia channels use local.kornia_max_kp.",
                    stacklevel=2,
                )
        local_score_mode = str(self.local.match_score_mode).strip().lower()
        if local_score_mode not in {"matches", "match_ratio"}:
            _err(
                "local.match_score_mode must be one of ['matches', 'match_ratio'], got "
                f"{self.local.match_score_mode!r}"
            )
        low = float(self.local.gating.low_threshold)
        high = float(self.local.gating.high_threshold)
        if not (0.0 <= low <= 1.0):
            _err(f"local.gating.low_threshold must be in [0, 1], got {self.local.gating.low_threshold}")
        if not (0.0 <= high <= 1.0):
            _err(f"local.gating.high_threshold must be in [0, 1], got {self.local.gating.high_threshold}")
        if low > high:
            _err(
                "local.gating.low_threshold must be <= local.gating.high_threshold, "
                f"got low={low}, high={high}"
            )

        # Salamander spot matcher constraints.
        spot = self.local.salamander_spot
        spot_threshold_fields = {
            "body_instance_threshold": spot.body_instance_threshold,
            "body_mask_threshold": spot.body_mask_threshold,
            "spot_instance_threshold": spot.spot_instance_threshold,
            "spot_mask_threshold": spot.spot_mask_threshold,
            "spot_min_area_ratio": spot.spot_min_area_ratio,
            "spot_max_area_ratio": spot.spot_max_area_ratio,
        }
        for key, value in spot_threshold_fields.items():
            if not (0.0 <= float(value) <= 1.0):
                _err(f"local.salamander_spot.{key} must be in [0, 1], got {value}")
        if float(spot.spot_min_area_ratio) > float(spot.spot_max_area_ratio):
            _err(
                "local.salamander_spot.spot_min_area_ratio must be <= "
                "local.salamander_spot.spot_max_area_ratio, got "
                f"{spot.spot_min_area_ratio} > {spot.spot_max_area_ratio}"
            )
        if int(spot.spot_max_count) < 1:
            _err(
                "local.salamander_spot.spot_max_count must be >= 1, got "
                f"{spot.spot_max_count}"
            )
        if int(spot.geom_pair_dim) < 1:
            _err(
                "local.salamander_spot.geom_pair_dim must be >= 1, got "
                f"{spot.geom_pair_dim}"
            )
        if int(spot.geom_edge_dim) < 1:
            _err(
                "local.salamander_spot.geom_edge_dim must be >= 1, got "
                f"{spot.geom_edge_dim}"
            )
        kernel_fields = {
            "body_open_kernel": spot.body_open_kernel,
            "body_close_kernel": spot.body_close_kernel,
            "spot_open_kernel": spot.spot_open_kernel,
            "spot_close_kernel": spot.spot_close_kernel,
        }
        for key, value in kernel_fields.items():
            if int(value) < 1:
                _err(f"local.salamander_spot.{key} must be >= 1, got {value}")
        if bool(spot.enabled):
            if not spot.datasets:
                _err(
                    "local.salamander_spot.datasets must be non-empty when "
                    "local.salamander_spot.enabled=true"
                )
            mask_mode = str(spot.local_mask_mode).strip().lower()
            if mask_mode not in {"spot", "body"}:
                _err(
                    "local.salamander_spot.local_mask_mode must be one of "
                    "['spot', 'body'], got "
                    f"{spot.local_mask_mode!r}"
                )
            allowed_geom_channels = {"spot_constellation", "spot_delaunay"}
            requested_geom = {str(x).strip().lower() for x in spot.geometry_channels}
            unknown_geom = sorted(requested_geom - allowed_geom_channels)
            if unknown_geom:
                _err(
                    "local.salamander_spot.geometry_channels has unsupported entries: "
                    f"{unknown_geom}. Supported: {sorted(allowed_geom_channels)}"
                )

        if errors:
            formatted = "\n".join(f"- {e}" for e in errors)
            raise ValueError(f"Invalid pipeline config:\n{formatted}")


def _update_dataclass(dc_obj: Any, patch: dict[str, Any]) -> None:
    import warnings

    for key, value in patch.items():
        if not hasattr(dc_obj, key):
            warnings.warn(
                f"Unknown config key '{key}' for {type(dc_obj).__name__}; ignoring. "
                "Check for typos in your YAML config.",
                stacklevel=2,
            )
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
    cfg.validate()
    return cfg
