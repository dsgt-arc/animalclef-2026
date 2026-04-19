"""
Lynx Pipeline — Configuration dataclass.

All tuneable hyper-parameters live here so experiments are reproducible
and can be swept from the command line.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class PipelineConfig:
    # ── Data ──────────────────────────────────────────────────────────────
    data_dir: Path = Path("/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026")
    metadata_csv: str = "metadata.csv"
    species: str = "lynx"

    # ── Output ────────────────────────────────────────────────────────────
    output_dir: Path = Path("results/lynx_pipeline")
    cache_dir: Path = Path("/storage/home/hcoda1/4/spalamari3/scratch/AnimalCLEF2026/lynx_cache")

    # ── Device ────────────────────────────────────────────────────────────
    device: str = "cuda"
    batch_size: int = 16

    # ── 1. Segmentation (SAM2) ────────────────────────────────────────────
    sam_model_id: str = "facebook/sam2-hiera-small"
    sam_points_per_side: int = 32
    sam_pred_iou_thresh: float = 0.86
    sam_stability_score_thresh: float = 0.92

    # ── 2. Mask erosion ──────────────────────────────────────────────────
    erosion_kernel_size: int = 10  # pixels

    # ── 3. Keypoints (DISK + LightGlue) ─────────────────────────────────
    disk_max_keypoints: int = 2048
    lightglue_match_threshold: float = 0.2
    keypoint_candidate_topk: int = 150
    keypoint_min_matches: int = 3

    # ── 4. Global embeddings ──────────────────────────────────────────────
    emb_model: str = "megadescriptor-l-384"  # or "miewid-msv3", "dinov2"
    emb_crop_mode: str = "none"  # one of: none, torso
    emb_mask_background: bool = True
    emb_msrcr: bool = False  # apply MSRCR nighttime enhancement before embedding
    dinov2_model_name: str = "dinov2_vitl14_reg"  # large + registers
    dinov2_input_size: int = 518  # must be multiple of 14

    # ── 5. Structural similarity (DINOv2 patch tokens) ────────────────────
    structure_sinkhorn_reg: float = 0.05
    structure_sinkhorn_iters: int = 10

    # ── 6. Fusion weights ─────────────────────────────────────────────────
    w_keypoint: float = 0.3
    w_embedding: float = 0.5
    w_structure: float = 0.2

    # ── 7. Clustering (DBSCAN) ────────────────────────────────────────────
    eps_grid_start: float = 0.05
    eps_grid_end: float = 0.9
    eps_grid_steps: int = 100
    dbscan_min_samples: int = 2

    # ── 8. Evaluation ─────────────────────────────────────────────────────
    n_outer_folds: int = 5
    n_inner_folds: int = 3
    retrieval_ks: List[int] = field(default_factory=lambda: [1, 5, 10])
    failure_report_top_n: int = 25

    # ── 9. Color normalization (nighttime camera-trap) ────────────────────
    color_norm_enabled: bool = False
    clahe_clip_limit: float = 3.0
    target_luminance: float = 128.0
    apply_white_balance: bool = True
    nighttime_only: bool = True        # only enhance detected nighttime images
    luminance_threshold: float = 60.0  # mean V below this → nighttime

    # ── 10. Super-resolution / denoising pre-enhancement ──────────────────
    sr_enabled: bool = False
    sr_checkpoint: Path = Path("")     # path to trained restoration model
    sr_train_epochs: int = 30
    sr_patch_size: int = 128
    sr_patches_per_image: int = 4

    # ── 11. Hybrid global + UV-local matching ─────────────────────────────
    hybrid_uv_enabled: bool = False
    uv_texture_size: int = 512
    w_global: float = 0.5             # weight for original-space global sim
    w_uv_local: float = 0.3           # weight for UV-space local sim
    w_uv_struct: float = 0.2          # weight for structural sim in hybrid mode
