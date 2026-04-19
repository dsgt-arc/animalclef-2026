#!/usr/bin/env python3
"""
Lynx Pipeline — Main runner.

Orchestrates all pipeline steps:
  1. Load lynx training data
  2. SAM2 segmentation → foreground masks
  3. Mask erosion
  4. DISK keypoints + mask filtering → LightGlue matching
  5. DINOv2 global embeddings
  6. DINOv2 patch-token structural similarity
  7. Weighted similarity fusion
  8. DBSCAN clustering + 5-fold GroupKFold ARI evaluation

Usage:
  python src/lynx_pipeline/run_pipeline.py \\
    --data-dir /path/to/AnimalCLEF2026 \\
    --output-dir results/lynx_pipeline \\
    --device cuda
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Ensure the src directory is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lynx_pipeline.config import PipelineConfig
from lynx_pipeline.segmentation import generate_masks_batch
from lynx_pipeline.mask_erosion import erode_masks
from lynx_pipeline.keypoints import extract_all_keypoints, compute_keypoint_similarity_matrix, get_topk_candidate_pairs
from lynx_pipeline.embeddings import extract_global_embeddings, compute_embedding_similarity
from lynx_pipeline.structure import (
    _fauna_available,
    extract_fauna_features,
    extract_patch_tokens_pooled,
    compute_structure_similarity_matrix,
)
from lynx_pipeline.evaluation import fuse_similarities, evaluate_cv, save_failure_report
from lynx_pipeline.color_normalization import preprocess_images_batch
from lynx_pipeline.super_resolution import (
    load_restoration_model,
    enhance_images_batch,
    train_restoration_model,
)
from lynx_pipeline.hybrid_global_uv import (
    extract_uv_textures_batch,
    compute_uv_local_similarity,
    fuse_global_uv_local,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("lynx_pipeline")


def parse_args():
    p = argparse.ArgumentParser(description="Lynx feature-matching pipeline")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--metadata", type=str, default="metadata.csv")
    p.add_argument("--output-dir", type=str, default="results/lynx_pipeline")
    p.add_argument("--cache-dir", type=str, default=None,
                    help="Cache dir for large intermediate files (default: scratch lynx_cache)")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--batch-size", type=int, default=16)
    # Fusion weights
    p.add_argument("--w-keypoint", type=float, default=0.3)
    p.add_argument("--w-embedding", type=float, default=0.5)
    p.add_argument("--w-structure", type=float, default=0.2)
    # Erosion
    p.add_argument("--erosion-kernel", type=int, default=10)
    # Embedding model
    p.add_argument("--emb-model", type=str, default="megadescriptor-l-384",
                    choices=["megadescriptor-l-384", "miewid-msv3", "dinov2"],
                    help="Global embedding model")
    p.add_argument("--emb-crop-mode", type=str, default="none",
                    choices=["none", "torso"],
                    help="Optional crop applied before global embedding extraction")
    p.add_argument("--no-emb-mask-background", action="store_true",
                    help="Do not zero out the background before global embedding extraction")
    p.add_argument("--disk-max-keypoints", type=int, default=2048)
    p.add_argument("--lightglue-threshold", type=float, default=0.2)
    p.add_argument("--keypoint-candidate-topk", type=int, default=150)
    p.add_argument("--keypoint-min-matches", type=int, default=3)
    p.add_argument("--structure-backend", type=str, default="fauna",
                    choices=["fauna", "dinov2", "auto"],
                    help="Structural feature backend. 'fauna' enforces Fauna3D, 'dinov2' uses the fallback, 'auto' prefers Fauna3D when available.")
    # Skip flags for incremental runs
    p.add_argument("--skip-segmentation", action="store_true",
                    help="Skip SAM2 — use cached masks or full-image masks")
    p.add_argument("--skip-keypoints", action="store_true",
                    help="Skip keypoint matching — use uniform sim matrix")
    # Color normalization (nighttime camera-trap)
    p.add_argument("--color-norm", action="store_true",
                    help="Enable nighttime color normalization (CLAHE + brightness)")
    p.add_argument("--clahe-clip", type=float, default=3.0)
    p.add_argument("--target-luminance", type=float, default=128.0)
    p.add_argument("--luminance-threshold", type=float, default=60.0,
                    help="Mean V below this → nighttime")
    # Super-resolution pre-enhancement
    p.add_argument("--sr-enhance", action="store_true",
                    help="Enable SR-based image enhancement before feature extraction")
    p.add_argument("--sr-checkpoint", type=str, default="",
                    help="Path to trained SR model checkpoint")
    p.add_argument("--sr-train", action="store_true",
                    help="Train SR model on lynx data before enhancing (if no checkpoint)")
    p.add_argument("--sr-epochs", type=int, default=30)
    # Hybrid global + UV-local mode
    p.add_argument("--hybrid-uv", action="store_true",
                    help="Enable hybrid global (original) + local (UV space) matching")
    p.add_argument("--uv-texture-size", type=int, default=512)
    p.add_argument("--w-global", type=float, default=0.5)
    p.add_argument("--w-uv-local", type=float, default=0.3)
    p.add_argument("--w-uv-struct", type=float, default=0.2)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()

    if args.structure_backend == "fauna":
        structure_backend = "fauna"
        if not _fauna_available():
            raise RuntimeError(
                "Fauna3D was requested but its runtime is not available. "
                "Run slurm/setup_fauna.sbatch or use --structure-backend dinov2 explicitly."
            )
    elif args.structure_backend == "dinov2":
        structure_backend = "dinov2"
    else:
        structure_backend = "fauna" if _fauna_available() else "dinov2"

    # ── Config ────────────────────────────────────────────────────────────
    # Use explicit cache dir if provided, otherwise keep the scratch default from PipelineConfig
    cache_dir = Path(args.cache_dir) if args.cache_dir else PipelineConfig.cache_dir
    cfg = PipelineConfig(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        cache_dir=cache_dir,
        device=args.device,
        batch_size=args.batch_size,
        w_keypoint=args.w_keypoint,
        w_embedding=args.w_embedding,
        w_structure=args.w_structure,
        erosion_kernel_size=args.erosion_kernel,
        emb_model=args.emb_model,
        emb_crop_mode=args.emb_crop_mode,
        emb_mask_background=not args.no_emb_mask_background,
        disk_max_keypoints=args.disk_max_keypoints,
        lightglue_match_threshold=args.lightglue_threshold,
        keypoint_candidate_topk=args.keypoint_candidate_topk,
        keypoint_min_matches=args.keypoint_min_matches,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────
    logger.info("Loading metadata from %s", cfg.data_dir / cfg.metadata_csv)
    meta = pd.read_csv(cfg.data_dir / cfg.metadata_csv)
    lynx_train = meta[(meta["species"] == "lynx") & (meta["split"] == "train")].copy()
    lynx_train = lynx_train.dropna(subset=["identity"]).reset_index(drop=True)

    image_paths = [str(cfg.data_dir / p) for p in lynx_train["path"].tolist()]
    labels = lynx_train["identity"].values
    n = len(image_paths)
    logger.info("Lynx training data: %d images, %d unique IDs", n, len(np.unique(labels)))

    # ── Step 0a: Color normalization (nighttime camera-trap) ──────────────
    if args.color_norm:
        logger.info("=== Step 0a: Nighttime Color Normalization ===")
        enhanced_dir = cfg.cache_dir / "color_normalized"
        image_paths = preprocess_images_batch(
            image_paths,
            output_dir=enhanced_dir,
            clahe_clip=args.clahe_clip,
            target_luminance=args.target_luminance,
            apply_white_balance=True,
            only_nighttime=True,
            luminance_threshold=args.luminance_threshold,
        )
        logger.info("Color-normalized images saved to %s", enhanced_dir)

    # ── Step 0b: Super-resolution pre-enhancement ─────────────────────────
    if args.sr_enhance:
        logger.info("=== Step 0b: Super-Resolution Enhancement ===")
        sr_ckpt = Path(args.sr_checkpoint) if args.sr_checkpoint else cfg.cache_dir / "sr_model.pth"
        if not sr_ckpt.exists():
            if args.sr_train:
                logger.info("Training SR model on lynx data (%d epochs)...", args.sr_epochs)
                train_restoration_model(
                    image_paths,
                    output_path=sr_ckpt,
                    epochs=args.sr_epochs,
                    device=cfg.device,
                )
            else:
                logger.warning("SR checkpoint not found at %s, skipping enhancement", sr_ckpt)
                sr_ckpt = None

        if sr_ckpt is not None and sr_ckpt.exists():
            sr_model = load_restoration_model(sr_ckpt, device=cfg.device)
            sr_dir = cfg.cache_dir / "sr_enhanced"
            image_paths = enhance_images_batch(sr_model, image_paths, sr_dir, device=cfg.device)
            del sr_model
            torch.cuda.empty_cache()
            logger.info("SR-enhanced images saved to %s", sr_dir)

    # ── Step 1: Segmentation ─────────────────────────────────────────────
    mask_cache = cfg.cache_dir / "masks"
    if not args.skip_segmentation:
        logger.info("=== Step 1: SAM2 Segmentation ===")
        masks = generate_masks_batch(image_paths, cfg, cache_dir=mask_cache)
    else:
        # Try to load cached masks from a previous run
        logger.info("=== Step 1: Segmentation SKIPPED — loading cached masks ===")
        masks = []
        for p in image_paths:
            stem = Path(p).stem
            cached = mask_cache / f"{stem}_mask.npz"
            if cached.exists():
                masks.append(np.load(cached)["mask"])
            else:
                from PIL import Image as PILImage
                img = PILImage.open(p)
                masks.append(np.ones((img.height, img.width), dtype=np.uint8))
        logger.info("Loaded %d/%d masks from cache", sum(1 for m in masks if m.sum() < m.size), len(masks))

    # ── Step 2: Mask erosion ──────────────────────────────────────────────
    logger.info("=== Step 2: Mask Erosion (kernel=%d) ===", cfg.erosion_kernel_size)
    masks_eroded = erode_masks(masks, cfg)

    # ── Step 4: Global Embeddings ─────────────────────────────────────────
    logger.info("=== Step 4: %s Global Embeddings (crop=%s) ===", cfg.emb_model, cfg.emb_crop_mode)
    emb_cache = cfg.cache_dir / (
        f"{cfg.emb_model}_embs_{cfg.emb_crop_mode}_maskbg{int(cfg.emb_mask_background)}.npy"
    )
    embs = extract_global_embeddings(image_paths, masks, cfg, cache_path=emb_cache)
    sim_emb = compute_embedding_similarity(embs)
    del embs  # free CPU memory; GPU model freed below

    # Free GPU memory before loading DISK
    torch.cuda.empty_cache()

    # ── Step 3: Keypoints + Matching (top-K pre-filtered) ─────────────────
    # In hybrid UV mode, UV-space local matching replaces image-space keypoints,
    # so we skip DISK/LightGlue entirely to save GPU memory for Fauna.
    if args.hybrid_uv:
        logger.info("=== Step 3: Keypoints SKIPPED (hybrid UV mode uses UV-space matching) ===")
        sim_kp = np.zeros((n, n), dtype=np.float32)
        np.fill_diagonal(sim_kp, 1.0)
    else:
        kp_sim_path = cfg.cache_dir / (
            f"keypoint_sim_topk{cfg.keypoint_candidate_topk}_"
            f"maxkp{cfg.disk_max_keypoints}_"
            f"lg{cfg.lightglue_match_threshold:.2f}_"
            f"minm{cfg.keypoint_min_matches}.npy"
        )
        if not args.skip_keypoints:
            logger.info("=== Step 3: DISK Keypoints + LightGlue Matching ===")
            kp_cache = cfg.cache_dir / f"disk_keypoints_maxkp{cfg.disk_max_keypoints}.npz"
            kp_data = extract_all_keypoints(image_paths, masks_eroded, cfg, cache_path=kp_cache)
            # Free DISK model GPU memory before loading LightGlue
            torch.cuda.empty_cache()
            if kp_sim_path.exists():
                logger.info("Loading cached keypoint similarity matrix")
                sim_kp = np.load(kp_sim_path)
            else:
                # Pre-filter: only match top-50 most similar pairs per image
                # by embedding.  Reduces from ~4.4M to ~150K pairs.
                candidate_pairs = get_topk_candidate_pairs(sim_emb, k=cfg.keypoint_candidate_topk)
                logger.info("Pre-filtered to %d candidate pairs (top-%d per image)",
                            len(candidate_pairs), cfg.keypoint_candidate_topk)
                sim_kp = compute_keypoint_similarity_matrix(kp_data, cfg,
                                                            candidate_pairs=candidate_pairs)
                np.save(kp_sim_path, sim_kp)
                logger.info("Saved keypoint similarity matrix to %s", kp_sim_path)
            # Free keypoint data and GPU memory from DISK/LightGlue
            del kp_data
            import gc; gc.collect()
            torch.cuda.empty_cache()
        else:
            logger.info("=== Step 3: Keypoints SKIPPED — removing keypoint contribution ===")
            sim_kp = np.zeros((n, n), dtype=np.float32)
            np.fill_diagonal(sim_kp, 1.0)

    # ── Step 5: Structural Similarity (Fauna3D or DINOv2 fallback) ────────
    struct_sim_path = cfg.cache_dir / f"structure_sim_{structure_backend}.npy"
    if struct_sim_path.exists():
        logger.info("=== Step 5: Loading cached %s structure similarity ===", structure_backend)
        sim_struct = np.load(struct_sim_path)
    else:
        # Free GPU memory before structural feature extraction
        torch.cuda.empty_cache()

        if structure_backend == "fauna":
            logger.info("=== Step 5: Fauna3D Structural Similarity ===")
            struct_feats = extract_fauna_features(
                image_paths, masks, cfg,
                cache_path=cfg.cache_dir / "fauna_features.npy",
            )
        else:
            logger.info("=== Step 5: DINOv2 Patch-Token Structural Similarity ===")
            struct_feats = extract_patch_tokens_pooled(
                image_paths, masks, cfg,
                cache_path=cfg.cache_dir / "dinov2_patch_pooled.npy",
            )

        sim_struct = compute_structure_similarity_matrix(struct_feats, cfg)
        try:
            np.save(struct_sim_path, sim_struct)
            logger.info("Saved structure similarity matrix to %s", struct_sim_path)
        except OSError:
            logger.warning("Could not save structure similarity cache")

    # ── Step 6: Fusion ────────────────────────────────────────────────────
    if args.hybrid_uv:
        # Hybrid mode: global on original space + local on UV space
        logger.info("=== Step 6: Hybrid Global + UV-Local Fusion ===")

        # Need Fauna3D for UV texture extraction
        if not _fauna_available():
            raise RuntimeError(
                "Hybrid UV mode requires Fauna3D (nvdiffrast). "
                "Install it or use the standard pipeline."
            )

        # CRITICAL: Free ALL GPU memory from previous steps before loading
        # Fauna for UV extraction. The V100 only has 16GB and previous steps
        # (embeddings, keypoints, structure) may leave models resident.
        # Force-unload any cached models from embeddings/keypoints modules.
        import gc
        import lynx_pipeline.embeddings as _emb_mod
        import lynx_pipeline.keypoints as _kp_mod
        import lynx_pipeline.structure as _struct_mod
        # Clear any module-level model caches
        for mod in [_emb_mod, _kp_mod, _struct_mod]:
            for attr in list(vars(mod)):
                obj = getattr(mod, attr)
                if isinstance(obj, torch.nn.Module):
                    delattr(mod, attr)
        gc.collect()
        torch.cuda.empty_cache()
        free_mb = torch.cuda.mem_get_info()[0] / 1024**2
        logger.info("Freed GPU memory before UV extraction (%.1f MB free / %.1f MB total)",
                     free_mb, torch.cuda.mem_get_info()[1] / 1024**2)

        from lynx_pipeline.structure import FaunaStructure
        fauna_wrapper = FaunaStructure(cfg)

        uv_cache = cfg.cache_dir / "uv_textures"
        uv_textures = extract_uv_textures_batch(
            image_paths, masks, fauna_wrapper, cfg, cache_dir=uv_cache,
        )

        # Pre-filter candidate pairs using global similarity
        from lynx_pipeline.keypoints import get_topk_candidate_pairs
        candidate_pairs = get_topk_candidate_pairs(sim_emb, k=cfg.keypoint_candidate_topk)

        uv_sim_path = cfg.cache_dir / f"uv_local_sim_tex{args.uv_texture_size}.npy"
        sim_uv_local = compute_uv_local_similarity(
            uv_textures, candidate_pairs, cfg, cache_path=uv_sim_path,
        )

        fused = fuse_global_uv_local(
            sim_global=sim_emb,
            sim_uv_local=sim_uv_local,
            sim_struct=sim_struct,
            w_global=args.w_global,
            w_uv_local=args.w_uv_local,
            w_struct=args.w_uv_struct,
        )
    else:
        logger.info("=== Step 6: Similarity Fusion ===")
        fused = fuse_similarities(sim_kp, sim_emb, sim_struct, cfg)

    # Save the fused similarity matrix
    np.save(cfg.output_dir / "fused_similarity.npy", fused)
    logger.info("Saved fused similarity matrix to %s", cfg.output_dir / "fused_similarity.npy")
    save_failure_report(fused, labels, image_paths, cfg)

    # ── Step 7: Evaluation ────────────────────────────────────────────────
    logger.info("=== Step 7: Evaluation (5-fold GroupKFold CV) ===")
    fold_results = evaluate_cv(fused, labels, cfg)

    if fold_results:
        aris = [r["ARI"] for r in fold_results]
        oracle_aris = [r.get("ARI_oracle_k", r["ARI"]) for r in fold_results]
        mean_ari = np.mean(aris)
        std_ari = np.std(aris)
        mean_oracle = np.mean(oracle_aris)
        logger.info(
            "╔══════════════════════════════════════════════════╗"
        )
        logger.info(
            "║  LYNX PIPELINE ARI: %.4f ± %.4f              ║",
            mean_ari, std_ari,
        )
        logger.info(
            "║  Oracle (true k) ARI: %.4f                     ║",
            mean_oracle,
        )
        logger.info(
            "╚══════════════════════════════════════════════════╝"
        )

        # Save results
        results_df = pd.DataFrame(fold_results)
        results_df.to_csv(cfg.output_dir / "fold_results.csv", index=False)

        summary = {
            "ARI_mean": float(mean_ari),
            "ARI_std": float(std_ari),
            "w_keypoint": cfg.w_keypoint,
            "w_embedding": cfg.w_embedding,
            "w_structure": cfg.w_structure,
            "structure_backend": structure_backend,
            "embedding_model": cfg.emb_model,
            "embedding_crop_mode": cfg.emb_crop_mode,
            "embedding_mask_background": cfg.emb_mask_background,
            "disk_max_keypoints": cfg.disk_max_keypoints,
            "lightglue_threshold": cfg.lightglue_match_threshold,
            "keypoint_candidate_topk": cfg.keypoint_candidate_topk,
            "keypoint_min_matches": cfg.keypoint_min_matches,
            "erosion_kernel": cfg.erosion_kernel_size,
            "n_images": n,
            "n_identities": int(len(np.unique(labels))),
            "elapsed_seconds": time.time() - t0,
        }
        # Per-fold details
        for r in fold_results:
            for k, v in r.items():
                if k not in ("fold",):
                    summary.setdefault(f"{k}_per_fold", []).append(v)

        with open(cfg.output_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        logger.info("Results saved to %s", cfg.output_dir)
    else:
        logger.warning("No CV results — check data.")

    # Also evaluate individual components for comparison
    logger.info("=== Ablation: Embedding-only baseline ===")
    from lynx_pipeline.evaluation import evaluate_cv as eval_cv
    emb_only_results = eval_cv(sim_emb, labels, cfg)
    if emb_only_results:
        emb_aris = [r["ARI"] for r in emb_only_results]
        logger.info("  Embedding-only ARI: %.4f ± %.4f", np.mean(emb_aris), np.std(emb_aris))

    elapsed = time.time() - t0
    logger.info("Total elapsed: %.1f seconds (%.1f minutes)", elapsed, elapsed / 60)


if __name__ == "__main__":
    main()
