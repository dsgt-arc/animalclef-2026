#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.transforms as T

from animalclef_pipeline.config import load_config
from animalclef_pipeline.data import list_dataset_bundles, load_competition_metadata, make_image_dataset
from animalclef_pipeline.dataset_split import prepare_dataset_split
from animalclef_pipeline.match.kornia_backend import build_kornia_channels
from animalclef_pipeline.match.lightglue import build_wildlife_lightglue_matcher
from animalclef_pipeline.match.wildlife_backend import (
    build_wildlife_tools_channels,
    filter_local_features_by_mask,
)
from animalclef_pipeline.preprocess.salamander_spots import (
    build_or_load_spot_artifacts,
    resolve_local_mask_artifacts,
)


THIS_DIR = Path(__file__).resolve().parent
EXPERIMENT_DIR = THIS_DIR.parent
DEFAULT_CONFIG = EXPERIMENT_DIR / "config.yaml"
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "artifacts" / "alignment_debug"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Visual QA for salamander local-mask matcher alignment. "
            "Renders raw vs mask-filtered keypoints for ALIKED and KeyNet, "
            "plus optional LightGlue pair correspondences."
        )
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--root-dir", type=str, default=None)
    p.add_argument("--dataset", type=str, default="SalamanderID2025")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument(
        "--indices",
        type=str,
        default="0,1,2,3",
        help="Comma-separated row indices within the selected split.",
    )
    p.add_argument(
        "--image-ids",
        type=str,
        default="",
        help="Optional comma-separated image_ids to use instead of --indices.",
    )
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="Directory containing cached spot artifacts for this dataset. "
        "Defaults to the experiment artifacts/<dataset> directory.",
    )
    p.add_argument("--tile-size", type=int, default=384)
    p.add_argument(
        "--pair",
        type=str,
        default="",
        help="Optional pair to render as LightGlue correspondences. "
        "Use split-relative indices like '0,1' or image IDs like '4656,4208'.",
    )
    p.add_argument("--top-matches", type=int, default=80)
    return p.parse_args()


def _parse_csv_tokens(value: str) -> list[str]:
    return [tok.strip() for tok in str(value).split(",") if tok.strip()]


def _resolve_selected_rows(df: pd.DataFrame, *, indices_arg: str, image_ids_arg: str) -> pd.DataFrame:
    work = df.reset_index(drop=True).copy()
    if image_ids_arg.strip():
        ids = {tok for tok in _parse_csv_tokens(image_ids_arg)}
        out = work.loc[work["image_id"].astype(str).isin(ids)].copy()
        if out.empty:
            raise ValueError(f"No rows matched image IDs: {sorted(ids)}")
        return out.reset_index(drop=True)

    idxs: list[int] = []
    for tok in _parse_csv_tokens(indices_arg):
        idx = int(tok)
        if idx < 0 or idx >= len(work):
            raise IndexError(f"Index out of bounds for selected split: {idx}")
        idxs.append(idx)
    if not idxs:
        raise ValueError("No indices selected.")
    return work.iloc[idxs].reset_index(drop=True)


def _resolve_pair_indices(df: pd.DataFrame, pair_arg: str) -> tuple[int, int] | None:
    if not pair_arg.strip():
        return None
    toks = _parse_csv_tokens(pair_arg)
    if len(toks) != 2:
        raise ValueError("--pair expects exactly two comma-separated values.")

    if all(tok.lstrip("-").isdigit() for tok in toks):
        a, b = (int(toks[0]), int(toks[1]))
        if a < 0 or b < 0 or a >= len(df) or b >= len(df):
            raise IndexError(f"Pair indices out of range for subset of size {len(df)}: {(a, b)}")
        return a, b

    image_ids = df["image_id"].astype(str).tolist()
    try:
        return image_ids.index(toks[0]), image_ids.index(toks[1])
    except ValueError as exc:
        raise ValueError(f"Could not resolve image IDs from subset: {toks}") from exc


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    arr = t.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = (255.0 * arr).round().astype(np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    return Image.fromarray(arr, mode="RGB")


def _resize_tensor_to_hw(img: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    target_h, target_w = int(hw[0]), int(hw[1])
    if int(img.shape[-2]) == target_h and int(img.shape[-1]) == target_w:
        return img
    return torch.nn.functional.interpolate(
        img.unsqueeze(0),
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def _mask_overlay(img_pil: Image.Image, mask_u8: np.ndarray) -> Image.Image:
    rgb = np.asarray(img_pil.convert("RGB"), dtype=np.float32).copy()
    mask = np.asarray(mask_u8, dtype=np.uint8) > 0
    if mask.any():
        rgb[mask, 0] = 0.35 * rgb[mask, 0] + 0.65 * 255.0
        rgb[mask, 1] = 0.55 * rgb[mask, 1]
        rgb[mask, 2] = 0.55 * rgb[mask, 2]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _draw_points(
    img_pil: Image.Image,
    points_xy: np.ndarray,
    *,
    color: tuple[int, int, int],
    radius: int = 2,
) -> Image.Image:
    out = img_pil.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return out
    for x, y in pts[:, :2]:
        xx = float(x)
        yy = float(y)
        draw.ellipse((xx - radius, yy - radius, xx + radius, yy + radius), fill=color)
    return out


def _with_footer(img_pil: Image.Image, lines: list[str]) -> Image.Image:
    font = ImageFont.load_default()
    width, height = img_pil.size
    footer_h = 14 * max(1, len(lines)) + 10
    canvas = Image.new("RGB", (width, height + footer_h), color=(18, 18, 18))
    canvas.paste(img_pil, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = height + 4
    for line in lines:
        draw.text((6, y), str(line), fill=(245, 245, 245), font=font)
        y += 14
    return canvas


def _save_horizontal_panel(images: list[Image.Image], out_path: Path) -> None:
    widths = [img.size[0] for img in images]
    heights = [img.size[1] for img in images]
    canvas = Image.new("RGB", (sum(widths), max(heights)), color=(12, 12, 12))
    x = 0
    for img in images:
        canvas.paste(img, (x, 0))
        x += img.size[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _wildlife_image_dataset(sub_df: pd.DataFrame, root: str, transform) -> object:
    return make_image_dataset(sub_df, root=root, transform=transform, load_label=True)


def _kornia_tensor_dataset(sub_df: pd.DataFrame, root: str) -> object:
    return make_image_dataset(
        metadata=sub_df,
        root=root,
        transform=T.ToTensor(),
        load_label=True,
    )


def _extract_wildlife_views(sub_df: pd.DataFrame, *, root: str, cfg, device: str, masks_square: list[np.ndarray]):
    channels = build_wildlife_tools_channels(cfg.local, device=device)
    pipe = channels["wt_aliked_lg"]
    ds = _wildlife_image_dataset(sub_df, root=root, transform=pipe.transform)
    feat_ds = pipe.extractor(ds)

    rows: list[dict[str, object]] = []
    filtered_features: list[dict] = []
    raw_features: list[dict] = []
    vis_images: list[Image.Image] = []
    for idx in range(len(sub_df)):
        img_t, _ = ds[idx]
        img_pil = _tensor_to_pil(img_t)
        raw_feat = feat_ds.features[idx]
        filt_feat = filter_local_features_by_mask(raw_feat, masks_square[idx])
        raw_kpts = np.asarray(raw_feat["keypoints"], dtype=np.float32)
        kept_kpts = np.asarray(filt_feat["keypoints"], dtype=np.float32)
        raw_features.append(raw_feat)
        filtered_features.append(filt_feat)
        vis_images.append(img_pil)
        rows.append(
            {
                "channel": "wt_aliked_lg",
                "image_id": str(sub_df.iloc[idx]["image_id"]),
                "raw_keypoints": int(raw_kpts.shape[0]),
                "kept_keypoints": int(kept_kpts.shape[0]),
                "retention": float(kept_kpts.shape[0] / max(1, raw_kpts.shape[0])),
                "mask_frac": float((np.asarray(masks_square[idx]) > 0).mean()),
            }
        )
    return rows, raw_features, filtered_features, vis_images, pipe.transform


def _lafs_to_xy(lafs: torch.Tensor) -> np.ndarray:
    if lafs.numel() == 0:
        return np.zeros((0, 2), dtype=np.float32)
    xy = lafs[0, :, :, 2].detach().cpu().numpy().astype(np.float32)
    return xy


def _extract_kornia_views(sub_df: pd.DataFrame, *, root: str, cfg, device: str, fullres_masks: list[np.ndarray]):
    channels = build_kornia_channels(cfg.local, device=device)
    channel = channels["kornia_keynet_adalam"]
    ds = _kornia_tensor_dataset(sub_df, root=root)

    rows: list[dict[str, object]] = []
    raw_xy_all: list[np.ndarray] = []
    kept_xy_all: list[np.ndarray] = []
    vis_images: list[Image.Image] = []
    vis_masks: list[np.ndarray] = []
    for idx in range(len(sub_df)):
        img_t, _ = ds[idx]
        raw_lafs, _, raw_hw = channel._extract_single(img_t, spot_mask_u8=None)
        masked_lafs, _, masked_hw = channel._extract_single(img_t, spot_mask_u8=fullres_masks[idx])
        vis_t = _resize_tensor_to_hw(img_t, raw_hw)
        vis_pil = _tensor_to_pil(vis_t)
        mask_u8 = channel._resize_mask(np.asarray(fullres_masks[idx], dtype=np.uint8), raw_hw)
        raw_xy = _lafs_to_xy(raw_lafs)
        kept_xy = _lafs_to_xy(masked_lafs)
        raw_xy_all.append(raw_xy)
        kept_xy_all.append(kept_xy)
        vis_images.append(vis_pil)
        vis_masks.append(mask_u8)
        rows.append(
            {
                "channel": "kornia_keynet_adalam",
                "image_id": str(sub_df.iloc[idx]["image_id"]),
                "raw_keypoints": int(raw_xy.shape[0]),
                "kept_keypoints": int(kept_xy.shape[0]),
                "retention": float(kept_xy.shape[0] / max(1, raw_xy.shape[0])),
                "mask_frac": float((mask_u8 > 0).mean()),
                "raw_hw": [int(raw_hw[0]), int(raw_hw[1])],
                "masked_hw": [int(masked_hw[0]), int(masked_hw[1])],
            }
        )
    return rows, raw_xy_all, kept_xy_all, vis_images, vis_masks


def _render_alignment_panels(
    *,
    out_dir: Path,
    sub_df: pd.DataFrame,
    mask_label: str,
    masks_square: list[np.ndarray],
    wt_vis_images: list[Image.Image],
    wt_raw_features: list[dict],
    wt_filtered_features: list[dict],
    k_vis_images: list[Image.Image],
    k_masks: list[np.ndarray],
    k_raw_xy: list[np.ndarray],
    k_kept_xy: list[np.ndarray],
) -> None:
    for idx in range(len(sub_df)):
        image_id = str(sub_df.iloc[idx]["image_id"])
        wt_mask = np.asarray(masks_square[idx], dtype=np.uint8)
        wt_raw_xy = np.asarray(wt_raw_features[idx]["keypoints"], dtype=np.float32)
        wt_kept_xy = np.asarray(wt_filtered_features[idx]["keypoints"], dtype=np.float32)

        wt_panel = [
            _with_footer(wt_vis_images[idx], [f"ALIKED raw image", f"id={image_id}"]),
            _with_footer(
                _mask_overlay(wt_vis_images[idx], wt_mask),
                [f"ALIKED {mask_label} mask", f"mask_frac={(wt_mask > 0).mean():.4f}"],
            ),
            _with_footer(
                _draw_points(wt_vis_images[idx], wt_raw_xy, color=(64, 200, 255)),
                [f"ALIKED raw keypoints={len(wt_raw_xy)}"],
            ),
            _with_footer(
                _draw_points(_mask_overlay(wt_vis_images[idx], wt_mask), wt_kept_xy, color=(80, 255, 80)),
                [
                    f"ALIKED kept keypoints={len(wt_kept_xy)}",
                    f"retention={len(wt_kept_xy) / max(1, len(wt_raw_xy)):.3f}",
                ],
            ),
        ]
        _save_horizontal_panel(wt_panel, out_dir / f"{image_id}_wt_aliked_alignment.png")

        k_panel = [
            _with_footer(k_vis_images[idx], [f"KeyNet raw image", f"id={image_id}"]),
            _with_footer(
                _mask_overlay(k_vis_images[idx], k_masks[idx]),
                [f"KeyNet {mask_label} mask", f"mask_frac={(np.asarray(k_masks[idx]) > 0).mean():.4f}"],
            ),
            _with_footer(
                _draw_points(k_vis_images[idx], k_raw_xy[idx], color=(64, 200, 255)),
                [f"KeyNet raw keypoints={len(k_raw_xy[idx])}"],
            ),
            _with_footer(
                _draw_points(_mask_overlay(k_vis_images[idx], k_masks[idx]), k_kept_xy[idx], color=(80, 255, 80)),
                [
                    f"KeyNet kept keypoints={len(k_kept_xy[idx])}",
                    f"retention={len(k_kept_xy[idx]) / max(1, len(k_raw_xy[idx])):.3f}",
                ],
            ),
        ]
        _save_horizontal_panel(k_panel, out_dir / f"{image_id}_kornia_keynet_alignment.png")


def _match_canvas(
    img0: Image.Image,
    img1: Image.Image,
    *,
    matches0: np.ndarray,
    matches1: np.ndarray,
    scores: np.ndarray,
    title_lines: list[str],
) -> Image.Image:
    left = img0.convert("RGB")
    right = img1.convert("RGB")
    gap = 24
    title_h = 36
    canvas = Image.new(
        "RGB",
        (left.size[0] + gap + right.size[0], title_h + max(left.size[1], right.size[1])),
        color=(18, 18, 18),
    )
    canvas.paste(left, (0, title_h))
    canvas.paste(right, (left.size[0] + gap, title_h))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = 6
    for line in title_lines:
        draw.text((8, y), str(line), fill=(245, 245, 245), font=font)
        y += 12

    for (x0, y0), (x1, y1), score in zip(matches0, matches1, scores):
        s = float(score)
        red = int(255 * min(1.0, max(0.0, s)))
        green = int(255 * min(1.0, max(0.0, 1.0 - s)))
        color = (red, max(green, 120), 80)
        draw.line(
            (
                float(x0),
                float(y0) + title_h,
                float(x1) + left.size[0] + gap,
                float(y1) + title_h,
            ),
            fill=color,
            width=1,
        )
    return canvas


def _render_lightglue_pair(
    *,
    out_dir: Path,
    sub_df: pd.DataFrame,
    pair_idx: tuple[int, int],
    device: str,
    vis_images: list[Image.Image],
    raw_features: list[dict],
    filtered_features: list[dict],
    cfg,
    top_matches: int,
) -> dict[str, object]:
    from wildlife_tools.data import FeatureDataset
    from wildlife_tools.similarity.pairwise.collectors import CollectAll

    a, b = pair_idx
    pair = [(0, 1)]
    matcher_raw = build_wildlife_lightglue_matcher(
        features="aliked",
        device=device,
        batch_size=1,
        num_workers=0,
        count_thresholds=cfg.local.count_thresholds,
        init_threshold=0.1,
        collector=CollectAll(),
    )
    matcher_spot = build_wildlife_lightglue_matcher(
        features="aliked",
        device=device,
        batch_size=1,
        num_workers=0,
        count_thresholds=cfg.local.count_thresholds,
        init_threshold=0.1,
        collector=CollectAll(),
    )

    meta_pair = sub_df.iloc[[a, b]].reset_index(drop=True)
    raw_ds = FeatureDataset(features=[raw_features[a], raw_features[b]], metadata=meta_pair, col_label="identity", load_label=True)
    filt_ds = FeatureDataset(features=[filtered_features[a], filtered_features[b]], metadata=meta_pair, col_label="identity", load_label=True)
    raw_matches = matcher_raw(raw_ds, raw_ds, pairs=pair)
    spot_matches = matcher_spot(filt_ds, filt_ds, pairs=pair)

    def _first(result_list):
        return result_list[0] if result_list else {"kpts0": np.zeros((0, 2), dtype=np.float32), "kpts1": np.zeros((0, 2), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}

    raw_item = _first(raw_matches)
    spot_item = _first(spot_matches)

    def _truncate(item: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        scores = np.asarray(item["scores"], dtype=np.float32)
        order = np.argsort(scores)[::-1]
        keep = order[: max(0, int(top_matches))]
        return {
            "kpts0": np.asarray(item["kpts0"], dtype=np.float32)[keep],
            "kpts1": np.asarray(item["kpts1"], dtype=np.float32)[keep],
            "scores": scores[keep],
        }

    raw_item = _truncate(raw_item)
    spot_item = _truncate(spot_item)
    image_id_a = str(sub_df.iloc[a]["image_id"])
    image_id_b = str(sub_df.iloc[b]["image_id"])
    raw_canvas = _match_canvas(
        vis_images[a],
        vis_images[b],
        matches0=raw_item["kpts0"],
        matches1=raw_item["kpts1"],
        scores=raw_item["scores"],
        title_lines=[
            f"ALIKED + LightGlue raw pair: {image_id_a} vs {image_id_b}",
            f"matches={len(raw_item['scores'])} top_matches={top_matches}",
        ],
    )
    raw_canvas.save(out_dir / f"pair_{image_id_a}_{image_id_b}_wt_aliked_raw_matches.png")

    spot_canvas = _match_canvas(
        vis_images[a],
        vis_images[b],
        matches0=spot_item["kpts0"],
        matches1=spot_item["kpts1"],
        scores=spot_item["scores"],
        title_lines=[
            f"ALIKED + LightGlue mask-filtered pair: {image_id_a} vs {image_id_b}",
            f"matches={len(spot_item['scores'])} top_matches={top_matches}",
        ],
    )
    spot_canvas.save(out_dir / f"pair_{image_id_a}_{image_id_b}_wt_aliked_mask_matches.png")

    return {
        "pair_indices_within_subset": [int(a), int(b)],
        "pair_image_ids": [image_id_a, image_id_b],
        "raw_matches": int(len(raw_item["scores"])),
        "mask_matches": int(len(spot_item["scores"])),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.root_dir:
        cfg.data.root_dir = str(args.root_dir)

    dataset, meta, _ = load_competition_metadata(cfg.data.root_dir)
    bundles = {bundle.name: bundle for bundle in list_dataset_bundles(meta, include=[args.dataset])}
    if args.dataset not in bundles:
        raise RuntimeError(f"Dataset '{args.dataset}' not found.")

    split_state = prepare_dataset_split(
        cfg=cfg,
        bundle=bundles[args.dataset],
        out_root=args.output_dir / "_split_cache",
        use_identity_cv=True,
    )
    source_df = split_state.val_df if args.split == "val" else split_state.test_df
    sub_df = _resolve_selected_rows(source_df, indices_arg=args.indices, image_ids_arg=args.image_ids)

    cache_root = (
        args.cache_root
        if args.cache_root is not None
        else EXPERIMENT_DIR / "artifacts" / args.dataset
    )
    cache_root = cache_root.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = build_or_load_spot_artifacts(
        sub_df,
        root=dataset.root,
        cfg=cfg.local.salamander_spot,
        local_long_edge=cfg.local.local_resize_long_edge,
        runtime_device=args.device,
        cache_root=cache_root,
    )
    mask_mode = str(cfg.local.salamander_spot.local_mask_mode).strip().lower()
    fullres_masks, masks_square = resolve_local_mask_artifacts(artifacts, mask_mode=mask_mode)

    wt_rows, wt_raw_features, wt_filtered_features, wt_vis_images, _ = _extract_wildlife_views(
        sub_df,
        root=dataset.root,
        cfg=cfg,
        device=args.device,
        masks_square=masks_square,
    )
    k_rows, k_raw_xy, k_kept_xy, k_vis_images, k_masks = _extract_kornia_views(
        sub_df,
        root=dataset.root,
        cfg=cfg,
        device=args.device,
        fullres_masks=fullres_masks,
    )

    _render_alignment_panels(
        out_dir=args.output_dir,
        sub_df=sub_df,
        mask_label=mask_mode,
        masks_square=masks_square,
        wt_vis_images=wt_vis_images,
        wt_raw_features=wt_raw_features,
        wt_filtered_features=wt_filtered_features,
        k_vis_images=k_vis_images,
        k_masks=k_masks,
        k_raw_xy=k_raw_xy,
        k_kept_xy=k_kept_xy,
    )

    pair_summary = None
    pair_idx = _resolve_pair_indices(sub_df, args.pair)
    if pair_idx is not None:
        pair_summary = _render_lightglue_pair(
            out_dir=args.output_dir,
            sub_df=sub_df,
            pair_idx=pair_idx,
            device=args.device,
            vis_images=wt_vis_images,
            raw_features=wt_raw_features,
            filtered_features=wt_filtered_features,
            cfg=cfg,
            top_matches=args.top_matches,
        )

    stats_df = pd.DataFrame(wt_rows + k_rows)
    stats_df.to_csv(args.output_dir / "keypoint_retention.csv", index=False)
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "local_mask_mode": mask_mode,
        "n_images": int(len(sub_df)),
        "image_ids": [str(x) for x in sub_df["image_id"].astype(str).tolist()],
        "cache_root": str(cache_root),
        "wt_aliked": {
            "raw_keypoints_mean": float(stats_df.loc[stats_df["channel"] == "wt_aliked_lg", "raw_keypoints"].mean()),
            "kept_keypoints_mean": float(stats_df.loc[stats_df["channel"] == "wt_aliked_lg", "kept_keypoints"].mean()),
            "retention_mean": float(stats_df.loc[stats_df["channel"] == "wt_aliked_lg", "retention"].mean()),
        },
        "kornia_keynet": {
            "raw_keypoints_mean": float(stats_df.loc[stats_df["channel"] == "kornia_keynet_adalam", "raw_keypoints"].mean()),
            "kept_keypoints_mean": float(stats_df.loc[stats_df["channel"] == "kornia_keynet_adalam", "kept_keypoints"].mean()),
            "retention_mean": float(stats_df.loc[stats_df["channel"] == "kornia_keynet_adalam", "retention"].mean()),
        },
        "pair": pair_summary,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
