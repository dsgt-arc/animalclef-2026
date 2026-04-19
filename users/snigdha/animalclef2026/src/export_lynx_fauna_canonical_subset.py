#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


sys.path.insert(0, str(Path(__file__).resolve().parent))

from lynx_pipeline.config import PipelineConfig
from lynx_pipeline.structure import FaunaStructure


@dataclass
class ExportItem:
    image_path: str
    identity: str
    subset_index: int
    source_relpath: str
    source_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Fauna canonical assets for a balanced lynx subset.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--metadata", type=str, default="metadata.csv")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--identities", type=int, default=8)
    parser.add_argument("--images-per-identity", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-masks", action="store_true")
    parser.add_argument("--texture-resolution", type=int, default=512)
    return parser.parse_args()


def build_cfg(args: argparse.Namespace) -> PipelineConfig:
    cache_dir = Path(args.cache_dir) if args.cache_dir else PipelineConfig.cache_dir
    cfg = PipelineConfig(
        data_dir=Path(args.data_dir),
        metadata_csv=args.metadata,
        output_dir=Path(args.output_dir),
        cache_dir=cache_dir,
        device=args.device,
    )
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def select_subset(cfg: PipelineConfig, identities: int, images_per_identity: int, seed: int) -> list[ExportItem]:
    meta = pd.read_csv(cfg.data_dir / cfg.metadata_csv)
    lynx_train = meta[(meta["species"] == "lynx") & (meta["split"] == "train")].dropna(subset=["identity"]).copy()
    rng = random.Random(seed)

    grouped = []
    for identity, group in lynx_train.groupby("identity"):
        rows = group.to_dict("records")
        if len(rows) >= min(3, images_per_identity):
            grouped.append((identity, rows))

    if len(grouped) < identities:
        raise ValueError(f"Requested {identities} identities but only found {len(grouped)} eligible identities")

    rng.shuffle(grouped)
    selected = grouped[:identities]
    items: list[ExportItem] = []
    subset_index = 0
    for identity, rows in selected:
        rng.shuffle(rows)
        for row in rows[:images_per_identity]:
            items.append(
                ExportItem(
                    image_path=str(cfg.data_dir / row["path"]),
                    identity=str(identity),
                    subset_index=subset_index,
                    source_relpath=str(row["path"]),
                    source_name=Path(row["path"]).name,
                )
            )
            subset_index += 1
    return items


def load_mask(image_path: str, cfg: PipelineConfig) -> np.ndarray | None:
    cached = cfg.cache_dir / "masks" / f"{Path(image_path).stem}_mask.npz"
    if cached.exists():
        return np.load(cached)["mask"]
    return None


def save_image_copy(src_path: str, out_path: Path, mask: np.ndarray | None = None) -> None:
    img = Image.open(src_path).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    if mask is not None:
        arr = np.array(img)
        masked = arr * np.stack([mask] * 3, axis=-1)
        Image.fromarray(masked.astype(np.uint8)).save(out_path.with_name(out_path.stem + "_masked.png"))


def save_pose_metadata(out_path: Path, pose_raw: np.ndarray, pose: np.ndarray, campos: np.ndarray, aux: dict) -> None:
    payload = {
        "pose_raw": pose_raw.tolist(),
        "pose": pose.tolist(),
        "campos": campos.tolist(),
        "aux": {k: (v.tolist() if hasattr(v, "tolist") else str(v)) for k, v in aux.items()},
    }
    out_path.write_text(json.dumps(payload, indent=2))


def save_canonical_assets(
    out_dir: Path,
    shape,
    texture,
    im_features,
    texture_resolution: int,
) -> dict[str, int | bool]:
    tmp_shape = shape.get_n(0).clone()
    tmp_shape.material = texture

    from model.render import material
    from model.utils import misc  # imported from vendor sys.path set by FaunaStructure

    misc.save_obj(
        out_dir,
        tmp_shape,
        save_material=False,
        feat=None,
        suffix="mesh",
        fnames=["canonical"],
    )
    material.save_mtl(
        str(out_dir / "canonical.mtl"),
        tmp_shape.material,
        mesh=tmp_shape,
        feat=im_features[:1] if im_features is not None else None,
        resolution=[texture_resolution, texture_resolution],
    )

    return {
        "has_texture": tmp_shape.material is not None,
        "vertex_count": int(tmp_shape.v_pos.shape[1]) if tmp_shape.v_pos is not None else 0,
        "face_count": int(tmp_shape.t_pos_idx.shape[1]) if tmp_shape.t_pos_idx is not None else 0,
        "has_uv": bool(tmp_shape.v_tex is not None and tmp_shape.t_tex_idx is not None),
    }


def export_single(item: ExportItem, fauna: FaunaStructure, cfg: PipelineConfig, args: argparse.Namespace) -> dict:
    out_dir = cfg.output_dir / f"{item.subset_index:03d}_{item.identity}_{Path(item.source_name).stem}"
    out_dir.mkdir(parents=True, exist_ok=True)

    mask = load_mask(item.image_path, cfg) if args.use_masks else None
    save_image_copy(item.image_path, out_dir / "input.png", mask=mask)

    model = fauna.model
    img = Image.open(item.image_path).convert("RGB")
    if mask is not None:
        arr = np.array(img)
        arr = arr * np.stack([mask] * 3, axis=-1)
        img = Image.fromarray(arr)

    tensor = torch.nn.functional.interpolate(
        torch.from_numpy(np.array(img)).float().permute(2, 0, 1).unsqueeze(0) / 255.0,
        size=(256, 256),
        mode="bilinear",
        align_corners=False,
    ).unsqueeze(1).to(fauna.device)

    with torch.no_grad():
        prior_shape, _dino_pred, bank_embedding = model.netBase(
            total_iter=fauna._total_iter,
            is_training=False,
            batch=[tensor],
            bank_enc=model.netInstance.netEncoder,
        )
        (
            shape,
            pose_raw,
            pose,
            mvp,
            w2c,
            campos,
            texture,
            im_features,
            deform,
            arti_params,
            light,
            forward_aux,
        ) = model.netInstance(tensor, prior_shape, fauna._epoch, fauna._total_iter, is_training=False)

    mesh_stats = save_canonical_assets(out_dir, shape, texture, im_features, args.texture_resolution)

    save_pose_metadata(
        out_dir / "pose.json",
        pose_raw[0].detach().cpu().numpy(),
        pose[0].detach().cpu().numpy(),
        campos[0].detach().cpu().numpy(),
        forward_aux,
    )
    np.save(out_dir / "class_vector.npy", bank_embedding[0].detach().cpu().numpy())
    if deform is not None:
        np.save(out_dir / "deform.npy", deform[0].detach().cpu().numpy())
    np.save(out_dir / "vertices.npy", shape.v_pos[0].detach().cpu().numpy())
    np.save(out_dir / "faces.npy", shape.t_pos_idx[0].detach().cpu().numpy())
    np.save(out_dir / "mvp.npy", mvp[0].detach().cpu().numpy())
    np.save(out_dir / "w2c.npy", w2c[0].detach().cpu().numpy())

    return {
        "identity": item.identity,
        "source_image": item.source_relpath,
        "output_dir": str(out_dir),
        "has_mask": mask is not None,
        "has_deform": deform is not None,
        **mesh_stats,
    }


def main() -> None:
    args = parse_args()
    cfg = build_cfg(args)
    subset = select_subset(cfg, args.identities, args.images_per_identity, args.seed)
    fauna = FaunaStructure(cfg)

    manifest = {
        "config": {
            "data_dir": str(cfg.data_dir),
            "metadata": cfg.metadata_csv,
            "identities": args.identities,
            "images_per_identity": args.images_per_identity,
            "seed": args.seed,
            "use_masks": args.use_masks,
            "texture_resolution": args.texture_resolution,
        },
        "items": [],
    }

    for item in subset:
        record = export_single(item, fauna, cfg, args)
        manifest["items"].append(record)

    (cfg.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"output_dir": str(cfg.output_dir), "n_items": len(manifest["items"])}, indent=2))


if __name__ == "__main__":
    main()