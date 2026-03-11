#!/usr/bin/env python3
"""Extract MegaDescriptor-L-384 embeddings for a dataset directory or metadata CSV.

Saves embeddings as numpy arrays and a CSV mapping image -> embedding index.
Usage:
  python src/extract_megadescriptor.py --data-root ~/scratch/animalclef-2026 --out-dir artifacts/megaL384 --extractor megadescriptor-l-384
"""
import argparse
import os
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch
import timm
import torchvision.transforms as T

MEGA_MEAN = (0.485, 0.456, 0.406)
MEGA_STD = (0.229, 0.224, 0.225)


def megadescriptor_transform(img_size: int):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=MEGA_MEAN, std=MEGA_STD),
    ])


def load_model(hf_id: str, device: str = "cuda"):
    # hf_id example: 'hf-hub:BVRA/MegaDescriptor-L-384'
    model = timm.create_model(hf_id, pretrained=True, num_classes=0)
    model.eval()
    model.to(device)
    return model


def iter_images_from_dir(root: Path):
    for p in sorted(root.rglob("*.jpg")):
        yield p


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--out-dir', default='artifacts/mega')
    p.add_argument('--extractor', default='megadescriptor-l-384')
    p.add_argument('--img-size', type=int, default=384)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # map extractor alias to HF id (keep simple mapping for MegaDescriptor)
    hf_map = {
        'megadescriptor-l-384': 'hf-hub:BVRA/MegaDescriptor-L-384'
    }
    if args.extractor not in hf_map:
        raise ValueError('Unknown extractor: ' + args.extractor)
    hf_id = hf_map[args.extractor]

    device = args.device if torch.cuda.is_available() else 'cpu'
    model = load_model(hf_id, device=device)
    transform = megadescriptor_transform(args.img_size)

    # collect image paths (assume images/ subfolders or train/test folders)
    imgs = list(iter_images_from_dir(data_root))
    if len(imgs) == 0:
        # fallback to images/*/*/train etc
        for sub in ['images', 'images/*/train', 'images/*/test', 'train', 'test']:
            imgs = list(data_root.glob(sub))
            if imgs:
                break
    if len(imgs) == 0:
        raise RuntimeError('No images found under ' + str(data_root))

    embeddings = []
    paths = []

    bs = args.batch_size
    for i in tqdm(range(0, len(imgs), bs)):
        batch_paths = imgs[i:i+bs]
        batch_imgs = []
        for pth in batch_paths:
            img = Image.open(pth).convert('RGB')
            batch_imgs.append(transform(img))
        batch_tensor = torch.stack(batch_imgs, dim=0).to(device)
        with torch.no_grad():
            feat = model(batch_tensor)
            # ensure features are cpu numpy
            feat = feat.cpu().numpy()
        embeddings.append(feat)
        paths.extend([str(p) for p in batch_paths])

    embs = np.vstack(embeddings)
    np.save(out_dir / 'embeddings.npy', embs)
    # save paths mapping
    with open(out_dir / 'paths.txt', 'w') as f:
        for p in paths:
            f.write(p + '\n')
    print('Saved', embs.shape, 'embeddings to', out_dir)


if __name__ == '__main__':
    main()
