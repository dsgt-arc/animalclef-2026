#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torchvision.transforms as T
import timm

MEGA_MEAN = (0.485, 0.456, 0.406)
MEGA_STD = (0.229, 0.224, 0.225)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--metadata", required=True)
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--device", default="cuda")
    return p.parse_args()

def transform():
    return T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=MEGA_MEAN, std=MEGA_STD)
    ])

def load_model(device):
    model = timm.create_model(
        "hf-hub:BVRA/MegaDescriptor-L-384",
        pretrained=True,
        num_classes=0
    )
    model.eval().to(device)
    return model

@torch.no_grad()
def embed(paths, model, tfm, device, batch_size):
    embs = []
    for i in tqdm(range(0, len(paths), batch_size)):
        batch = []
        for p in paths[i:i+batch_size]:
            img = Image.open(p).convert("RGB")
            batch.append(tfm(img))
        x = torch.stack(batch).to(device)
        feat = model(x).cpu().numpy()
        embs.append(feat)
    return np.vstack(embs)

def l2norm(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def main():
    args = parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"

    root = Path(args.data_root)
    meta = pd.read_csv(args.metadata)

    train_df = meta[meta["split"] == "train"]
    test_df = meta[meta["split"] == "test"]

    train_paths = [root / p for p in train_df["path"]]
    test_paths = [root / p for p in test_df["path"]]

    train_ids = train_df["identity"].tolist()

    model = load_model(device)
    tfm = transform()

    print("Embedding train...")
    train_emb = embed(train_paths, model, tfm, device, args.batch_size)

    print("Embedding test...")
    test_emb = embed(test_paths, model, tfm, device, args.batch_size)

    train_emb = l2norm(train_emb)
    test_emb = l2norm(test_emb)

    print("Computing cosine similarity...")
    sims = test_emb @ train_emb.T

    preds = []
    for i in range(len(test_paths)):
        idx = np.argmax(sims[i])
        score = sims[i, idx]
        pred_id = train_ids[idx] if score >= args.threshold else "new"
        preds.append(pred_id)

    submission = pd.DataFrame({
        "image_id": test_df["image_id"],
        "identity": preds
    })

    submission.to_csv(args.out, index=False)
    print("Saved submission to", args.out)

if __name__ == "__main__":
    main()