#!/usr/bin/env python3
"""Compute k-NN retrieval using precomputed embeddings and apply isotonic calibration.

Usage:
  python src/knn_calibrate.py --emb artifacts/mega/embeddings.npy --paths artifacts/mega/paths.txt --k 1 --out artifacts/mega/results.json
"""
import argparse
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.isotonic import IsotonicRegression
import json


def load_paths(pathfile):
    with open(pathfile, 'r') as f:
        return [l.strip() for l in f.readlines()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--emb', required=True)
    p.add_argument('--paths', required=True)
    p.add_argument('--k', type=int, default=1)
    p.add_argument('--out', default='artifacts/mega/knn_results.json')
    args = p.parse_args()

    embs = np.load(args.emb)
    paths = load_paths(args.paths)

    # use cosine similarity via normalization
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    embs_norm = embs / (norms + 1e-12)

    nbrs = NearestNeighbors(n_neighbors=args.k+1, metric='cosine').fit(embs_norm)
    distances, indices = nbrs.kneighbors(embs_norm)

    # distances are cosine distances; convert to similarity
    similarities = 1.0 - distances[:,1:args.k+1]
    neighbors = indices[:,1:args.k+1]

    # simple top-1 accuracy estimate when labels are present in filename (optional)
    # extract label heuristic: parent folder name
    labels = [p.split('/')[-2] if '/' in p else 'unknown' for p in paths]
    # compute top-1
    top1 = 0
    for i in range(len(labels)):
        nb = neighbors[i,0]
        if labels[i] == labels[nb]:
            top1 += 1
    acc = top1 / len(labels)

    # isotonic calibration example on similarities -> binary same/different
    # create training pairs (self vs neighbor)
    y_scores = similarities[:,0]
    y_true = [1 if labels[i] == labels[neighbors[i,0]] else 0 for i in range(len(labels))]
    ir = IsotonicRegression(out_of_bounds='clip')
    try:
        ir.fit(y_scores, y_true)
        calibrated = ir.predict(y_scores).tolist()
    except Exception:
        calibrated = None

    out = {
        'n_images': len(labels),
        'top1': acc,
        'k': args.k,
        'calibrated_scores': calibrated,
    }

    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print('Wrote results to', args.out)

if __name__ == '__main__':
    main()
