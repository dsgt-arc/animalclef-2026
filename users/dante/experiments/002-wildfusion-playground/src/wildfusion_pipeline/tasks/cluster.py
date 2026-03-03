"""Gallery matching + clustering task"""

import pickle
import numpy as np
import pandas as pd
import luigi
from pathlib import Path
from hdbscan import HDBSCAN
from collections import Counter

from .base import BaseTask, EXTRACTOR_NAMES
from .similarity import ComputeExtractorScores, ComputeFusedSimilarity

def gallery_match(sim_test_db, db_identities, threshold=0.5):
    """
    Assign test images to known identities via vectorized gallery matching
    
    Args:
        sim_test_db: [n_test, n_db] similarity matrix (test vs database)
        db_identities: array of identity labels for each database image
        threshold: minimum calibrated score to accept a match

    Returns:
        matched_labels: dict mapping test index -> identity string
        unmatched_indices: array of test indices with no confident match
    """
    best_idx = np.argmax(sim_test_db, axis=1)
    best_score = sim_test_db[np.arange(len(sim_test_db)), best_idx]
    
    mask = best_score >= threshold
    matched = {i: str(db_identities[best_idx[i]]) for i in np.where(mask)[0]}
    unmatched = np.where(~mask)[0]
    
    return matched, unmatched

def cluster_similarity(sim, min_cluster_size=2):
    """HDBSCAN clustering with automated singleton noise handling."""
    sim = np.clip(sim, 0, None)
    mx = sim.max()
    if mx == 0:
        return np.arange(len(sim))
        
    dist = (mx - sim) / mx
    np.fill_diagonal(dist, 0.0)
    
    labels = HDBSCAN(metric="precomputed", min_cluster_size=min_cluster_size, allow_single_cluster=True).fit_predict(dist)
    
    # Assign noise points (-1) to unique singleton labels
    noise_mask = labels == -1
    n_noise = np.sum(noise_mask)
    if n_noise > 0:
        offset = max(0, labels.max() + 1)
        labels[noise_mask] = np.arange(offset, offset + n_noise)
    return labels

def cluster_graph_louvain(extractor_matrices, knn_k=15, resolution=1.0, extractor_weights=None):
    """
    Optimized kNN graph construction and Louvain community detection
    
    Args:
        extractor_matrices: {extractor_name: (N, N) similarity matrix}
        knn_k: Number of top neighbors per row to keep from each extractor
        resolution: Louvain resolution parameter (higher → more clusters)
        extractor_weights: {extractor_name: weight}. Defaults to 1.0 for all

    Returns:
        labels: (N,) integer cluster labels
    """
    import networkx as nx
    if not extractor_matrices: raise ValueError("extractor_matrices is empty")
    
    n = next(iter(extractor_matrices.values())).shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    weights = extractor_weights or {}
    k = min(knn_k, n - 1)

    for name, sim in extractor_matrices.items():
        w = weights.get(name, 1.0)
        if w <= 0: continue
        
        # Min-Max Normalize and clean
        s = np.nan_to_num(sim.copy(), nan=0.0)
        np.fill_diagonal(s, 0.0)
        if s.max() > s.min():
            s = (s - s.min()) / (s.max() - s.min())
            
        # Fast kNN selection via argpartition
        for i in range(n):
            top_j = np.argpartition(s[i], -k)[-k:]
            for j in top_j:
                if s[i, j] > 0:
                    G.add_edge(i, int(j), weight=G.get_edge_data(i, int(j), {"weight": 0})["weight"] + (w * s[i, j]))

    if G.number_of_edges() == 0: return np.arange(n)
    
    communities = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=42)
    labels = np.full(n, -1)
    for i, nodes in enumerate(communities):
        for node in nodes: labels[node] = i
        
    # Handle isolates
    isolates = np.where(labels == -1)[0]
    if len(isolates) > 0:
        labels[isolates] = np.arange(labels.max() + 1, labels.max() + 1 + len(isolates))
    return labels

class GalleryMatchAndCluster(BaseTask):
    """
    Gallery match against known identities, then cluster unmatched images
    
    Supports two clustering methods:
    - "hdbscan": density-based clustering on the fused similarity matrix.
    - "louvain": graph-based community detection on merged per-extractor kNN graphs.

    For species without training data, performs pure discovery clustering.
    Outputs a per-species submission CSV
    """
    threshold = luigi.FloatParameter(default=0.5)
    min_cluster_size = luigi.IntParameter(default=2)
    shortlist_B = luigi.IntParameter(default=20)
    num_shards = luigi.IntParameter(default=1)
    cluster_method = luigi.Parameter(default="hdbscan")
    knn_k = luigi.IntParameter(default=15)
    louvain_resolution = luigi.FloatParameter(default=1.0)
    extractor_weights = luigi.DictParameter(default={})

    def requires(self):
        common = {"species": self.species, "data_root": self.data_root, "artifact_root": self.artifact_root, 
                  "shortlist_B": self.shortlist_B, "num_shards": self.num_shards}
        deps = {"fused": ComputeFusedSimilarity(**common)}
        if self.cluster_method == "louvain":
            deps.update({f"ext_{name}": ComputeExtractorScores(extractor_name=name, **common) for name in EXTRACTOR_NAMES})
        return deps

    def output(self):
        params = f"t{self.threshold}_B{self.shortlist_B}_ns{self.num_shards}"
        if self.cluster_method == "louvain":
            name = f"submission_{params}_louvain_k{self.knn_k}_r{self.louvain_resolution}.csv"
        else:
            name = f"submission_{params}_mcs{self.min_cluster_size}.csv"
        return self.output_path("results", name)

    def run(self):
        inputs = self.input()
        with open(inputs["fused"]["metadata"].path, "rb") as f:
            meta = pickle.load(f)
        
        ids = meta["test_image_ids"]
        res = self._run_louvain(inputs, meta, ids) if self.cluster_method == "louvain" else self._run_hdbscan(inputs["fused"], meta, ids)
        
        df = pd.DataFrame(res)
        self.output().path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.output().path, index=False)

    def _run_hdbscan(self, fused_in, meta, ids):
        sim_tt = np.load(fused_in["test_test"].path)
        results = []
        
        if self.has_train:
            matched, unmatched = gallery_match(np.load(fused_in["test_train"].path), meta["train_identities"], self.threshold)
            results = [{"image_id": ids[i], "cluster": f"cluster_{self.species}_{id}"} for i, id in matched.items()]
        else:
            unmatched = np.arange(len(ids))

        if len(unmatched) > 0:
            labels = cluster_similarity(sim_tt[np.ix_(unmatched, unmatched)], self.min_cluster_size)
            p = f"cluster_{self.species}_" + ("new_" if self.has_train else "")
            results.extend([{"image_id": ids[idx], "cluster": f"{p}{labels[j]}"} for j, idx in enumerate(unmatched)])
        return results

    def _run_louvain(self, inputs, meta, ids):
        """
        Cluster-first-then-match: Louvain on ALL test images, then propagate
        gallery identities to clusters via majority vote
        """
        ext_mats = {n: np.load(inputs[f"ext_{n}"]["test_test"].path) for n in EXTRACTOR_NAMES}
        labels = cluster_graph_louvain(ext_mats, self.knn_k, self.louvain_resolution, self.extractor_weights)

        conf_id = None
        if self.has_train:
            sim_tr = np.load(inputs["fused"]["test_train"].path)
            b_idx = np.argmax(sim_tr, axis=1)
            mask = np.max(sim_tr, axis=1) >= self.threshold
            conf_id = np.where(mask, meta["train_identities"][b_idx].astype(str), None)

        results, discovery_count = [], 0
        for lab in np.unique(labels):
            members = np.where(labels == lab)[0]
            cid = None
            if conf_id is not None:
                votes = [v for v in conf_id[members] if v is not None]
                if votes: cid = Counter(votes).most_common(1)[0][0]
            
            if cid:
                cname = f"cluster_{self.species}_{cid}"
            else:
                p = f"cluster_{self.species}_" + ("new_" if self.has_train else "")
                cname, discovery_count = f"{p}{discovery_count}", discovery_count + 1
            
            results.extend([{"image_id": ids[m], "cluster": cname} for m in members])
        return results