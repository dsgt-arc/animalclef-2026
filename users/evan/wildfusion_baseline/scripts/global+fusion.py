# ## AnimalCLEF 2026 — Discovery with WildFusion
#
# Uses `wildlife-tools`' native WildFusion pipeline:
# - Global: MegaDescriptor-L-384 or MiewID cosine similarity
# - Local: ALIKED + LightGlue matching (via gluefactory)
# - Fusion: Isotonic calibration + equal-weight score fusion
# - Clustering: Agglomerative on the fused similarity matrix

# ## Imports

import os
import hashlib
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import normalize
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    v_measure_score,
    homogeneity_score,
    completeness_score,
)
import timm
from transformers import AutoModel
import transformers.modeling_utils  # Import for patching

from wildlife_datasets.datasets import AnimalCLEF2026
from wildlife_tools.data.dataset import ImageDataset, FeatureDataset
from wildlife_tools.features import DeepFeatures, AlikedExtractor, SuperPointExtractor
from wildlife_tools.similarity import CosineSimilarity, MatchLightGlue
from wildlife_tools.similarity.wildfusion import SimilarityPipeline, WildFusion
from wildlife_tools.similarity.calibration import IsotonicCalibration

## Config

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 256
NUM_WORKERS = 4
FUSION_MU = 0.45
ROOT_DIR = os.path.expanduser(
    os.environ.get("ANIMALCLEF_DATA_ROOT", "~/scratch/animalclef/animalclef2026")
)
FEATURE_CACHE_DIR = os.path.join(ROOT_DIR, "cache", "features", "global_fusion")


def _dataset_fingerprint(dataset):
    cols = [c for c in ["image_id", "path", "identity", "dataset", "split"] if c in dataset.metadata.columns]
    meta = dataset.metadata[cols].astype(str) if cols else dataset.metadata.astype(str)
    payload = meta.to_csv(index=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


class CachedExtractor:
    """Disk + memory cache wrapper around wildlife-tools extractors."""

    def __init__(self, extractor, cache_name):
        self.extractor = extractor
        self.cache_name = cache_name
        self._memory_cache = {}

    def __call__(self, dataset):
        fingerprint = _dataset_fingerprint(dataset)
        cache_key = f"{self.cache_name}_{fingerprint}"

        if cache_key in self._memory_cache:
            return self._memory_cache[cache_key]

        cache_path = os.path.join(FEATURE_CACHE_DIR, f"{cache_key}.pkl")
        if os.path.exists(cache_path):
            features = FeatureDataset.from_file(cache_path)
            self._memory_cache[cache_key] = features
            return features

        os.makedirs(FEATURE_CACHE_DIR, exist_ok=True)
        features = self.extractor(dataset)
        features.save(cache_path)
        self._memory_cache[cache_key] = features
        return features

# Per-species configuration
SPECIES_CONFIG = {
    "LynxID2025": {
        "model_type": "miewid",
        "threshold": 0.35,
        "image_size": 512,
        "qe_k": 5,
        "local_features": "aliked",
        "B": 5,
    },
    "SalamanderID2025": {
        "model_type": "megadescriptor",
        "threshold": 0.25,
        "image_size": 384,
        "qe_k": 3,
        "local_features": "aliked",
        "B": 5,
    },
    "SeaTurtleID2022": {
        "model_type": "megadescriptor",
        "threshold": 0.45,
        "image_size": 384,
        "qe_k": 8,
        "local_features": "aliked",
        "B": 5,
    },
    "TexasHornedLizards": {
        "model_type": "miewid",
        "threshold": 0.30,
        "image_size": 512,
        "qe_k": 5,
        "local_features": "aliked",
        "B": 5,
    },
}

## Model Wrappers & Patching

# Monkey-patch transformers to fix MiewIdNet loading crash
if not hasattr(transformers.modeling_utils.PreTrainedModel, "_patched_for_miewid"):
    _original_mark_tied = transformers.modeling_utils.PreTrainedModel.mark_tied_weights_as_initialized

    def _patched_mark_tied(self):
        # Ensure required attributes exist before the check runs
        if not hasattr(self, "all_tied_weights_keys"):
            self.all_tied_weights_keys = {}
        if not hasattr(self, "_tied_weights_keys"):
             self._tied_weights_keys = []
        _original_mark_tied(self)

    transformers.modeling_utils.PreTrainedModel.mark_tied_weights_as_initialized = _patched_mark_tied
    transformers.modeling_utils.PreTrainedModel._patched_for_miewid = True

class MiewIDWrapper(nn.Module):
    """Wrapper for MiewID to work with wildlife-tools DeepFeatures."""
    def __init__(self):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(
            "conservationxlabs/miewid-msv3", trust_remote_code=True
        )
        # Attributes are now handled by the patch above

    def forward(self, x):
        return self.backbone(x)


def get_global_model(model_type):
    """Return a (model, image_size) tuple for the global descriptor."""
    if model_type == "miewid":
        model = MiewIDWrapper()
        return model, 512
    else:
        model = timm.create_model(
            "hf-hub:BVRA/MegaDescriptor-L-384", num_classes=0, pretrained=True
        )
        return model, 384

# ## Build WildFusion Pipelines per Species

def build_wildfusion_for_species(config):
    """
    Build a WildFusion instance for a species config.

    Returns (wildfusion, priority_pipeline) where wildfusion
    has .fit_calibration() and .__call__() methods.
    """
    model_type = config["model_type"]
    image_size = config["image_size"]
    local_features = config.get("local_features", "aliked")

    # --- Global (priority) pipeline ---
    global_model, _ = get_global_model(model_type)
    global_extractor = CachedExtractor(
        DeepFeatures(
            model=global_model,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            device=DEVICE.type,
        ),
        cache_name=f"global_{model_type}_{image_size}",
    )
    global_transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    priority_pipeline = SimilarityPipeline(
        matcher=CosineSimilarity(),
        extractor=global_extractor,
        transform=global_transform,
    )

    # --- Calibrated pipelines ---
    calibrated_pipelines = []

    # 1) Global pipeline with calibration
    calibrated_pipelines.append(
        SimilarityPipeline(
            matcher=CosineSimilarity(),
            extractor=global_extractor,
            transform=global_transform,
            calibration=IsotonicCalibration(),
        )
    )

    # 2) Local LightGlue pipeline(s) with calibration
    if local_features:
        local_transform = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
        ])

        if local_features == "aliked":
            local_extractor = AlikedExtractor(device=DEVICE.type)
        elif local_features == "superpoint":
            local_extractor = SuperPointExtractor(device=DEVICE.type)
        else:
            local_extractor = AlikedExtractor(device=DEVICE.type)

        local_extractor = CachedExtractor(
            local_extractor,
            cache_name=f"local_{local_features}_512",
        )

        calibrated_pipelines.append(
            SimilarityPipeline(
                matcher=MatchLightGlue(
                    features=local_features,
                    device=DEVICE.type,
                    batch_size=BATCH_SIZE,
                ),
                extractor=local_extractor,
                transform=local_transform,
                calibration=IsotonicCalibration(),
            )
        )

    wildfusion = WildFusion(
        calibrated_pipelines=calibrated_pipelines,
        priority_pipeline=priority_pipeline,
    )

    return wildfusion

# ## Query Expansion


def query_expansion(features, k=5, alpha=0.5):
    """Average query expansion: blend each embedding with its k nearest neighbors."""
    if k == 0:
        return features
    sim_matrix = np.dot(features, features.T)
    knn_indices = np.argsort(sim_matrix, axis=1)[:, -k:]
    expanded = np.zeros_like(features)
    for i in range(features.shape[0]):
        expanded[i] = features[i] + alpha * np.mean(features[knn_indices[i]], axis=0)
    return normalize(expanded, axis=1, norm="l2")


def run_wildfusion(wf, dataset0, dataset1, B=None, mu=None):
    """Run WildFusion; use weighted global/local fusion when mu is set."""
    if mu is None:
        return wf(dataset0, dataset1, B=B)

    pairs = wf.get_priority_pairs(dataset0, dataset1, B=B) if B is not None else None
    scores = [pipeline(dataset0, dataset1, pairs=pairs) for pipeline in wf.calibrated_pipelines]

    if len(scores) == 1:
        score_combined = scores[0]
    else:
        global_score = scores[0]
        local_score = np.mean(scores[1:], axis=0)
        score_combined = mu * global_score + (1.0 - mu) * local_score

    return np.where(np.isnan(score_combined), -np.inf, score_combined)

# ## Helper: Build ImageDataset from metadata subset

# %%
def make_image_dataset(metadata_subset, root_dir, transform=None):
    """
    Create a wildlife_tools ImageDataset from an AnimalCLEF2026 metadata subset.
    """
    df = metadata_subset.copy()
    # ImageDataset expects 'path' column relative to root
    return ImageDataset(df, root_dir, transform=transform)

# ## Clustering Utilities

def cluster_with_threshold(sim_matrix, threshold):
    """Run agglomerative clustering on a similarity matrix."""
    dist_matrix = np.clip(1.0 - sim_matrix, 0, 1)
    labels = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    ).fit_predict(dist_matrix)
    return labels


def cluster_and_format(labels, image_ids, species):
    """Format cluster labels into a submission DataFrame."""
    return pd.DataFrame({
        "image_id": image_ids,
        "cluster": [f"cluster_{species}_{lbl}" for lbl in labels],
    })

# ## Validation Metrics


def evaluate_clustering(true_labels, pred_labels):
    """Compute standard clustering quality metrics."""
    return {
        "NMI": normalized_mutual_info_score(true_labels, pred_labels),
        "ARI": adjusted_rand_score(true_labels, pred_labels),
        "V-measure": v_measure_score(true_labels, pred_labels),
        "Homogeneity": homogeneity_score(true_labels, pred_labels),
        "Completeness": completeness_score(true_labels, pred_labels),
        "Num Predicted": len(np.unique(pred_labels)),
        "Num True": len(np.unique(true_labels)),
    }


def sweep_thresholds(sim_matrix, true_labels, thresholds=None):
    """Try a range of distance thresholds and report metrics for each."""
    if thresholds is None:
        thresholds = np.arange(0.10, 0.70, 0.05)
    rows = []
    for t in thresholds:
        pred = cluster_with_threshold(sim_matrix, t)
        metrics = evaluate_clustering(true_labels, pred)
        metrics["threshold"] = round(t, 3)
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("threshold")

# ## Load Dataset

# %%
if not os.path.isdir(ROOT_DIR):
    raise FileNotFoundError(
        f"Data root not found: {ROOT_DIR}. "
        "Set ANIMALCLEF_DATA_ROOT to the AnimalCLEF2026 directory that contains metadata.csv."
    )

if not os.path.isfile(os.path.join(ROOT_DIR, "metadata.csv")):
    raise FileNotFoundError(
        f"metadata.csv not found in {ROOT_DIR}. "
        "Set ANIMALCLEF_DATA_ROOT to the AnimalCLEF2026 directory."
    )

print("Loading AnimalCLEF2026 dataset...")
full_dataset = AnimalCLEF2026(root=ROOT_DIR, transform=None, load_label=True)

train_meta = full_dataset.metadata[full_dataset.metadata["split"] == "train"].copy()
test_meta = full_dataset.metadata[full_dataset.metadata["split"] == "test"].copy()

root = full_dataset.root if hasattr(full_dataset, 'root') else ROOT_DIR

print(f"Train images: {len(train_meta)}")
print(f"Test images:  {len(test_meta)}")
print(f"Species:      {list(test_meta['dataset'].unique())}")

# ---
# # PART A — Validation on Train Split
#
# 1. For each species, build a WildFusion pipeline.
# 2. Fit isotonic calibration on the labeled train split.
# 3. Get the fused similarity matrix and evaluate clustering.
# 4. Sweep thresholds to find optimal per-species values.

# %%
val_meta = train_meta[train_meta["identity"].notna()].copy()
val_meta = val_meta[val_meta["identity"] != "unknown"]

val_results = {}

for species in val_meta["dataset"].unique():
    cfg = SPECIES_CONFIG.get(species)
    if cfg is None:
        print(f"\n  No config for {species}, skipping.")
        continue

    print(f"\n{'='*60}")
    print(f"  VALIDATING: {species}")
    print(f"{'='*60}")

    # Subset metadata
    sp_meta = val_meta[val_meta["dataset"] == species]
    true_ids = sp_meta["identity"].values
    print(f"  Images: {len(sp_meta)} | True individuals: {len(np.unique(true_ids))}")

    if len(sp_meta) < 10:
        print(f"  Too few labeled images, skipping.")
        continue

    # Build ImageDataset for wildlife-tools
    sp_wt_dataset = make_image_dataset(sp_meta, root)

    # Build WildFusion pipeline for this species
    print(f"  Building WildFusion pipeline ({cfg['model_type']} + {cfg['local_features']})...")
    wf = build_wildfusion_for_species(cfg)

    # Fit isotonic calibration on the train split
    # For discovery (query == database), we pass the same dataset twice.
    # The calibration learns from the labeled identities.
    print(f"  Fitting calibration...")
    wf.fit_calibration(sp_wt_dataset, sp_wt_dataset)

    # Get the fused similarity matrix
    B = cfg.get("B", 0)
    mu = cfg.get("mu", FUSION_MU)
    print(f"  Computing fused similarity (B={B}, mu={mu})...")
    fused_sim = run_wildfusion(wf, sp_wt_dataset, sp_wt_dataset, B=B, mu=mu)

    # Evaluate at current threshold
    pred_labels = cluster_with_threshold(fused_sim, cfg["threshold"])
    metrics = evaluate_clustering(true_ids, pred_labels)

    print(f"\n  Results @ threshold={cfg['threshold']}:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")

    # Threshold sweep
    print(f"\n  Threshold Sweep:")
    sweep_df = sweep_thresholds(fused_sim, true_ids)
    display_cols = ["NMI", "ARI", "V-measure", "Num Predicted", "Num True"]
    print(sweep_df[display_cols].to_string())

    best_thresh = sweep_df["NMI"].idxmax()
    print(f"\n  Best NMI threshold: {best_thresh} "
          f"(NMI={sweep_df.loc[best_thresh, 'NMI']:.4f}, "
          f"ARI={sweep_df.loc[best_thresh, 'ARI']:.4f})")

    val_results[species] = {
        "wildfusion": wf,
        "current_metrics": metrics,
        "sweep_threshold": sweep_df,
        "best_threshold": best_thresh,
        "fused_sim": fused_sim,
        "true_ids": true_ids,
    }

    torch.cuda.empty_cache()

# ## Validation Summary

# %%
print(f"\n{'='*70}")
print("  VALIDATION SUMMARY")
print(f"{'='*70}\n")

summary_rows = []
for species, res in val_results.items():
    cfg = SPECIES_CONFIG[species]
    m = res["current_metrics"]
    summary_rows.append({
        "Species": species,
        "Model": cfg["model_type"],
        "Local": cfg.get("local_features", "none"),
        "Thresh": cfg["threshold"],
        "NMI": round(m["NMI"], 4),
        "ARI": round(m["ARI"], 4),
        "Pred/True": f"{m['Num Predicted']}/{m['Num True']}",
        "Best Thresh": res["best_threshold"],
    })

summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

# ## (Optional) Update Config with Best Thresholds
#
# Uncomment to auto-update thresholds from validation.

# %%
# for species, res in val_results.items():
#     old_t = SPECIES_CONFIG[species]["threshold"]
#     new_t = res["best_threshold"]
#     if old_t != new_t:
#         print(f"{species}: threshold {old_t} -> {new_t}")
#         SPECIES_CONFIG[species]["threshold"] = new_t

print("Current SPECIES_CONFIG:")
for sp, cfg in SPECIES_CONFIG.items():
    print(f"  {sp}: threshold={cfg['threshold']}")

# ---
# # PART B — Test Inference & Submission
#
# For each species:
# 1. Reuse the WildFusion pipeline (already calibrated on train).
# 2. Compute fused similarity on the test split.
# 3. Cluster and format results.

# %%
print("Running test pipeline...\n")
results = []

for species in test_meta["dataset"].unique():
    print(f"\n  Processing: {species}")
    cfg = SPECIES_CONFIG.get(species)

    sp_meta = test_meta[test_meta["dataset"] == species]

    # Build ImageDataset
    sp_wt_dataset = make_image_dataset(sp_meta, root)

    # Build or reuse WildFusion pipeline
    # If we validated, reuse the calibrated pipeline; otherwise build fresh
    if species in val_results:
        wf = val_results[species]["wildfusion"]
        print(f"    Reusing calibrated WildFusion from validation.")
    else:
        print(f"    Building fresh WildFusion (no calibration data).")
        wf = build_wildfusion_for_species(cfg)

    # Compute fused similarity
    B = cfg.get("B", 0)
    mu = cfg.get("mu", FUSION_MU)
    print(f"    Computing fused similarity (B={B}, mu={mu})...")
    fused_sim = run_wildfusion(wf, sp_wt_dataset, sp_wt_dataset, B=B, mu=mu)

    # Cluster
    labels = cluster_with_threshold(fused_sim, cfg["threshold"])
    print(f"    Found {len(np.unique(labels))} individuals from {len(sp_meta)} images.")

    results.append(cluster_and_format(labels, sp_meta["image_id"].values, species))

    torch.cuda.empty_cache()

print("\nDone!")

# ## Submission

# %%
preds = pd.concat(results)
sample_sub = pd.read_csv(os.path.join(ROOT_DIR, "sample_submission.csv"))

pred_map = dict(zip(preds["image_id"], preds["cluster"]))
sample_sub["cluster"] = sample_sub["image_id"].map(pred_map).fillna("cluster_error_0")

sample_sub.to_csv("submission.csv", index=False)
print(f"'submission.csv' generated! ({len(sample_sub)} rows)")

# ## Sanity Check

# %%
print("Sanity Check:")
print(f"  Total rows:          {len(sample_sub)}")
print(f"  Unique clusters:     {sample_sub['cluster'].nunique()}")
print(f"  Error clusters:      {(sample_sub['cluster'] == 'cluster_error_0').sum()}")
print(f"  Null values:         {sample_sub['cluster'].isna().sum()}")
print(f"\nClusters per species:")
for species in test_meta["dataset"].unique():
    sp_clusters = sample_sub[sample_sub["cluster"].str.contains(species)]["cluster"].nunique()
    sp_count = len(test_meta[test_meta["dataset"] == species])
    print(f"  {species}: {sp_clusters} individuals from {sp_count} images")
