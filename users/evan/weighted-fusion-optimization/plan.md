# AnimalCLEF 2026 Technical Plan

This plan is a step-by-step, implementation-level upgrade path for your current pipeline.
It is explicitly grounded in:

- the 1st-place AnimalCLEF 2025 report (paper_251),
- Kornia local-feature and matching APIs,
- wildlife-tools extraction, matching, calibration, and fusion APIs.

The target is a robust coarse-to-fine pipeline that supports both agglomerative clustering and Chinese Whispers clustering, with clear criteria for when to use each.

---

## 1) What to port from the 2025 first-place system

From the 1st-place 2025 report, these are the key components to replicate/adapt:

1. Top-B candidate shortlist from global embeddings (they report B=50 in their final table).
2. Global embedder upgrade from MegaDescriptor baseline to `miewid-msv3`.
3. Multi-channel local verification using several extractor+matcher combinations.
4. Weighted local score aggregation learned with `scipy.optimize.minimize(method="Powell")`.
5. Species-specific thresholding policy.

Important adaptation for 2026 clustering:

- 2025 optimizes open-set recognition (known vs unknown IDs).
- 2026 output is clustering, so we keep their coarse-to-fine and weighted fusion design, but map the final decision stage to graph clustering (Agglomerative and Chinese Whispers A/B).

---

## 2) Library-grounded implementation constraints

### 2.1 wildlife-tools details that matter

1. `SimilarityPipeline.fit_calibration(dataset0, dataset1)` computes calibration on all pairs in `dataset0 x dataset1`.
   - This is simple but expensive and can bias calibration if pair sampling is uncontrolled.
2. `WildFusion` is an unweighted mean of calibrated pipelines by default.
   - It supports shortlisting with `priority_pipeline` and `B`.
3. `MatchLightGlue(features=...)` supports `sift`, `superpoint`, `aliked`, `disk`.
4. `MatchLOFTR(pretrained='outdoor'|'indoor', apply_fine=...)` is available.
5. `CollectCounts` returns thresholded match counts; `CollectCountsRansac` returns geometric inlier counts.
6. `GlueFactoryExtractor` expects 3-channel RGB tensors scaled to [0, 1].
7. `DataToMemory` is explicitly recommended for LoFTR workloads to avoid repeated image IO.

### 2.2 Kornia details that matter

1. `kornia.feature.KeyNetAffNetHardNet` is a built-in convenience module (KeyNet + AffNet + HardNet).
2. `kornia.feature.DISK.from_pretrained('depth'|'epipolar')` supports two useful checkpoints.
3. Matching options include:
   - `match_adalam` (geometry-aware),
   - `match_smnn`, `match_mnn`, `match_snn` (descriptor matching families),
   - `DescriptorMatcher` and `GeometryAwareDescriptorMatcher` wrappers.
4. `kornia.feature.LightGlueMatcher` and `kornia.feature.LoFTR` are available.
5. Kornia benchmark guidance: LoFTR tends to do better indoors; DISK/DeDoDe+LightGlue is strong outdoors.
6. Some detector paths (for example KeyNetDetector internals) are less batch-friendly, so cache and batching strategy are important.

### 2.3 Exact documentation links and GitHub source files

Wildlife-tools docs (exact API anchors):

1. Deep features: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.deep.DeepFeatures
2. Local extractors: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.local.SuperPointExtractor
3. Local extractors: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.local.AlikedExtractor
4. Local extractors: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.local.DiskExtractor
5. Local extractors: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.local.SiftExtractor
6. DataToMemory: https://wildlifedatasets.github.io/wildlife-tools/reference_features/#features.memory.DataToMemory
7. Cosine matcher: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.cosine.CosineSimilarity
8. SimilarityPipeline: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.wildfusion.SimilarityPipeline
9. SimilarityPipeline calibration behavior: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.wildfusion.SimilarityPipeline.fit_calibration
10. WildFusion: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.wildfusion.WildFusion
11. MatchLightGlue: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.pairwise.lightglue.MatchLightGlue
12. MatchLOFTR: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.pairwise.loftr.MatchLOFTR
13. CollectCounts: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.pairwise.collectors.CollectCounts
14. CollectCountsRansac: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.pairwise.collectors.CollectCountsRansac
15. Isotonic calibration: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.calibration.IsotonicCalibration
16. Reliability diagram: https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/#similarity.calibration.reliability_diagram

Wildlife-tools GitHub files (exact files to inspect when behavior is unclear):

1. Extractors: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/features/local.py
2. DataToMemory: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/features/memory.py
3. SimilarityPipeline + WildFusion: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/wildfusion.py
4. Pair matching base classes: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/pairwise/base.py
5. LightGlue matcher: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/pairwise/lightglue.py
6. LoFTR matcher: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/pairwise/loftr.py
7. Collectors: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/pairwise/collectors.py
8. Calibration internals: https://github.com/WildlifeDatasets/wildlife-tools/blob/main/wildlife_tools/similarity/calibration.py

Kornia docs (exact API anchors):

1. Main feature module: https://kornia.readthedocs.io/en/latest/feature.html
2. Benchmarks/recommendations: https://kornia.readthedocs.io/en/latest/feature.html#benchmarks-and-recommendations
3. KeyNetAffNetHardNet: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.KeyNetAffNetHardNet
4. DISK: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.DISK
5. DISK.from_pretrained: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.DISK.from_pretrained
6. match_adalam: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.match_adalam
7. match_smnn: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.match_smnn
8. DescriptorMatcher: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.DescriptorMatcher
9. GeometryAwareDescriptorMatcher: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.GeometryAwareDescriptorMatcher
10. LightGlueMatcher: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.LightGlueMatcher
11. LoFTR: https://kornia.readthedocs.io/en/latest/feature.html#kornia.feature.LoFTR

Kornia GitHub files (exact files to inspect when behavior is unclear):

1. KeyNetAffNetHardNet implementation: https://github.com/kornia/kornia/blob/main/kornia/feature/integrated.py#L313-L336
2. DISK + from_pretrained: https://github.com/kornia/kornia/blob/main/kornia/feature/disk/disk.py#L31-L162
3. AdaLAM matcher: https://github.com/kornia/kornia/blob/main/kornia/feature/adalam/adalam.py#L50-L116
4. SMNN matcher: https://github.com/kornia/kornia/blob/main/kornia/feature/matching.py#L190-L244
5. DescriptorMatcher: https://github.com/kornia/kornia/blob/main/kornia/feature/matching.py#L324-L371
6. GeometryAwareDescriptorMatcher: https://github.com/kornia/kornia/blob/main/kornia/feature/matching.py#L521-L570
7. LightGlueMatcher: https://github.com/kornia/kornia/blob/main/kornia/feature/integrated.py#L458-L559
8. LoFTR model: https://github.com/kornia/kornia/blob/main/kornia/feature/loftr/loftr.py#L70-L212

### 2.4 Code examples (copy-paste templates)

Example A - wildlife-tools global retrieval + top-B shortlist:

```python
import torchvision.transforms as T
from wildlife_tools.features import DeepFeatures
from wildlife_tools.similarity import CosineSimilarity, SimilarityPipeline

global_pipe = SimilarityPipeline(
    extractor=DeepFeatures(model=global_model, batch_size=64, num_workers=4, device=device),
    matcher=CosineSimilarity(),
    calibration=None,
    transform=T.Compose([
        T.Resize((440, 440)),
        T.ToTensor(),
    ]),
)

sim_global = global_pipe(ds_train, ds_train)   # NxN cosine matrix
pairs_topb = build_topB_pairs(sim_global, B=50)
```

Example B - wildlife-tools LightGlue channel with isotonic calibration:

```python
import torchvision.transforms as T
from wildlife_tools.features import SuperPointExtractor
from wildlife_tools.similarity import MatchLightGlue, SimilarityPipeline, CollectCountsRansac
from wildlife_tools.similarity.calibration import IsotonicCalibration

collector = CollectCountsRansac(ransacReprojThreshold=1.0, confidence=0.999, maxIters=100)

sp_lg = SimilarityPipeline(
    extractor=SuperPointExtractor(max_num_keypoints=1024, device=device),
    matcher=MatchLightGlue(
        features="superpoint",
        init_threshold=0.1,
        batch_size=256,
        num_workers=4,
        collector=collector,
        device=device,
    ),
    calibration=IsotonicCalibration(interpolate=True, strict=True),
    transform=T.Compose([T.Resize(512), T.ToTensor()]),
)

sp_lg.fit_calibration(ds_calib_a, ds_calib_b)  # all-pairs by default in SimilarityPipeline
sim_sp = sp_lg(ds_train, ds_train, pairs=pairs_topb)
```

Example C - wildlife-tools WildFusion with priority shortlisting:

```python
from wildlife_tools.similarity import WildFusion

fusion = WildFusion(
    calibrated_pipelines=[sp_lg, aliked_lg, disk_lg],
    priority_pipeline=global_pipe,
)

fusion.fit_calibration(ds_calib_a, ds_calib_b)
sim_fused = fusion(ds_train, ds_train, B=50)
```

Example D - wildlife-tools LoFTR with DataToMemory:

```python
import torchvision.transforms as T
from wildlife_tools.features.memory import DataToMemory
from wildlife_tools.similarity import MatchLOFTR, SimilarityPipeline
from wildlife_tools.similarity.calibration import IsotonicCalibration

loftr_pipe = SimilarityPipeline(
    extractor=DataToMemory(),
    matcher=MatchLOFTR(pretrained="outdoor", init_threshold=0.2, apply_fine=False, device=device),
    calibration=IsotonicCalibration(interpolate=True, strict=True),
    transform=T.Compose([
        T.Resize((192, 192)),
        T.Grayscale(num_output_channels=1),
        T.ToTensor(),
    ]),
)
```

Example E - Kornia KeyNetAffNetHardNet + AdaLAM/SMNN:

```python
import torch
import kornia as K
import kornia.feature as KF

extractor = KF.KeyNetAffNetHardNet(num_features=2048, upright=False, device=torch.device(device)).eval()

with torch.inference_mode():
    gray0 = K.color.rgb_to_grayscale(img0)  # [1, 1, H, W]
    gray1 = K.color.rgb_to_grayscale(img1)

    lafs0, _, desc0 = extractor(gray0)
    lafs1, _, desc1 = extractor(gray1)

    d_adalam, idx_adalam = KF.match_adalam(
        desc0[0],
        desc1[0],
        lafs0,
        lafs1,
        hw1=gray0.shape[-2:],
        hw2=gray1.shape[-2:],
    )
    d_smnn, idx_smnn = KF.match_smnn(desc0[0], desc1[0], th=0.95)

score_adalam = float(idx_adalam.shape[0])
score_smnn = float(idx_smnn.shape[0])
```

Example F - Kornia DISK.from_pretrained + LoFTR:

```python
import torch
import kornia.feature as KF

disk = KF.DISK.from_pretrained("depth", device=device).eval()
loftr = KF.LoFTR(pretrained="outdoor").to(device).eval()

with torch.inference_mode():
    feats0 = disk(img0_rgb)[0]  # DISKFeatures
    feats1 = disk(img1_rgb)[0]
    kpts0, desc0 = feats0.keypoints, feats0.descriptors
    kpts1, desc1 = feats1.keypoints, feats1.descriptors

    out = loftr({"image0": img0_gray, "image1": img1_gray})
    score_loftr = float(out["confidence"].numel())
```

## 3) End-state architecture

Use a sparse verified graph pipeline, not dense all-pairs local matching.

1. Preprocess images with a consistent normalization and resize policy.
2. Extract global embeddings (`miewid-msv3`, optional MegaDescriptor side stream).
3. Build KNN shortlist graph from global similarity.
4. Run local matching only on shortlisted edges.
5. Calibrate each channel to comparable calibrated scores.
6. Learn channel weights (Powell) and fuse edge scores.
7. Cluster fused graph (Agglomerative and Chinese Whispers).
8. Output cluster IDs.

Artifact-first rule: every expensive stage is cached.

---

## 4) Proposed artifacts and module layout

```
runs/<dataset_name>/
  meta_train.parquet
  meta_test.parquet
  emb_miew_train.npy
  emb_miew_test.npy
  emb_md_train.npy                    # optional
  emb_md_test.npy                     # optional
  knn_indices.npy                     # [N, K]
  knn_sims.npy                        # [N, K]
  pairs_knn.npy                       # [E, 2]
  local_raw_<channel>.npz
  local_calib_<channel>.npz
  calib_<channel>.pkl
  fusion_weights.json
  fused_edges.parquet                 # i, j, score, feature columns
  clusters_agglo.csv
  clusters_cw.csv
  diagnostics.json
```

Recommended code split:

```
animalclef_pipeline/
  config.py
  data.py
  preprocess.py
  features_global.py
  retrieval.py
  local_wildlife_tools.py
  local_kornia.py
  calibration.py
  fusion.py
  graph_build.py
  cluster_agglo.py
  cluster_cw.py
  eval.py
  io_submission.py
main.py
```

YAML experiment layout (using `experiments/000-template`):

```
experiments/
  000-template/
    config.yaml
    proposal.md
    results.md
    train.sbatch
  001-<name>/
    config.yaml
    proposal.md
    results.md
    train.sbatch
    artifacts/
```

---

## 5) Step-by-step implementation plan

### YAML experimentation protocol (`experiments/000-template`)

1. Copy template for each run: `cp -r experiments/000-template experiments/00X-<short-name>`.
2. Fill `proposal.md` first (hypothesis, variables, success criteria).
3. Put all tunable knobs in `config.yaml` (no hidden constants in code).
4. Launch with that config via `train.sbatch`.
5. Record metrics, artifacts, and verdict in `results.md`.

Suggested `config.yaml` schema for this clustering pipeline:

```yaml
experiment:
  name: "012-miew-k200-cw"
  seed: 42

data:
  root_dir: "~/scratch/animalclef2026"
  datasets: ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022", "TexasHornedLizards"]
  val_max_per_id: 6

global:
  primary_model: "miewid-msv3"
  secondary_model: "megadescriptor-l-384"  # optional
  image_size: 440
  batch_size: 64

retrieval:
  k: 200
  b: 50
  mutual_knn: true

local:
  wildlife_tools_channels: ["wt_superpoint_lg", "wt_aliked_lg", "wt_disk_lg"]
  kornia_channels: ["kornia_keynet_adalam", "kornia_disk_adalam"]
  enable_loftr: false
  local_resize_long_edge: 512
  pair_batch_size: 256

calibration:
  method: "isotonic"
  positive_pairs_per_id: 8
  negative_strategy: "random_plus_hard_knn"

fusion:
  method: "powell_linear"
  optimize_alpha: true

clustering:
  run_backends: ["agglo", "cw"]
  agglo_threshold_grid: [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
  cw_edge_threshold_grid: [0.40, 0.45, 0.50, 0.55, 0.60]
  cw_max_iter: 30
  cw_seed: 42

logging:
  save_dir: "experiments/012-miew-k200-cw/artifacts"
  wandb_project: "animalclef-2026"
```

`train.sbatch` should pass only the config path and output dir, for example:

```bash
uv run python -m animalclef_pipeline.main \
  --config experiments/012-miew-k200-cw/config.yaml \
  --output-dir experiments/012-miew-k200-cw/artifacts
```

## Step 0 - Freeze a reproducible baseline

Deliverables:

1. Freeze current `test.py` behavior with seed control and artifact logging.
2. Save baseline metrics (ARI + pairwise F1) per dataset.
3. Store baseline thresholds and runtime profile.

Why first:

- You need a stable baseline to prove each change helps.

---

## Step 1 - Global embedding stage (coarse retrieval)

Implementation:

1. Primary embedder: `miewid-msv3`.
2. Optional secondary stream: MegaDescriptor for ensembling.
3. Enforce L2 normalization before cosine.
4. Build a `SimilarityPipeline(extractor=DeepFeatures, matcher=CosineSimilarity)` path for reproducibility.

Outputs:

1. `emb_*.npy` for each model and split.
2. Global similarity diagnostics (recall@K on validation).

Ablations:

1. MIEW only.
2. MegaDescriptor only.
3. MIEW + MegaDescriptor fusion (late weighted sum).

---

## Step 2 - Candidate shortlist graph

Implementation:

1. Build top-K neighbors per node from global scores.
2. Start from K in {50, 100, 200, 300}; include B=50 to mirror 2025 report.
3. Keep directed KNN edges plus optional mutual-KNN filter.

Rules:

1. Never run local matching outside shortlisted pairs.
2. Persist pair list (`pairs_knn.npy`) and edge priors.

Diagnostics:

1. Edge count.
2. Mean and max degree.
3. Connected component count before local verification.

---

## Step 3 - Local verification channels (wildlife-tools)

Implement first with official wildlife-tools APIs:

1. `SuperPointExtractor + MatchLightGlue('superpoint')`
2. `AlikedExtractor + MatchLightGlue('aliked')`
3. `DiskExtractor + MatchLightGlue('disk')`
4. Optional: `SiftExtractor + MatchLightGlue('sift')`
5. Optional dense: `MatchLOFTR(pretrained='outdoor', apply_fine=False)`

Scoring:

1. Replace single-threshold count-only scoring with richer collectors:
   - `CollectCounts(thresholds=(0.3, 0.5, 0.7))`,
   - `CollectCountsRansac` for geometric consistency.
2. Store features and scores per channel.

Important limitation to address:

- `SimilarityPipeline.fit_calibration` does all pairs; we will replace with sampled/hard-negative calibration in Step 5.

---

## Step 4 - Local verification channels (Kornia)

Mirror first-place local diversity with Kornia modules.

Core channels:

1. `KeyNetAffNetHardNet + AdaLAM`.
2. `KeyNetAffNetHardNet + smnn`.
3. `DISK (Kornia) + AdaLAM`.
4. `DISK (Kornia) + smnn`.

Implementation notes:

1. Convert keypoints to LAFs when needed for geometry-aware matchers.
2. Keep descriptor dimensions and coordinate conventions consistent.
3. For DISK, compare `depth` and `epipolar` checkpoints.
4. Cache extracted local features by image index.

Optional expansions:

1. `LightGlueMatcher` in Kornia path.
2. `LoFTR` branch for hard viewpoint changes.

---

## Step 5 - Calibration redesign (critical)

Goal: calibrated scores must be comparable across channels before fusion.

Implementation:

1. Build sampled calibration pairs instead of full Cartesian product.
2. Positive pairs: same identity, stratified by identity size.
3. Negative pairs: mix of random negatives + hard negatives from KNN neighbors.
4. Fit per-channel `IsotonicCalibration(interpolate=True, strict=True)`.
5. Track reliability metrics (ECE, reliability diagrams).

Channels to calibrate:

1. Global channels.
2. Every local channel.
3. Any rerank-adjusted channel if reranking is enabled.

Leakage control:

1. Split by stable image IDs/paths.
2. Keep calibration and validation disjoint.

---

## Step 6 - Learned fusion (Powell, first-place aligned)

Use the same spirit as 2025 first place: weighted vote learned on validation.

Implementation:

1. Define edge feature vector per pair:
   - calibrated global similarities,
   - calibrated local similarities,
   - optional local stats (counts/inliers),
   - rank-based features.
2. Optimize non-negative weights with simplex projection.
3. Use `scipy.optimize.minimize(..., method='Powell')`.

Objectives:

1. Primary: ARI on validation clusters.
2. Secondary: pairwise F1 and B-cubed F1.

Output:

1. `fusion_weights.json` per dataset.
2. Fused edge score for each candidate pair.

---

## Step 7 - Clustering backend A/B: Agglomerative vs Chinese Whispers

This step is mandatory: keep both clustering backends and select per dataset.

### 7.1 Agglomerative clustering (dense matrix baseline)

Implementation:

1. Build dense `D = 1 - S_fused`.
2. Use `AgglomerativeClustering(metric='precomputed', linkage='average', distance_threshold=tau, n_clusters=None)`.
3. Tune `tau` on validation grid.

Pros:

1. Deterministic.
2. Easy threshold interpretation.
3. Good for small/medium N with dense similarity available.

Cons:

1. O(N^2) memory.
2. Expensive at scale.
3. Less natural when only sparse candidate edges are computed.

### 7.2 Chinese Whispers clustering (sparse graph primary)

Graph construction:

1. Nodes: images.
2. Weighted edges: fused score on shortlisted pairs.
3. Optional edge filtering:
   - mutual-KNN only,
   - edge score >= tau_edge,
   - optional top-M outgoing edges.

Algorithm:

1. Initialize label[node] = node.
2. For each iteration:
   - visit nodes in random order,
   - for each node, sum neighbor edge weights grouped by neighbor label,
   - assign node to label with maximum accumulated weight.
3. Stop when labels stop changing or max iterations reached.

Pros:

1. Works directly on sparse weighted graphs.
2. Near-linear in number of edges per iteration.
3. Better scaling for KNN-style pipelines.

Cons:

1. Non-deterministic (depends on random order).
2. Needs stability controls (fixed seed, multi-run consensus for safety).

### 7.3 Decision policy

Use both and pick by validation score:

1. If N is small and dense S is cheap: Agglomerative candidate.
2. If N is larger or graph is sparse by design: Chinese Whispers candidate.
3. Final choice is whichever gives better validation ARI/F1 with acceptable runtime.

---

## Step 8 - Species/dataset policy layer

Implement per-dataset configuration learned from validation:

```python
@dataclass
class DatasetPolicy:
    K: int
    B: int
    local_channels: list[str]
    use_loftr: bool
    use_ransac_collector: bool
    fusion_mode: str  # "powell_linear"
    cluster_backend: str  # "agglo" or "cw"
    agglo_threshold: float | None
    cw_edge_threshold: float | None
    cw_max_iter: int
    cw_seed: int
```

This mirrors first-place species-specific tuning while staying clustering-focused.

---

## Step 9 - Validation protocol and ablations

Data protocol:

1. Per dataset, create train/calibration/validation splits by identity.
2. Use fixed seeds and repeat over 3 seeds for stability.

Metrics:

1. ARI.
2. Pairwise precision/recall/F1.
3. B-cubed precision/recall/F1.
4. Optional open-set metrics (BAKS, BAUS, GeoMean) for comparability with 2025 paper style.

Ablation order:

1. Global model (MIEW vs Mega vs combined).
2. K and B shortlist settings.
3. Local channel set (wildlife-tools only -> +Kornia -> +LoFTR).
4. Calibration strategy (all-pairs vs sampled hard-negative).
5. Fusion (mean vs Powell weights).
6. Clustering backend (Agglo vs Chinese Whispers).

---

## Step 10 - Performance engineering checklist

1. Never compute full local NxN matching.
2. Cache every expensive stage.
3. Group pair processing by left image to reuse cached features.
4. Use mixed precision where numerically safe.
5. Use `DataToMemory` for LoFTR-heavy passes.
6. Log time per stage and memory usage.

---

## Step 11 - Migration from current `test.py`

Low-risk sequence:

1. Add `--config <yaml>` loading so experiment knobs come from `experiments/<id>/config.yaml`.
2. Keep current agglomerative path intact and add artifact writing.
3. Add sampled calibration path (do not remove existing path immediately).
4. Add per-channel local score caches.
5. Add Powell fusion weights with fallback to equal weights.
6. Add Chinese Whispers backend behind a config flag.
7. Add policy search that chooses backend per dataset on validation.

At each step, keep submission output format unchanged.

---

## 12) Recommended default starting config

Use this as the first strong run before heavy tuning:

1. Global: `miewid-msv3` (+ optional MegaDescriptor late fusion).
2. Retrieval: K=200, B=50, mutual-KNN on.
3. Local channels:
   - WT: SuperPoint+LG, ALIKED+LG, DISK+LG,
   - Kornia: KeyNetAffNetHardNet+AdaLAM, DISK+AdaLAM,
   - Optional LoFTR for hard subsets only.
4. Calibration: isotonic, sampled positives + hard negatives.
5. Fusion: Powell-optimized weighted linear fusion.
6. Clustering:
   - run both Agglo and CW on validation,
   - deploy better one per dataset.

---

## References used for this plan

1. First-place AnimalCLEF 2025 report (paper_251):
   - https://ceur-ws.org/Vol-4038/paper_251.pdf
2. wildlife-tools feature docs:
   - https://wildlifedatasets.github.io/wildlife-tools/reference_features/
3. wildlife-tools similarity docs:
   - https://wildlifedatasets.github.io/wildlife-tools/reference_similarity/
4. wildlife-tools source (fusion/matching/calibration internals):
   - https://github.com/WildlifeDatasets/wildlife-tools
5. Kornia local feature and matching docs:
   - https://kornia.readthedocs.io/en/latest/feature.html
