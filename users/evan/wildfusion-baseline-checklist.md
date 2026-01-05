Thought for 19m 40s

Below is a research-grade, step‑by‑step checklist your group can follow to (1) reproduce the **WildFusion** paper’s results and (2) establish a **baseline on prior AnimalCLEF data** (AnimalCLEF 2025 is a good “previous edition” reference), including **DINOv3** variants.

I’m going to be very concrete about **what to run**, **what artifacts to expect**, **what success looks like**, and **where your current script already matches the paper** vs. where you must extend it.

---

## 0) First, lock down the exact target you’re reproducing

### 0.1 What WildFusion reports (so you know what “done” means)
The WildFusion paper evaluates **image retrieval as top‑1 accuracy** on **closed‑set splits** (every individual appears in both database/train and query/test). 

Because MegaDescriptor was trained on the full training set, they **split the original test set into (val, test) with a 0.5 ratio** so that validation can be used for µ selection + calibration fitting. 

They report results on 17 datasets including **WhaleSharkID** (the one your script currently downloads). 

### 0.2 Concrete “paper numbers” you can use as a sanity target (WhaleSharkID)
From Table 3 in the WildFusion paper:

- **WhaleSharkID**
  - MegaDescriptor‑L‑384: **62.04%**
  - WildFusion (all): **80.33%**
  - WildFusion (local): **77.68%** 

So: if you run WhaleSharkID with the *same protocol*, you should be in that neighborhood. If you’re off by a lot (say > ~3–5 abs. points), treat it as a reproduction failure until explained (split mismatch, preprocessing mismatch, calibration mismatch, etc.).

### 0.3 Hyperparameters the paper standardizes (so you match them)
In their baseline configuration (Table 2):
- k‑NN: **k = 1**
- Local matching uses **µ** threshold (they found values around **0.45** are good)
- Calibration: **Isotonic** (marginally better than logistic)
- Fusion: **equal weights**, average of calibrated similarity scores 

They also discuss a practical speed trick: shortlist budget **B ≈ 300** is often enough to reach accuracy close to full scoring. 

---

## 1) Environment and reproducibility checklist (do this once, before any runs)

### 1.1 Version pinning (non‑negotiable)
- [ ] Record: Python version, CUDA version, GPU model(s), driver version
- [ ] Freeze python deps (commit to repo):  
  - `pip freeze > requirements.lock.txt`
  - Or (preferred) export from conda/uv/poetry
- [ ] Pin `wildlife-tools` and `wildlife-datasets` versions (they evolve; data loaders & splits can change). The projects explicitly provide baselines/examples for MegaDescriptor and WildFusion. 
- [ ] For DINOv3 specifically: ensure `timm >= 1.0.20` because DINOv3 backbones were added to timm starting with that version. 

### 1.2 Determinism controls (get *repeatability*, even if not bit‑exact)
Your script seeds NumPy in `SplitData`, but for “research‑grade reproducibility” you should also:
- [ ] set `torch.manual_seed(seed)` and `torch.cuda.manual_seed_all(seed)`
- [ ] set `torch.backends.cudnn.deterministic = True` and `benchmark = False` (expect some perf hit)
- [ ] log the seed in output JSON (you already do)

### 1.3 One “smoke test” on a tiny subset (prevents wasting GPU weeks)
Before full runs:
- [ ] Run with `--max-identities 20 --max-images 5` to validate pipeline correctness and caching.

---

## 2) Data integrity checklist (paper datasets + AnimalCLEF)

### 2.1 WildFusion paper datasets: confirm you’re downloading the same thing
The paper lists dataset sizes; for WhaleSharkID they report **7,693 images / 543 individuals**. 

- [ ] After download, verify `metadata.df` counts match (or very close). If not, you’re not evaluating the same dataset build.
- [ ] Confirm cropping/ROI conventions match the dataset release. The authors mention they fixed loading for ATRW and NDD20 due to multiple identities per image. 

### 2.2 AnimalCLEF: understand it is **open‑set**, not closed‑set
AnimalCLEF 2025 (previous edition data) is explicitly **open‑set**:
- You get **database (gallery)** and **query**.
- For each query image, you must decide: “is the individual present in the database?”
  - If yes → predict identity
  - If no → predict “new” 

The official evaluation is balanced accuracy on:
- **known samples** (BAKS)
- **unknown samples** (BAUS)
- plus a **geometric mean** (“normalized accuracy”) 

Also: the challenge organizers’ provided baselines were:
- Baseline 1: **MegaDescriptor**
- Baseline 2: **MegaDescriptor + ALIKED via WildFusion** 

This matters because **your current script is closed‑set top‑1 accuracy**, so you must extend it to be a faithful AnimalCLEF baseline.

---

## 3) WildFusion paper reproduction with your script: exact run checklist

Your script is already aligned with the paper’s evaluation protocol on WhaleSharkID:
- closed‑set split ratio_train ≈ 0.8
- split test pool into val/test with 0.5 ratio
- top‑1 accuracy via k‑NN (k=1)
This matches the described protocol. 

### 3.1 Reproduce MegaDescriptor‑L‑384 baseline on WhaleSharkID
- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py knn \
  --data-root ~/scratch/ai4animals/visual_eda \
  --extractor megadescriptor-l-384 --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

- [ ] Expected artifact:
  - `processed/results_knn/ext-megadescriptor-l-384_sim-cosine_cal-isotonic_k-1_tr0.8_val0.5_seed0.json`
- [ ] Compare your accuracy to paper’s WhaleSharkID MegaDescriptor value (~62.04%).   
  (Don’t require exact equality; but if it’s far off, debug splits/preprocessing.)

### 3.2 Reproduce WildFusion (all) baseline (paper‑style) on WhaleSharkID

**Important nuance:** The paper’s “WildFusion (all)” means fusing deep + local pipelines with calibration and equal weights. 

To match it more closely than your default example, include DINOv2 and remove SIFT (paper used ALIKED, DISK, SuperPoint, LoFTR). 

#### 3.2.1 Tune µ for local matchers (recommended if you want paper‑tight reproduction)
- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py tune-mu \
  --data-root ~/scratch/ai4animals/visual_eda \
  --pipelines superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr \
  --mu-grid 0.2,0.4,0.45,0.5,0.6,0.8 \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

Paper reports strong performance around µ ≈ 0.45 (and generally robust ranges). 

#### 3.2.2 Run WildFusion with calibrated fusion
You have two “modes”:

**Mode A: “paper‑closest” full scoring** (no shortlist).  
Use `--budget 0` to avoid shortlisting (your code interprets B<=0 as None, so it won’t pass B/budget).

- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py fusion \
  --data-root ~/scratch/ai4animals/visual_eda \
  --priority megadescriptor-l-384 \
  --calibrated megadescriptor-l-384,dinov2-vitb14,superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr \
  --calibration isotonic --k 1 --budget 0 --mu 0.5 \
  --tuned-mu ~/scratch/ai4animals/visual_eda/processed/tuning/mu_grid_train0.8_val0.5_seed0.json \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

**Mode B: shortlist for speed** (B=300). The paper argues B≈300 often reaches comparable accuracy to full scoring. 

- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py fusion \
  --data-root ~/scratch/ai4animals/visual_eda \
  --priority megadescriptor-l-384 \
  --calibrated megadescriptor-l-384,dinov2-vitb14,superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr \
  --calibration isotonic --k 1 --budget 300 --mu 0.5 \
  --tuned-mu ~/scratch/ai4animals/visual_eda/processed/tuning/mu_grid_train0.8_val0.5_seed0.json \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

- [ ] Compare WhaleSharkID to paper’s WildFusion(all) (~80.33%) and evaluate whether shortlist affects your value. 

### 3.3 Reproduce WildFusion (local‑only) baseline (paper column “WildFusion (local)”)
Paper reports a “local only” fused score (no deep model). 

Your current `fusion` implementation always ensures the “priority” is included in the calibrated set. So to get “local only”, set the priority *and* calibrated list to only local pipelines:

- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py fusion \
  --data-root ~/scratch/ai4animals/visual_eda \
  --priority superpoint-lightglue \
  --calibrated superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr \
  --calibration isotonic --k 1 --budget 0 --mu 0.5 \
  --tuned-mu ~/scratch/ai4animals/visual_eda/processed/tuning/mu_grid_train0.8_val0.5_seed0.json \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

- [ ] Compare WhaleSharkID to paper’s WildFusion(local) (~77.68%). 

### 3.4 Summarize and archive
- [ ] Run:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py summarize \
  --data-root ~/scratch/ai4animals/visual_eda --pipeline all --sort-by accuracy
```

- [ ] Save summarized CSV into your repo (so results are not “only on one machine”):
  - `--format csv --output results/wildfusion_whalesharkid_seed0.csv`

---

## 4) Scaling from WhaleSharkID to the full 17‑dataset paper benchmark

The paper’s Table 3 includes these 17 datasets (names shown in their results table): ZindiTurtleRecall, CTai, ATRW, CowDataset, SeaTurtleIDHeads, IPanda50, NyalaData, BelugaID, NOAARightWhale, Giraffes, HyenaID2022, GiraffeZebraID, LeopardID2022, SealID, SeaStarReID2023, WhaleSharkID, NDD20. 

**Your script currently hardcodes WhaleSharkID in `DownloadData`.** To reproduce the full paper:
- [ ] Add a `--dataset` CLI option (or environment variable) that selects the dataset class from `wildlife_datasets.datasets`.
- [ ] Make `DownloadData` load the chosen dataset, not just WhaleSharkID.
- [ ] Ensure dataset‑specific loader fixes (ATRW/NDD20) match paper (they mention they applied bounding boxes / masks). 
- [ ] Run the same experiment matrix across all dataset names and compute mean accuracy. Paper average is:
  - MegaDescriptor: 75.50%
  - WildFusion (all): 83.99%
  - WildFusion (local): 78.48% 

**Research‑grade expectation:** run at least 3 seeds (0/1/2) and report mean±std; the paper’s table may be single‑split but your lab baseline should quantify variance.

---

## 5) Adding DINOv3 baselines with your script (closed‑set)

You already integrated DINOv3 via timm model names and timm’s recommended eval transforms (good practice).

### 5.1 Why environment matters (DINOv3)
- DINOv3 backbones are supported by timm starting with **v1.0.20**. 
- The HuggingFace timm model cards describe DINOv3 encoders (e.g., ViT‑S/16 distilled on LVD‑1689M). 

### 5.2 Minimum DINOv3 baseline suite to run (recommendation)
Run these on WhaleSharkID (same split protocol) to establish a clean “DINOv3‑only” baseline.

- [ ] DINOv3‑S (fast)
- [ ] DINOv3‑B (balanced)
- [ ] DINOv3‑H+ (quality, expensive)
- [ ] (Optional) DINOv3‑7B (very expensive; do it only if you have a clear compute plan)

Commands:

```bash
# small
python visual_eda/workflow/02_wildlife_datasets/inference.py knn \
  --data-root ~/scratch/ai4animals/visual_eda \
  --extractor dinov3-vits16 --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

# base
python visual_eda/workflow/02_wildlife_datasets/inference.py knn \
  --data-root ~/scratch/ai4animals/visual_eda \
  --extractor dinov3-vitb16 --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0

# huge+
python visual_eda/workflow/02_wildlife_datasets/inference.py knn \
  --data-root ~/scratch/ai4animals/visual_eda \
  --extractor dinov3-h+ --similarity cosine --calibration isotonic \
  --k 1 --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

### 5.3 DINOv3 as a WildFusion priority model (closed‑set)
To test whether DINOv3 improves candidate shortlist quality or fused score:

```bash
python visual_eda/workflow/02_wildlife_datasets/inference.py fusion \
  --data-root ~/scratch/ai4animals/visual_eda \
  --priority dinov3-vitb16 \
  --calibrated dinov3-vitb16,superpoint-lightglue,disk-lightglue,aliked-lightglue,loftr \
  --calibration isotonic --k 1 --budget 300 --mu 0.5 \
  --train-ratio 0.8 --val-ratio-of-test 0.5 --seed 0
```

**Research note:** The original WildFusion paper fused MegaDescriptor and/or DINOv2 with locals; DINOv3 wasn’t in that paper. So treat this as a new baseline extension, not a reproduction target. 

---

## 6) Establishing an AnimalCLEF baseline (open‑set) using prior AnimalCLEF data

### 6.1 Define the baseline you’re trying to establish
AnimalCLEF 2025’s baselines were explicitly:
- **MegaDescriptor** (initial)
- **MegaDescriptor + ALIKED via WildFusion** (improved) 

And the evaluation metric is open‑set: BAKS / BAUS and their geometric mean. 

So a “real” AnimalCLEF baseline must include:
- identity prediction for known individuals
- “new” detection for unknown individuals
- report BAKS, BAUS, normalized accuracy

### 6.2 Gap analysis: what your script currently lacks for AnimalCLEF
Your script currently:
- assumes closed‑set (every query label is in train labels)
- always returns a nearest neighbor label (never “new”)
- reports plain accuracy (not balanced‑by‑dataset‑and‑individual BAKS/BAUS)

Therefore, to establish a faithful AnimalCLEF baseline you need **one extra layer** on top of your current similarity matrix pipelines:

#### Required additions (minimal)
- [ ] **Dataset loader** for AnimalCLEF that yields:
  - database set (gallery) with known IDs
  - query set with labels, and a flag for whether the true identity is known vs unknown
- [ ] **Open‑set decision rule**:
  - compute `s_max = max_j similarity(query_i, db_j)`
  - if `s_max < τ` → predict `new`
  - else → predict ID of argmax
- [ ] **Threshold tuning**:
  - choose τ on a validation split of the query set (or create a dev split) to maximize normalized accuracy (sqrt(BAKS·BAUS))
- [ ] **Metric implementation** of BAKS/BAUS per the official definition. 

### 6.3 What to run (baseline experiment matrix for AnimalCLEF 2025 data)

Below is a minimal but “research‑grade” baseline suite. It matches the baselines described by the challenge organizers and adds DINOv3 variants.

#### Baseline A: MegaDescriptor (open‑set)
- [ ] Extract similarities: query vs database using MegaDescriptor
- [ ] Calibrate scores (isotonic recommended; also aligns with WildFusion paper) 
- [ ] Tune τ on validation queries
- [ ] Report BAKS / BAUS / normalized accuracy

#### Baseline B: MegaDescriptor + ALIKED via WildFusion (open‑set)
This mirrors the improved baseline described in the AnimalCLEF overview. 

- [ ] Build WildFusion similarity matrix between query and database using:
  - deep: `megadescriptor-l-384`
  - local: `aliked-lightglue` (and optionally LoFTR)
- [ ] Fit calibration on a dev set (query_dev vs db)
- [ ] Apply open‑set threshold τ on `max fused similarity`
- [ ] Report BAKS / BAUS / normalized accuracy

#### Baseline C: DINOv3-only (open‑set)
- [ ] Repeat baseline A but swap extractor → `dinov3-vits16`, `dinov3-vitb16`, maybe `dinov3-h+` (if compute allows)
- [ ] Same τ tuning + metrics

#### Baseline D: DINOv3 + ALIKED via WildFusion (open‑set)
- [ ] Like baseline B but deep pipeline is DINOv3 (or include both MegaDescriptor + DINOv3 as calibrated pipelines)
- [ ] Evaluate whether it improves BAKS/BAUS vs baseline B

### 6.4 Practical recommendation: implement AnimalCLEF as a new CLI entry point
Given your existing code structure, the cleanest research workflow is:

- Add a new Typer command, e.g. `animalclef-open-set`.
- Reuse your `EvaluateModel`/`EvaluateWildFusion` similarity generation.
- Replace the “classifier” step with:
  1) argmax label
  2) τ threshold → “new”
  3) compute BAKS/BAUS

This keeps the “feature/similarity engine” identical across closed‑set WildFusion reproduction and open‑set AnimalCLEF evaluation.

---

## 7) Research-grade QA checklist (this is where most reproductions fail)

### 7.1 Leakage checks
- [ ] Verify no overlap between query images and database images beyond what the split specifies.
- [ ] Verify calibration fitting uses only val/dev data, never the final test queries.

### 7.2 Preprocessing checks (common silent killer)
- [ ] MegaDescriptor normalization must match model card/paper conventions (your script uses mean/std = 0.5, good).
- [ ] CLIP uses CLIP mean/std (your script does this).
- [ ] DINOv3 should use timm’s resolved eval transform (your script uses `resolve_model_data_config + create_transform`, good).
- [ ] Local pipelines should use consistent resize (paper uses resized images; your script uses 512×512, aligned with your LightGlue/LoFTR transforms).

### 7.3 Calibration sanity checks (must be verified, not assumed)
Paper motivation: calibration is key to fusing heterogeneous similarity scales.   
So:
- [ ] Plot reliability diagrams (you already have `reliability_diagram`)
- [ ] Track ECE (you do)
- [ ] Ensure calibrated outputs are in comparable ranges across pipelines

### 7.4 Reproduction acceptance criteria (write them down before you run)
For WhaleSharkID reproduction:
- [ ] MegaDescriptor within a small band around 62.04% (investigate if far off) 
- [ ] WildFusion(all) materially higher (~80.33%) 
- [ ] WildFusion(local) lower than all, but higher than MegaDescriptor (~77.68%) 

For AnimalCLEF baseline:
- [ ] Reproduce the stated baseline family: MegaDescriptor, then MegaDescriptor+ALIKED via WildFusion 
- [ ] Report official metrics (BAKS/BAUS/normalized accuracy) 
- [ ] Add DINOv3 baselines on the same protocol (new contribution)

---

## 8) The “minimum runs” you should execute to claim a baseline

If you want the smallest set of runs that still counts as a credible baseline package:

### WildFusion reproduction (closed‑set, WhaleSharkID)
- [ ] MegaDescriptor‑L‑384 kNN (seed 0)
- [ ] WildFusion(all) with MegaDescriptor + locals + isotonic (seed 0)
- [ ] WildFusion(local) locals‑only (seed 0)
- [ ] Repeat above for seeds 1 and 2 (mean±std)

### DINOv3 extension (closed‑set, WhaleSharkID)
- [ ] DINOv3‑S kNN, DINOv3‑B kNN
- [ ] WildFusion with DINOv3‑B + locals (budget 300)

### AnimalCLEF (open‑set, prior edition data)
- [ ] MegaDescriptor baseline with τ tuning → BAKS/BAUS/normalized accuracy
- [ ] MegaDescriptor + ALIKED WildFusion baseline with τ tuning → BAKS/BAUS/normalized accuracy
- [ ] DINOv3‑B baseline with τ tuning → BAKS/BAUS/normalized accuracy
- [ ] DINOv3‑B + ALIKED WildFusion baseline → BAKS/BAUS/normalized accuracy

---

If you want, I can also provide a **template “experiment registry”** (CSV/JSON schema) so every run automatically logs: dataset, split seed, extractor(s), calibration type, µ map, budget B, hardware, package versions, plus the metrics—so the baseline becomes a reproducible artifact rather than “some JSONs in a folder.”