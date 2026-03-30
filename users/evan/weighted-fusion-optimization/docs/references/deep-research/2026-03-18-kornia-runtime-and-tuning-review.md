# Deep Research: Kornia Runtime And Tuning Review For Salamander Calibration Ladder

**Date**: 2026-03-18
**Scope**: `users/evan/weighted-fusion-optimization`
**Primary Objective**: explain why some Kornia descriptor+matcher combinations in `experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder` are slow, identify real errors versus expected costs, and rank the highest-value tuning options for Salamander ARI work

## Executive Conclusion

- The slow Kornia branches are slow mostly because of pipeline shape, not calibration overhead. In this repo, Kornia extraction is image-by-image and Kornia matching is pair-by-pair with no batching or worker fan-out, while the same run evaluates local matching three separate times: calibration, validation, and test.
- The original `kornia_disk_lg` failures were caused by a real implementation bug, not an algorithmic problem. The failed runs passed the wrong keyword to Kornia `LightGlueMatcher`; that bug has already been fixed in the workspace.
- After that bug fix, the remaining runtime ordering matches the literature and official docs:
  - `smnn` is the cheap baseline
  - `AdaLAM` is heavier because it adds geometric filtering and RANSAC-like work
  - `LightGlue` is the heaviest branch here because we run it serially, pair-by-pair, with `kornia_max_kp=2048`, without exposed adaptive-speed controls or compile support
- The biggest practical speed win is not a calibration change. It is reducing Kornia work volume:
  - fewer keypoints
  - smaller local resize
  - fewer local pairs through shortlist/gating
  - ideally, code changes that batch or cache Kornia feature extraction and LightGlue evaluation
- For this exact Salamander discovery route, current evidence says `kornia_disk_smnn + platt` should stay the primary Kornia baseline, while `kornia_disk_lg + platt` remains the only slower Kornia branch worth further tuning. The `*_adalam` branches are slower and materially weaker on ARI here.

## Local Experiment Facts

### Reviewed experiment

- Experiment: [002-salamander-a0-kornia-calibration-ladder](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder)
- Reviewed results: [results.md](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/results.md)
- Fixed LightGlue wrapper: [lightglue.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/lightglue.py#L37)

### Confirmed bug

- The original `kornia_disk_lg` runs failed before dataset execution with:
  - `LightGlueMatcher.__init__() got an unexpected keyword argument 'features'`
- Evidence:
  - [failed final.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/artifacts/runs/k300_b300/ari_kornia/004-sal17kraw-k300_b300-ari_kornia-kornia-disk-lg-cal-platt/_status/final.json)
  - [fixed wrapper](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/lightglue.py#L37)
- Interpretation:
  - this was a real implementation error
  - it should not be treated as evidence against `kornia_disk_lg`

### Runtime ordering from finished runs

Using `_status/final.json` start/finish timestamps:

| Variant | Approx wall time | ARI | Interpretation |
|---|---:|---:|---|
| `kornia_disk_smnn + platt` | `~5.1 min` | `0.4173` | fastest strong Kornia branch |
| `kornia_keynet_smnn + platt` | `~6.2 min` | `0.3524` | extra extractor cost, still manageable |
| `kornia_disk_adalam + platt` | `~7.8 min` | `0.0429` | slower and effectively non-competitive |
| `kornia_keynet_adalam + platt` | `~12.9 min` | `0.0000` | heavy and degenerate here |
| `kornia_disk_lg + isotonic` | `~21.5 min` | `0.3267` | valid but slow |
| `kornia_disk_lg + platt` | `~26.0 min` | `0.3734` | best slow branch, still far slower than `smnn` |

### Pair volume matters

For the fixed `kornia_disk_lg + platt` run, the diagnostics show:

- `calib_local_pairs = 46,674`
- `val_local_pairs = 21,321`
- `test_local_pairs = 76,052`
- total local pair scores across the run = `144,047`

Evidence:

- [diagnostics.json](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/artifacts/runs/k300_b300/ari_kornia/004-sal17krawfix-k300_b300-ari_kornia-kornia-disk-lg-cal-platt/SalamanderID2025/diagnostics.json#L100)

Current generated config for the rerun:

- `local_resize_long_edge: 384`
- `kornia_max_kp: 2048`
- `pair_batch_size: 32`
- `pair_num_workers: 0`
- `gating.enabled: false`

Evidence:

- [rerun config](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/experiments/06-calibration/002-salamander-a0-kornia-calibration-ladder/artifacts/launches/ari_kornia-run-disk-lg-rerun/generated_configs/k300_b300/ari_kornia/004-sal17krawfix-k300_b300-ari_kornia-kornia-disk-lg-cal-platt.yaml#L40)

## What The Code Is Actually Doing

### Kornia path is serial

The Kornia backend:

- extracts local features one image at a time
- caches them only for the current matrix build
- scores candidate pairs one pair at a time

Evidence:

- extractor choice: [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L49)
- image-by-image extraction loop: [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L208)
- per-pair matcher dispatch: [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L242)
- pair loop: [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L287)

### Kornia local matching is run three times per experiment

The pipeline calls `run_local_matching(...)` for:

- calibration
- validation
- test

Evidence:

- calibration call: [calibrate_stage.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/stages/calibrate_stage.py#L138)
- validation call: [dataset_fit.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/dataset_fit.py#L276)
- test call: [dataset_predict.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/dataset_predict.py#L133)

Interpretation:

- even if a single local matcher is “reasonable” per pair, total wall time becomes large because the same channel is recomputed over three disjoint subsets
- the current Kornia backend does not reuse extracted features across those stages

### Wildlife-tools gets batching and worker controls; Kornia does not

The wildlife-tools path uses:

- `pair_batch_size`
- `pair_num_workers`
- extractor worker configuration

Evidence:

- [wildlife_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/wildlife_backend.py#L252)
- [wildlife_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/wildlife_backend.py#L264)
- [wildlife_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/wildlife_backend.py#L283)

The Kornia path only consumes:

- `kornia_max_kp`
- `local_resize_long_edge`
- `match_score_mode`

Evidence:

- [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L327)

Implication:

- `local.pair_batch_size` is currently a no-op for Kornia
- `local.pair_num_workers` is currently a no-op for Kornia
- `local.local_max_kp` is currently a no-op for Kornia

This is not the same as a crash bug, but it is a meaningful pipeline footgun because the config strongly suggests otherwise.

### DISK + AdaLAM uses synthetic LAF geometry in this repo

For DISK, the repo constructs identity LAFs from keypoint coordinates only:

- unit affine shape
- no true scale
- no true orientation

Evidence:

- [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L195)

The installed Kornia DISK feature struct contains:

- keypoints
- descriptors
- detection scores

and does not provide explicit orientation/scale fields.

Interpretation:

- this likely hurts the usefulness of geometry-aware filtering for `kornia_disk_adalam`
- I treat this as an inference from code and API structure, not a directly benchmarked causal proof

## What The Official Sources Say

### LightGlue paper and official repo

Sources:

- https://arxiv.org/abs/2306.13643
- https://github.com/cvg/LightGlue

Relevant takeaways:

- The LightGlue paper says the model is adaptive to pair difficulty and becomes much faster on easier pairs.
- The official README says LightGlue speed depends materially on:
  - keypoint count
  - adaptive depth and width settings
  - FlashAttention
  - optional `torch.compile`
- The README’s explicit speed-focused advice is to:
  - decrease the number of keypoints
  - lower `depth_confidence`
  - lower `width_confidence`
  - use FlashAttention
  - use `matcher.compile(mode='reduce-overhead')`

Why this matters here:

- the current repo wrapper for Kornia LightGlue does not expose those params
- the current pipeline runs LightGlue one pair at a time instead of using a more throughput-oriented batch path
- therefore, this workspace is not using the main mechanisms the LightGlue authors describe for speed

### Kornia docs

Source:

- https://kornia.readthedocs.io/en/latest/feature.html

Relevant takeaways:

- Kornia exposes `LightGlueMatcher(feature_name='disk', params=None)`.
- Kornia documents `match_smnn(desc1, desc2, th=0.95, dm=None)`, which falls back to `torch.cdist` when a distance matrix is not provided.
- Kornia documents `match_adalam(...)` as descriptor matching followed by AdaLAM filtering.
- Kornia’s own recommendations page shows `DISK-LightGlue` and `OpenCV-DoG-AffNet-HardNet8-AdaLAM` as strong but different tradeoff points on image matching benchmarks.

Why this matters here:

- `smnn` is expected to be the cheaper primitive
- `AdaLAM` and `LightGlue` are expected to add extra work beyond plain descriptor matching
- the docs confirm that the repo is using valid official Kornia matcher families, but not necessarily in the throughput regime those tools are best at

### AdaLAM paper

Source:

- https://arxiv.org/abs/2006.04250

Relevant takeaways:

- AdaLAM is described as a hierarchical outlier filter that is both competitive and efficient.
- The paper explicitly says AdaLAM is designed to exploit modern parallel hardware.

Why this matters here:

- our current repo usage undercuts that advantage because AdaLAM is invoked separately for each pair in a serial loop
- the paper supports AdaLAM as a valid algorithmic option, but does not imply it will be fast in a non-batched Python loop over ~144k pair evaluations

### WildFusion and AnimalCLEF 2025 winner-style systems

Sources:

- https://arxiv.org/abs/2408.12934
- https://ceur-ws.org/Vol-4038/paper_251.pdf
- https://ceur-ws.org/Vol-4038/paper_253.pdf

Relevant takeaways:

- WildFusion argues that calibrated fusion of local and global similarity is the main win, not any single matcher in isolation.
- The first-place AnimalCLEF 2025 paper describes a weighted synthesis of multiple local matching tools after shortlist filtering.
- The second-place AnimalCLEF 2025 paper explicitly evaluated five local pipelines after a `B=300` shortlist, then calibrated and fused them.
- That same second-place paper reports nontrivial runtime for the full local-calibration stage, which is a useful reminder that rich local stacks are expensive even in strong systems.

Why this matters here:

- for this workspace, the strategy lesson is:
  - keep only a small number of promising local channels alive
  - calibrate and fuse them well
  - do not spend too much budget optimizing clearly dominated local branches

## Why The Slow Branches Are Slow

### `kornia_disk_lg`

This is slow because several expensive choices stack together:

- `LightGlue` is inherently heavier than `smnn`
- the current run uses `kornia_max_kp=2048`
- the pipeline evaluates `~144k` local pairs over calibration/validation/test
- each pair is matched independently in Python
- LightGlue speed controls from the official repo are not exposed in the workspace config
- no compile path is used

This is an inference from the local code plus the official LightGlue/Kornia docs. I am not claiming the model itself is “wrong”; I am claiming the current integration is throughput-unfriendly.

### `kornia_keynet_*`

These branches are slower because `KeyNetAffNetHardNet` is a heavier detector+affine-shape+descriptor stack than the DISK path used here.

Evidence:

- [kornia_backend.py](/mnt/beegfs/projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/src/animalclef_pipeline/match/kornia_backend.py#L49)

Interpretation:

- the runtime gap between `disk_*` and `keynet_*` is expected, not suspicious

### `*_adalam`

These branches are slower because AdaLAM adds geometry-aware outlier filtering after descriptor matching.

The installed Kornia defaults include:

- `area_ratio=100`
- `search_expansion=4`
- `ransac_iters=128`
- `min_inliers=6`
- `orientation_difference_threshold=30`
- `scale_rate_threshold=1.5`

Interpretation:

- `AdaLAM` doing more work than `smnn` is expected
- the larger issue is that this repo currently pays that cost separately for every pair

### Calibration method is not the main runtime driver

The `platt` and `isotonic` runtime differences are small relative to local matching. The expensive part is generating the local scores.

## Best Next Options For This Workspace

### Highest-value no-code experiments

1. For `kornia_disk_lg`, sweep `local.kornia_max_kp` downward first:
   - try `1024`
   - try `1536`
   - keep `2048` only if ARI clearly justifies the cost
2. Run a speed-first resize check for the same branch:
   - try `local.local_resize_long_edge=320`
   - try `336`
   - maybe `352`
3. Cut local pair volume before spending more time on matcher micro-tuning:
   - reduce shortlist `b`
   - or enable gating for a narrow candidate window
4. Keep `platt` as the default Kornia calibrator unless a stronger grouped-CV result says otherwise.

Why this order:

- these are the only changes that can materially reduce runtime immediately without code changes
- they are also the easiest to evaluate on ARI

### Highest-value small code changes

1. Expose Kornia LightGlue params in config:
   - `depth_confidence`
   - `width_confidence`
   - `filter_threshold`
   - `flash`
   - `mp`
   - optionally `n_layers`
2. Expose an optional Kornia LightGlue compile path for CUDA runs.
3. Expose the `smnn` threshold and AdaLAM config in the config schema, instead of hard-coding:
   - `smnn.th`
   - `adalam.ransac_iters`
   - `adalam.search_expansion`
   - `adalam.area_ratio`
   - `adalam.min_inliers`
4. Reuse Kornia features across calibration/validation/test when the image set overlaps, or cache extracted features to disk for the run.
5. Batch Kornia pair evaluation, especially for LightGlue.

Why this order:

- exposing params is easy and gives immediate search surface
- caching/batching is the real engineering fix for throughput

### Branches I would de-prioritize

- `kornia_keynet_adalam`
- `kornia_disk_adalam`

Reason:

- both are slower than the best `smnn` branch
- both are much worse on ARI in this experiment
- `disk_adalam` also has the synthetic-LAF limitation described above

## Errors Versus Expected Costs

### Real error

- `LightGlueMatcher.__init__() got an unexpected keyword argument 'features'`
- status: fixed

### Real design issue

- Kornia ignores several speed-related config knobs that users would reasonably expect to matter
- status: still present

### Likely algorithm/data mismatch

- `AdaLAM` is less attractive on the DISK branch because the repo fabricates basic LAF geometry instead of using learned scale/orientation metadata
- status: still present
- confidence: medium, because this is a code-informed inference rather than a direct ablation

### Expected cost, not an error

- `LightGlue` being slower than `smnn`
- `KeyNetAffNetHardNet` being slower than DISK
- a `B=300` shortlist producing tens of thousands of local pairs

## Recommended Decision For Salamander ARI Work

- Keep `kornia_disk_smnn + platt` as the reference Kornia branch.
- If you want one slower Kornia finalist to rescue, make it `kornia_disk_lg + platt`.
- Do not spend more Salamander time on the `*_adalam` branches unless you first change the integration shape or find a new accuracy hypothesis.
- If the goal is better ARI per unit compute, the next spend is more likely:
  - smaller, better-targeted Kornia LightGlue sweeps
  - or stronger fusion with already-good wildlife-tools channels
  - not a broader Kornia matcher matrix

## Concrete Follow-Up

If I had to pick the next three Kornia checks for this workspace, I would run:

1. `kornia_disk_lg + platt` with `kornia_max_kp=1024`
2. `kornia_disk_lg + platt` with `kornia_max_kp=1536`
3. `kornia_disk_smnn + platt` with a smaller `local_resize_long_edge` or a tighter local-pair budget

If code changes are allowed, I would prioritize:

1. exposing LightGlue params
2. enabling optional compile
3. removing the Kornia config no-op ambiguity

## Sources

- LightGlue paper: https://arxiv.org/abs/2306.13643
- LightGlue official repo and tuning notes: https://github.com/cvg/LightGlue
- Kornia feature docs: https://kornia.readthedocs.io/en/latest/feature.html
- AdaLAM paper: https://arxiv.org/abs/2006.04250
- WildFusion paper: https://arxiv.org/abs/2408.12934
- AnimalCLEF 2025 first-place paper: https://ceur-ws.org/Vol-4038/paper_251.pdf
- AnimalCLEF 2025 second-place paper: https://ceur-ws.org/Vol-4038/paper_253.pdf
