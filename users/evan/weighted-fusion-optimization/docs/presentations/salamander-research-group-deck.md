# Salamander ARI Story

## From Baseline to Best-Known Result

- Presenter: `TODO`
- Group / lab: `TODO`
- Date: `TODO`
- Goal: explain what we tried for `SalamanderID2025`, what improved ARI, what hurt ARI, and what we should run next

**Suggested visual**

- Title slide with one salamander image, one pipeline diagram, and one headline number
- Optional headline number: `Baseline ARI 0.1870 -> Current best-known reviewed ARI 0.4586`

**Sources**

- [Current working knowledge](../concepts/working-knowledge.md)
- [Status log](../../STATUS.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)

---

# Executive Summary

- Our workspace Salamander baseline started at `ARI 0.1870` with a global-only MegaDescriptor setup.
- The clearest early gains came from better preprocessing, then test-time augmentation, then stronger local matching.
- The cleanest step-by-step proof ladder reaches `ARI 0.3141`.
- Later calibration and fusion work on a different raw-A0 branch pushed the best-known reviewed Salamander result much higher, to `ARI 0.4586`.
- Not every promising idea held up. Some single-fold wins disappeared in 5-fold review, and "use every channel" was clearly worse than a narrower stack.

**Plain-English takeaway**

- The big lesson is not "more complexity always helps."
- The winning pattern is: cleaner inputs, better pair checking, calibration that makes local scores more trustworthy, and a carefully chosen fusion recipe.

**Suggested visual**

- One ladder chart with two colors:
  - clean proof ladder to `0.3141`
  - current best-known endpoint at `0.4586`

**Sources**

- [Working knowledge](../concepts/working-knowledge.md)
- [Status log](../../STATUS.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)

---

# Why Salamanders Are Hard

- `SalamanderID2025` has `1,388` train images and `587` labeled train identities.
- That is only `2.36` images per identity on average, with median `1`.
- In plain English: many individuals appear only once, so the model gets very little repeated evidence per animal.
- This makes false links and missed true links especially expensive.
- It also makes calibration fragile, because there are fewer reliable positive pairs to learn from.

**Why that matters for the talk**

- This is why small-looking pipeline changes can make a real difference.
- It is also why we should trust grouped 5-fold results more than one lucky fold.

**Suggested visual**

- Small table or infographic:
  - `587` train identities
  - `2.36` images per identity
  - `689` test images
- Optional histogram of images per identity

**Sources**

- [Species overview](../animalclef2026_species_overview.md)

---

# What Baseline Means Here

## Competition-host starter baseline

- The host example uses `MegaDescriptor` for `SalamanderID2025`.
- It clusters with `DBSCAN`.
- The starter notebook itself says the `eps` values are chosen rather arbitrarily.

## Workspace baseline

- Our workspace baseline is the staged-package `A0` MegaDescriptor run.
- It is global-only: no local matcher, no calibration, no fusion.
- It uses mutual kNN retrieval and tuned connected-components clustering.
- This baseline gives Salamander `ARI 0.1870`.

**Plain-English takeaway**

- For this presentation, the workspace baseline is the right numeric anchor, because later experiments are built on the same pipeline family.
- The host baseline is still useful context because it shows the competition's starting assumptions.

**Suggested visual**

- Two-column comparison:
  - host baseline
  - workspace A0 baseline

**Sources**

- [Host baseline example](../../examples/animalclef-2026-baseline.py)
- [Baseline overview](../../experiments/01-baseline/README.md)
- [Baseline results](../../experiments/01-baseline/001-baseline-megadescriptor/results.md)

---

# How the Pipeline Works

1. Start with the image and clean or normalize it.
2. Build a global descriptor to find likely candidate matches.
3. Optionally run a local matcher to verify those candidate pairs more carefully.
4. Calibrate scores so they behave more consistently.
5. Fuse the evidence from global and local signals.
6. Cluster images into individual animals.

**Where gains can happen**

- Preprocessing can make useful identity cues easier to see.
- Retrieval can improve or hurt which candidate pairs are even considered.
- Local matching can rescue hard cases or add noise.
- Calibration and fusion can turn good local signals into actual ARI gains.

**Suggested visual**

- Simple left-to-right pipeline figure:
  - image
  - preprocess
  - retrieve
  - local match
  - calibrate / fuse
  - cluster

**Sources**

- [CLI entrypoint](../../src/animalclef_pipeline/__main__.py)
- [Experiment runner](../../src/animalclef_pipeline/run_experiment.py)

---

# How We Judge Evidence

- Primary metric: `ARI`
- Supporting metrics: `Pairwise F1` and `BCubed F1`
- Strongest evidence: grouped `5-fold` cross-validation
- Weaker but still useful evidence: matched single-fold ablations
- Discovery wins do not automatically become defaults

**Decision labels used in this talk**

- `Promote`: strong enough to change the default comparison point
- `Supported`: useful lesson, but not the main default
- `Negative`: hurt ARI or failed badly enough to stop promoting
- `Queued`: worth testing, but not yet decision-ready

**Plain-English takeaway**

- A one-off win is interesting.
- A repeated win is trustworthy.

**Suggested visual**

- Evidence-strength legend:
  - green = grouped 5-fold
  - yellow = single-fold / matched ablation
  - red = negative
  - blue = queued

**Sources**

- [Working knowledge rules](../concepts/working-knowledge.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)

---

# The Clean Proof Ladder

This is the simplest baseline-to-improvement story for a mixed audience.

| Step | Experiment | Salamander ARI | Main message |
|---|---|---:|---|
| Baseline | `001-baseline-megadescriptor` | `0.1870` | global-only starting point |
| Better preprocessing | `003-salamander-sam3-mask-crop-ablation` | `0.2752` | segmentation-aware square-pad helps a lot |
| Better TTA | `008-salamander-squarepad-tta-sweep` | `0.2821` | `vflip` helps on this branch |
| Better local matching | `001-salamander-aliked-operating-point` | `0.3141` | stronger ALIKED operating point gives the best clean reviewed ladder |

**Important caveat**

- This is the cleanest story, not the final leaderboard.
- The `0.4586` result comes later from a stronger calibration and fusion branch built on raw A0.

**Suggested visual**

- Ladder chart with four steps
- Put the caveat in a callout box: "clean proof ladder, not final best-known endpoint"

**Sources**

- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)
- [Baseline overview](../../experiments/01-baseline/README.md)
- [Local operating point result](../../experiments/05-local-matching/001-salamander-aliked-operating-point/results.md)

---

# The Best-Known Reviewed Endpoint

The latest reviewed Salamander leader is not the `0.3141` proof-ladder result.

| Stage | Best reviewed result | ARI | Why it matters |
|---|---|---:|---|
| Single-channel calibrated control | `wt_disk_lg + matches + platt` | `0.3831` | shows calibration and route choice matter |
| Multichannel fused winner | raw core-4 `matches + platt + powell_linear` | `0.4586` | current best-known reviewed Salamander result |

**Plain-English takeaway**

- After preprocessing and local matching made the pair scores better, calibration and fusion unlocked another large jump.
- This later branch beat the earlier proof-ladder endpoint by a wide margin.

**Suggested visual**

- Small two-step ladder:
  - `0.3831`
  - `0.4586`
- Add a note: "later branch on raw A0, not the same exact base as the square-pad proof ladder"

**Sources**

- [Working knowledge](../concepts/working-knowledge.md)
- [Single-channel route decision](../../experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/results.md)
- [Multichannel fusion winner](../../experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)

---

# Stage 1: Preprocessing

## What helped

- `sam3_masked_rgb_square_pad` was the first major Salamander jump.
- In its matched ablation, it improved ARI from `0.1543` on the raw in-sweep control to `0.2752`.
- Later on the square-pad branch, `tta_vflip` improved the reviewed 5-fold mean from `0.2321` to `0.2821`.

## What hurt or failed

- Spot-masked local preprocessing did not help. In the spot baseline comparison, it stayed at `0.1177`.
- Body-base TTA did not become a new default. Its best reviewed result was only `0.2565`, which was small, unstable, and still behind the raw-base `tta_vflip` branch.

**Plain-English takeaway**

- Better cropping and masking helped when they kept the important body information.
- More aggressive or more specialized masking was not automatically better.

**Suggested visual**

- Before / after image panel:
  - raw
  - masked resize
  - masked square-pad
- Side bar with the key ARI numbers

**Sources**

- [Preprocessing README](../../experiments/02-preprocessing/README.md)
- [SAM3 mask crop ablation](../../experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md)
- [Square-pad TTA sweep](../../experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md)
- [Body-base TTA sweep](../../experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/results.md)
- [Spot baseline comparison](../../experiments/02-preprocessing/005-salamander-spot-baseline-comparison/results.md)

---

# Preprocessing: Slide To Show

## Recommended figure

- Use the visualization outputs from the SAM3 preprocessing experiment:
  - `salamander_before_segmentation_grid.png`
  - `salamander_after_sam3_masked_rgb_grid.png`
  - `salamander_after_sam3_masked_rgb_square_pad_grid.png`
  - `salamander_after_sam3_masked_rgb_square_pad_fullframe_grid.png`

## Suggested caption

- "The winning preprocessing recipe removed obvious background noise while keeping the salamander body shape and identity cues."

## Talking point

- This slide is worth keeping because it is the easiest way for a non-technical audience to see why preprocessing might affect ARI.

**Sources**

- [Preprocessing README](../../experiments/02-preprocessing/README.md)

---

# Stage 2: Global Embeddings And Multiview Retrieval

- The main question here was whether adding an extra raw view to the global embedding stage helps.
- Discovery looked promising:
  - `default-plus-raw-avg` beat control by `+0.0527` on fold `0`
- But the grouped 5-fold review collapsed that into a tie:
  - `0.2822` vs `0.2821`

**What we learned**

- Extra views can help on some folds.
- But on other folds they make the graph too conservative and fragment true matches.
- So this was a real signal, but not a promotable one.

**Plain-English takeaway**

- More views were not a free upgrade.
- They sometimes removed bad edges, but they also removed good edges.

**Suggested visual**

- Fold-by-fold delta bar chart for `default-plus-raw-avg` minus control
- Highlight that some folds are positive and some are negative

**Sources**

- [Global embedding README](../../experiments/03-global-embeddings/README.md)
- [Multiview retrieval result](../../experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)

---

# Stage 3: Retrieval Graph

- Retrieval decides which pairs even get checked later.
- A slimmer shortlist variant, `k050-b030-mutual-on-raw`, gave a real tradeoff:
  - ARI fell slightly from `0.3647` to `0.3621`
  - but graph safety improved
  - largest-cluster share dropped from `0.3179` to `0.2279`

**Plain-English takeaway**

- A safer graph is not enough if it also drops true same-animal links.
- For ARI-first selection, the control stayed better.
- For future public-leaderboard robustness work, this is still worth remembering.

**Suggested visual**

- Two-axis tradeoff figure:
  - x-axis = ARI
  - y-axis = largest-cluster share or cross-identity edge rate
- Or a simple "better ARI vs safer graph" table

**Sources**

- [Retrieval graph README](../../experiments/04-retrieval-graph/README.md)
- [Shortlist rerank sweep result](../../experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/results.md)

---

# Stage 4: Local Matching

This stage produced one of the strongest and most reliable Salamander gains.

## Main result

- On the square-pad branch, `local_resize_long_edge=448` and `local_max_kp=1536` was the best reviewed ALIKED operating point.
- That setting reached grouped 5-fold mean `ARI 0.3141`.
- It beat the earlier reviewed `008` `tta_vflip` control by `+0.0320`.

## Another useful lesson

- On the raw-A0 local bootstrap, just increasing shortlist density from `k050_b050` to `k300_b300` improved ARI from `0.2266` to `0.2917`.

**Plain-English takeaway**

- Local matching clearly helps Salamander when the candidate pairs are good enough.
- But pushing the keypoint cap too high did not keep helping. Past `1536`, the returns fell off.

**Suggested visual**

- Bar chart of ALIKED operating points
- Separate small bar chart for `k050_b050` vs `k300_b300`

**Sources**

- [Local matching README](../../experiments/05-local-matching/README.md)
- [ALIKED operating point result](../../experiments/05-local-matching/001-salamander-aliked-operating-point/results.md)
- [Raw-A0 local budget bootstrap](../../experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)

---

# Stage 5: Calibration

- The key question was whether the local matcher should use `match_ratio` or raw `matches`, and which calibrator works best.
- Grouped 5-fold review closed that question for the single-channel wildlife branch.

| Route | Mean ARI | Message |
|---|---:|---|
| `wt_disk_lg + matches + platt` | `0.3831` | winner |
| `wt_aliked_lg + matches + platt` | `0.3257` | solid but weaker |
| `wt_disk_lg + match_ratio + platt` | `0.2693` | clearly worse |
| `wt_aliked_lg + match_ratio + platt` | `0.2606` | clearly worse |

**Plain-English takeaway**

- On this branch, calibration matters.
- And once calibration is in place, raw match counts beat ratio scoring.

**Suggested visual**

- Four-bar comparison chart
- Add a short label: "Calibration rescued useful signal, but only on the right route"

**Sources**

- [Calibration README](../../experiments/06-calibration/README.md)
- [Score-mode route decision](../../experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/results.md)
- [Working knowledge](../concepts/working-knowledge.md)

---

# Stage 6: Fusion

Fusion is where the current best-known Salamander result appears.

| Variant | Mean ARI | Message |
|---|---:|---|
| raw core-4 `matches + platt + powell_linear` | `0.4586` | overall winner |
| raw core-4 `matches + platt + equal_average` | `0.4039` | strong simpler runner-up |
| ratio core-4 `match_ratio + platt + powell_linear` | `0.4299` | good but still behind raw counts |
| ratio core-4 `match_ratio + platt + equal_average` | `0.3526` | clear loser |

**Plain-English takeaway**

- A carefully chosen multichannel fusion recipe helped a lot.
- Weighted linear fusion was better than simple equal averaging on this branch.
- Raw counts stayed better than ratio scoring even after moving to multichannel fusion.

**Suggested visual**

- Ranked bar chart of the four grouped-CV finalists
- Put `0.4586` in a callout bubble

**Sources**

- [Fusion README](../../experiments/07-fusion/README.md)
- [Multichannel route decision](../../experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)
- [Working knowledge](../concepts/working-knowledge.md)

---

# Fusion Negative Result: More Channels Was Not Better

- We also directly tested the naive "use every local channel" idea.
- That grouped 5-fold run reached only `ARI 0.3490`.
- It was worse than both reviewed raw core-4 controls:
  - `0.4586` for `powell_linear`
  - `0.4039` for `equal_average`

**Plain-English takeaway**

- This is one of the cleanest negative results in the Salamander track.
- More channels did not mean more signal.
- In this case, the weaker channels diluted the stronger core.

**Suggested visual**

- Three bars:
  - core-4 `powell_linear`
  - core-4 `equal_average`
  - all-channel stack

**Sources**

- [All-matchers negative result](../../experiments/07-fusion/003-salamander-a0-all-matchers-platt/results.md)
- [Multichannel winner](../../experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)

---

# Stage 7: Species-Specialized Ideas

## Orientation canonicalization

- Metadata-driven rotation was a negative result on the reviewed base.
- The control stayed at `0.3647`, while canonicalized variants fell to `0.2660`, `0.2575`, and `0.2192`.

## Spot geometry

- The equal-average spot-geometry additions were also negative.
- The in-sweep raw control stayed at `0.3647`.
- Best geometry challenger, `raw-plus-delaunay`, dropped to `0.2569`.

**Plain-English takeaway**

- These experiments are still useful because they rule out tempting ideas.
- They also suggest that weak or noisy specialized signals should not be given heavy equal weight too early.

**Suggested visual**

- Two mini tables:
  - orientation variants
  - spot geometry variants

**Sources**

- [Species-specialized README](../../experiments/10-species-specialized/README.md)
- [Orientation result](../../experiments/10-species-specialized/001-salamander-orientation-canonicalization/results.md)
- [Spot geometry result](../../experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md)

---

# What Clearly Helped ARI

## High-confidence positives

| Idea | Best reviewed ARI | Confidence | Main lesson |
|---|---:|---|---|
| `sam3_masked_rgb_square_pad` preprocessing | `0.2752` | matched ablation | better preprocessing matters |
| Raw-base `tta_vflip` | `0.2821` | grouped 5-fold | TTA helped on this branch |
| ALIKED `448 / 1536` | `0.3141` | grouped 5-fold | stronger local operating point matters |
| `wt_disk_lg + matches + platt` | `0.3831` | grouped 5-fold | calibration and route choice matter |
| Core-4 `matches + platt + powell_linear` | `0.4586` | grouped 5-fold | careful fusion gives the largest reviewed gain |

**Plain-English takeaway**

- The strongest gains came from:
  - making the image cleaner
  - checking candidate pairs more carefully
  - calibrating those pair scores
  - combining only the channels that proved their value

**Suggested visual**

- Ranked table with green highlighting

**Sources**

- [Working knowledge](../concepts/working-knowledge.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)
- [Status log](../../STATUS.md)

---

# What Hurt ARI Or Failed To Hold Up

| Idea | Best reviewed outcome | Why it did not become a default |
|---|---:|---|
| Spot-masked local branch | `0.1177` to `0.1384` depending on variant | stayed below baseline and later stronger branches |
| Body-base TTA | `0.2565` | gain was too small and unstable |
| Multiview raw-avg retrieval | `0.2822` | tie with higher variance, not a real upgrade |
| Slimmer retrieval graph | `0.3621` | graph safer but ARI slightly worse |
| Orientation canonicalization | `0.2660` best challenger | clearly below control |
| Spot geometry additions | `0.2569` best challenger | clearly below raw control |
| All-matchers fusion | `0.3490` | diluted the better core channels |

**Plain-English takeaway**

- Many ideas were not useless, but they were not strong enough, stable enough, or clean enough to promote.

**Suggested visual**

- Red / amber table:
  - red = clear negative
  - amber = interesting but not promotable

**Sources**

- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)
- [Multiview result](../../experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)
- [All-matchers result](../../experiments/07-fusion/003-salamander-a0-all-matchers-platt/results.md)
- [Orientation result](../../experiments/10-species-specialized/001-salamander-orientation-canonicalization/results.md)
- [Spot geometry result](../../experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md)

---

# Current Best-Known Salamander Configuration

## If I had to summarize the current leader in plain English

- Start from the raw A0 Salamander branch.
- Use a dense shortlist.
- Use a strong local wildlife core:
  - `ALIKED`
  - `DISK`
  - `SIFT`
  - `SuperPoint`
- Score with raw match counts.
- Calibrate with `platt`.
- Fuse with weighted linear fusion using `powell_linear`.

## Current reviewed result

- grouped 5-fold mean `ARI 0.4586`

**Why this matters**

- This is the best current comparison anchor for any new Salamander fusion, ensemble, or add-on experiment.

**Suggested visual**

- One architecture diagram with the winning stack highlighted

**Sources**

- [Working knowledge](../concepts/working-knowledge.md)
- [Multichannel fusion winner](../../experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)
- [Status log](../../STATUS.md)

---

# Queued And Active Work By Pipeline Stage

## Preprocessing / proof

- `SAL-15`: Salamander proof ladder rerun pack

## Calibration / fusion

- `SAL-23`: backend-aware fusion confirmation matrix
- `SAL-24`: Kornia tuning ladder

## Species-specialized / future ideas

- `SAL-10`: soft-mask or contour-band local matching
- `SAL-14`: dual-backbone fine-tune

**What is active right now**

- `STATUS.md` shows active `optimizer_backend` and `disk_lg_budget` jobs tied to the Salamander fusion and Kornia follow-up tracks.

**Suggested visual**

- Simple queue table with columns:
  - stage
  - question
  - readiness
  - why it matters

**Sources**

- [Experiment backlog](../experiments/backlog.md)
- [Status log](../../STATUS.md)

---

# Recommended Next Questions

1. Does the current fusion winner stay best under the backend and optimizer confirmation matrix?
2. Can a narrow Kornia add-on help without repeating the "all channels" failure?
3. Can the proof ladder pack make the baseline-to-best story even cleaner for reporting and reruns?
4. Is there a species-specialized idea worth reviving only after the current winner is locked down?

**Plain-English recommendation**

- The next work should stay narrow and attribution-safe.
- We already learned that broad "try everything at once" expansions are not reliable.

**Suggested visual**

- Prioritized roadmap:
  - now
  - next
  - later

**Sources**

- [Experiment backlog](../experiments/backlog.md)
- [Status log](../../STATUS.md)
- [Fusion confirmation pack](../../experiments/07-fusion/004-salamander-a0-fusion-confirmation-matrix/results.md)

---

# Practical Conclusion For The Group

- The Salamander track improved a lot from baseline.
- The most trustworthy story is:
  - cleaner inputs
  - better pair verification
  - calibration that makes scores usable
  - fusion that keeps only the channels that earn their weight
- The most important warning is that not all clever additions help.
- The strongest current claim is not just that the model got better, but that we now know which classes of changes deserve more budget and which do not.

**One-sentence conclusion**

- "The Salamander gains are real, but they came from disciplined selection, not from stacking every available idea."

**Suggested visual**

- Closing summary slide with:
  - `0.1870 -> 0.4586`
  - three green bullets
  - three red bullets

**Sources**

- [Working knowledge](../concepts/working-knowledge.md)
- [Status log](../../STATUS.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)

---

# Appendix: Suggested Figure List

## Use these if you want a more visual talk

Run:

- `MPLCONFIGDIR=/scratch/esmit61/tmp/matplotlib /projects/esmit61/animalclef-2026/users/evan/weighted-fusion-optimization/.venv/bin/python docs/presentations/scripts/generate_salamander_figures.py`

Outputs land in:

- `docs/presentations/artifacts/salamander-figures/`

Generated figures:

1. `01_dataset_profile.png`
2. `02_proof_ladder.png`
3. `03_preprocessing_squarepad_grid.png`
4. `04_preprocessing_ari_comparison.png`
5. `05_tta_and_body_tta.png`
6. `06_multiview_fold_deltas.png`
7. `07_retrieval_tradeoff.png`
8. `08_local_matching_operating_points.png`
9. `09_calibration_route_decision.png`
10. `10_fusion_finalists.png`
11. `11_negative_results_summary.png`

Note:

- `03_preprocessing_squarepad_grid.png` is currently a placeholder because the saved SAM3 visualization grid is not present in the workspace yet.
- `figure_manifest.json` in the same output directory maps each image to its slide hint and source files.

**Sources**

- [Preprocessing README](../../experiments/02-preprocessing/README.md)
- [Multiview result](../../experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)
- [Fusion README](../../experiments/07-fusion/README.md)

---

# Appendix: Legacy Salamander Context

- The older flat-pipeline Salamander experiments are useful historical context.
- They are not the right evidence to mix directly into the main storyline, because the repo now treats the staged package as authoritative.
- If you mention them, frame them as:
  - earlier ideas that motivated later work
  - not directly comparable to current staged-package numbers

**Suggested visual**

- Small historical timeline
- Keep it to one appendix slide unless the audience explicitly asks

**Sources**

- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)
- [Backlog and current workspace docs](../experiments/backlog.md)

---

# Appendix: Source List

## Core workspace sources

- [Species overview](../animalclef2026_species_overview.md)
- [Working knowledge](../concepts/working-knowledge.md)
- [Salamander ARI audit](../concepts/salamander-ari-improvement-audit.md)
- [Experiment backlog](../experiments/backlog.md)
- [Status log](../../STATUS.md)

## Key experiment results used in this deck

- [A0 baseline overview](../../experiments/01-baseline/README.md)
- [Preprocessing track README](../../experiments/02-preprocessing/README.md)
- [003 preprocessing result](../../experiments/02-preprocessing/003-salamander-sam3-mask-crop-ablation/results.md)
- [005 spot baseline result](../../experiments/02-preprocessing/005-salamander-spot-baseline-comparison/results.md)
- [008 TTA result](../../experiments/02-preprocessing/008-salamander-squarepad-tta-sweep/results.md)
- [009 body TTA result](../../experiments/02-preprocessing/009-salamander-squarepad-body-tta-sweep/results.md)
- [Multiview result](../../experiments/03-global-embeddings/001-salamander-multiview-retrieval-sweep/results.md)
- [Retrieval result](../../experiments/04-retrieval-graph/007-salamander-shortlist-rerank-sweep/results.md)
- [Local operating-point result](../../experiments/05-local-matching/001-salamander-aliked-operating-point/results.md)
- [Local budget bootstrap](../../experiments/05-local-matching/003-salamander-a0-local-budget-bootstrap/results.md)
- [Calibration route decision](../../experiments/06-calibration/004-salamander-a0-score-mode-calibration-route-decision/results.md)
- [Fusion winner](../../experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision/results.md)
- [All-matchers negative result](../../experiments/07-fusion/003-salamander-a0-all-matchers-platt/results.md)
- [Orientation result](../../experiments/10-species-specialized/001-salamander-orientation-canonicalization/results.md)
- [Spot geometry result](../../experiments/10-species-specialized/002-salamander-raw-plus-spot-geometry/results.md)
- [Proof ladder pack](../../experiments/10-species-specialized/004-salamander-proof-ladder/results.md)

## Broader context sources

- [Competition host baseline example](../../examples/animalclef-2026-baseline.py)
- [AnimalCLEF 2025 local reference pack](../references/literature/animalclef-2025/README.md)
