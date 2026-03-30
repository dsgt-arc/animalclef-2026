# Salamander A0 All Matchers Platt

This pack is the direct "use everything together" follow-up for Salamander raw A0.

It asks one narrow question:

- does adding every reviewed wildlife-tools and Kornia local channel to the current raw-count `platt` fusion stack improve over the wildlife-only core-4 control?

Pinned local stack:

- `wt_aliked_lg`
- `wt_disk_lg`
- `wt_sift_lg`
- `wt_superpoint_lg`
- `wt_loftr`
- `kornia_keynet_adalam`
- `kornia_keynet_smnn`
- `kornia_disk_adalam`
- `kornia_disk_smnn`
- `kornia_disk_lg`

Pinned shared settings:

- raw A0 preprocessing
- `k=300`, `b=300`, `mutual_knn=true`
- `local.match_score_mode=matches`
- `calibration.method=platt`
- `fusion.method=equal_average`
- `clustering.method=agglo`
- grouped 5-fold CV

Main entry point:

- `sbatch experiments/07-fusion/003-salamander-a0-all-matchers-platt/train.sbatch`

Primary comparison anchor:

- `experiments/07-fusion/002-salamander-a0-wildlife-multichannel-route-decision`
- current reviewed core-4 wildlife grouped-CV leader: mean `ari_selected=0.4039`
