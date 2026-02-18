"""Per-extractor calibration fitting task."""

import pickle
import zlib
import luigi
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset
from wildlife_tools.similarity.calibration import IsotonicCalibration

from .base import BaseTask
from .extract import ExtractFeatures
from .builders import build_matcher


def _slice_feature_dataset(fd, mask):
    """Slice a FeatureDataset by boolean mask array."""
    indices = np.where(mask)[0]
    if isinstance(fd.features, list):
        features = [fd.features[i] for i in indices]
    else:
        features = fd.features[indices]
    return FeatureDataset(
        features=features,
        metadata=fd.metadata.iloc[indices].reset_index(drop=True),
        col_label=fd.col_label,
        load_label=fd.load_label,
    )


def _split_cal_val(train_fd):
    """Split train FeatureDataset into cal (80%) and val (20%) by stratified image sampling.

    Splits images within each identity so both halves share identities,
    ensuring positive matches (same-identity pairs) exist across splits.

    Identities with only 1 image go entirely to cal. This is intentional:
    singletons cannot contribute positive pairs in val (no second image to
    match), so they are only useful as gallery candidates in the cal set.
    Identities with 2 images get 1 in each split (max(1, int(0.8*2)) = 1).
    """
    rng = np.random.default_rng(42)
    cal_indices = []
    val_indices = []

    for identity, group in train_fd.metadata.groupby("identity"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        split = max(1, int(0.8 * len(idx)))
        cal_indices.extend(idx[:split])
        val_indices.extend(idx[split:])

    cal_mask = np.zeros(len(train_fd.metadata), dtype=bool)
    val_mask = np.zeros(len(train_fd.metadata), dtype=bool)
    cal_mask[cal_indices] = True
    val_mask[val_indices] = True

    return _slice_feature_dataset(train_fd, cal_mask), _slice_feature_dataset(
        train_fd, val_mask
    )


def _shard_indices(image_ids, shard, num_shards):
    """Return sorted row indices assigned to this shard via CRC32 hashing."""
    return np.array(
        [
            i
            for i, iid in enumerate(image_ids)
            if zlib.crc32(str(iid).encode()) % num_shards == shard
        ],
        dtype=np.intp,
    )


def _get_priority_pairs(scores, B):
    """Get top-B pairs per query from a similarity matrix."""
    pairs = []
    for i in range(scores.shape[0]):
        top_B = np.argsort(scores[i])[-B:]
        for j in top_B:
            pairs.append((i, int(j)))
    return pairs


class ScoreCalibrationShard(BaseTask):
    """Score a shard of val queries against the full cal set for calibration.

    Uses megadescriptor cosine similarity to shortlist top-B pairs, then
    scores with the target extractor's LightGlue matcher. Saves row indices,
    scores, and identity-match hits for downstream isotonic fitting.
    """

    resources = {"gpu": 1}

    extractor_name = luigi.Parameter(description="Extractor name")
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    shard = luigi.IntParameter(description="Shard index (0-based)")
    num_shards = luigi.IntParameter(default=1, description="Total number of shards")

    def requires(self):
        return {
            "train": ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=self.extractor_name,
                split="train",
            ),
            "mega_train": ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name="megadescriptor",
                split="train",
            ),
        }

    def output(self):
        B = int(self.shortlist_B)
        name = str(self.extractor_name)
        s = int(self.shard)
        ns = int(self.num_shards)
        return self.output_path("calibration", "shards", f"{name}_B{B}_s{s}of{ns}.npz")

    def run(self):
        inputs = self.input()
        name = str(self.extractor_name)
        n_shards = int(self.num_shards)
        shard_idx = int(self.shard)
        B = int(self.shortlist_B)

        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)

        train_fd = FeatureDataset.from_file(inputs["train"].path)
        cal_fd, val_fd = _split_cal_val(train_fd)

        # Shard the val queries
        val_ids = val_fd.metadata["image_id"].values
        indices = _shard_indices(val_ids, shard_idx, n_shards)
        shard_set = set(indices.tolist())

        # Shortlist pairs using megadescriptor cosine similarity
        mega_train_fd = FeatureDataset.from_file(inputs["mega_train"].path)
        mega_cal_fd, mega_val_fd = _split_cal_val(mega_train_fd)

        priority_matcher = build_matcher("megadescriptor")
        priority_scores = priority_matcher(mega_val_fd, mega_cal_fd)
        all_pairs = _get_priority_pairs(priority_scores, B)
        shard_pairs = [(i, j) for i, j in all_pairs if i in shard_set]

        # Score shortlisted pairs with the target extractor
        matcher = build_matcher(name)
        scores = matcher(val_fd, cal_fd, pairs=shard_pairs)

        # Build identity-match grid (hits)
        val_labels = val_fd.metadata["identity"].values
        cal_labels = cal_fd.metadata["identity"].values
        hits = np.tile(val_labels, (len(cal_labels), 1)).T == np.tile(
            cal_labels, (len(val_labels), 1)
        )

        # Extract shard rows
        np.savez(
            self.output().path,
            indices=indices,
            scores=scores[indices],
            hits=hits[indices],
        )


class FitExtractorCalibration(BaseTask):
    """Assemble calibration shards and fit isotonic calibration.

    CPU-only task: loads shard .npz files, fits isotonic regression on
    the non-NaN (shortlisted) score/hit pairs.
    """

    extractor_name = luigi.Parameter(description="Extractor name")
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    num_shards = luigi.IntParameter(
        default=1, description="Number of calibration shards"
    )

    def requires(self):
        return {
            f"shard_{s}": ScoreCalibrationShard(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=self.extractor_name,
                shortlist_B=self.shortlist_B,
                shard=s,
                num_shards=self.num_shards,
            )
            for s in range(int(self.num_shards))
        }

    def output(self):
        B = int(self.shortlist_B)
        ns = int(self.num_shards)
        return self.output_path("calibration", f"{self.extractor_name}_B{B}_ns{ns}.pkl")

    def run(self):
        if not self.has_train:
            raise ValueError(
                f"FitExtractorCalibration: {self.species} has no training data"
            )

        inputs = self.input()
        n_shards = int(self.num_shards)

        # Collect all scored pairs across shards
        all_scores = []
        all_hits = []
        for s in range(n_shards):
            data = np.load(inputs[f"shard_{s}"].path)
            scores_shard = data["scores"]
            hits_shard = data["hits"]
            # Only keep non-NaN (shortlisted) pairs
            mask = ~np.isnan(scores_shard.flatten())
            all_scores.append(scores_shard.flatten()[mask])
            all_hits.append(hits_shard.flatten()[mask])

        scores_flat = np.concatenate(all_scores)
        hits_flat = np.concatenate(all_hits).astype(float)

        calibration = IsotonicCalibration()
        calibration.fit(scores_flat, hits_flat)

        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output().path, "wb") as f:
            pickle.dump(calibration, f)
