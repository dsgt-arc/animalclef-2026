"""Similarity computation tasks: priority pairs, per-extractor scores, fusion."""

import pickle
import zlib
import luigi
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset

from .base import BaseTask, EXTRACTOR_NAMES
from .extract import ExtractFeatures
from .calibrate import FitExtractorCalibration
from .builders import build_pipeline, build_matcher


def _get_priority_pairs(scores, B):
    """Get top-B pairs per query from a priority similarity matrix."""
    pairs = []
    for i in range(scores.shape[0]):
        top_B = np.argsort(scores[i])[-B:]
        for j in top_B:
            pairs.append((i, int(j)))
    return pairs


def _mask_to_pairs(scores, pairs):
    """Mask non-shortlisted cells to NaN.

    Some matchers (CosineSimilarity) return dense matrices ignoring
    the pairs argument. This ensures only shortlisted cells survive,
    so that nanmean fusion treats all extractors uniformly -- only
    shortlisted pairs contribute.
    """
    mask = np.full(scores.shape, False)
    for i, j in pairs:
        mask[i, j] = True
    scores[~mask] = np.nan
    return scores


def _fuse_scores(all_scores, backfill=None, calibrated=False):
    """Fuse per-extractor score matrices into a single similarity matrix.

    When calibrated=True (species with training data), scores are already
    isotonic-calibrated P(same identity) on a common [0, 1] scale and are
    averaged directly.  When calibrated=False (discovery-only species),
    scores are on incompatible scales (cosine 0-1 vs match counts 0-512)
    and are min-max normalized to [0, 1] before averaging.

    If backfill is provided, uses it to fill cells where all extractors
    are NaN (instead of -inf). This provides a baseline similarity for
    non-shortlisted pairs using dense MegaDescriptor cosine scores.
    """
    if calibrated:
        fused = np.nanmean(all_scores, axis=0)
    else:
        normalized = []
        for s in all_scores:
            finite = s[np.isfinite(s)]
            if len(finite) == 0 or finite.max() == finite.min():
                normalized.append(s)
            else:
                norm = (s - finite.min()) / (finite.max() - finite.min())
                normalized.append(norm)
        fused = np.nanmean(normalized, axis=0)
    if backfill is not None:
        return np.where(np.isnan(fused), backfill, fused)
    return np.where(np.isnan(fused), -np.inf, fused)


def _shard_indices(image_ids, shard, num_shards):
    """Return sorted row indices assigned to this shard via CRC32 hashing.

    Deterministic: same image_id always maps to the same shard regardless
    of dataset ordering. Uniform distribution across shards.
    """
    return np.array(
        [
            i
            for i, iid in enumerate(image_ids)
            if zlib.crc32(str(iid).encode()) % num_shards == shard
        ],
        dtype=np.intp,
    )


class ComputePriorityPairs(BaseTask):
    """Compute top-B shortlist pairs using uncalibrated MegaDescriptor cosine similarity.

    Shared by all per-extractor scoring tasks to avoid redundant computation.
    """

    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")

    def requires(self):
        deps = {
            "mega_test": ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name="megadescriptor",
                split="test",
            ),
        }
        if self.has_train:
            deps["mega_train"] = ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name="megadescriptor",
                split="train",
            )
        return deps

    def output(self):
        B = int(self.shortlist_B)
        outputs = {
            "test_test": self.output_path(
                "similarity", f"priority_pairs_test_test_B{B}.pkl"
            ),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", f"priority_pairs_test_train_B{B}.pkl"
            )
        return outputs

    def run(self):
        B = int(self.shortlist_B)
        inputs = self.input()

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        priority_matcher = build_matcher("megadescriptor")
        test_fd = FeatureDataset.from_file(inputs["mega_test"].path)

        if self.has_train:
            train_fd = FeatureDataset.from_file(inputs["mega_train"].path)
            scores = priority_matcher(test_fd, train_fd)
            pairs = _get_priority_pairs(scores, B)
            with open(self.output()["test_train"].path, "wb") as f:
                pickle.dump(pairs, f)

        scores = priority_matcher(test_fd, test_fd)
        pairs = _get_priority_pairs(scores, B)
        with open(self.output()["test_test"].path, "wb") as f:
            pickle.dump(pairs, f)


class ScoreExtractorShard(BaseTask):
    """Score a subset of test queries with a single extractor.

    Images are assigned to shards via CRC32(image_id) % num_shards for
    deterministic, order-independent partitioning. Each shard saves its
    row indices and scores as .npz for reassembly downstream.
    """

    resources = {"gpu": 1}

    # Calibration sharding is fixed at 10 to decouple it from scoring shards.
    # Changing num_shards (scoring parallelism) should not invalidate the
    # cached calibration model.
    CAL_NUM_SHARDS = 10

    extractor_name = luigi.Parameter(description="Extractor name")
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    shard = luigi.IntParameter(description="Shard index (0-based)")
    num_shards = luigi.IntParameter(default=1, description="Total number of shards")

    def requires(self):
        deps = {
            "test": ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=self.extractor_name,
                split="test",
            ),
            "priority_pairs": ComputePriorityPairs(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                shortlist_B=self.shortlist_B,
            ),
        }
        if self.has_train:
            deps["train"] = ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=self.extractor_name,
                split="train",
            )
            deps["calibration"] = FitExtractorCalibration(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=self.extractor_name,
                shortlist_B=self.shortlist_B,
                num_shards=self.CAL_NUM_SHARDS,
            )
        return deps

    def output(self):
        B = int(self.shortlist_B)
        name = str(self.extractor_name)
        s = int(self.shard)
        ns = int(self.num_shards)
        outputs = {
            "test_test": self.output_path(
                "similarity", "shards", f"{name}_test_test_B{B}_s{s}of{ns}.npz"
            ),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", "shards", f"{name}_test_train_B{B}_s{s}of{ns}.npz"
            )
        return outputs

    def run(self):
        inputs = self.input()
        name = str(self.extractor_name)
        n_shards = int(self.num_shards)
        shard_idx = int(self.shard)

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        test_fd = FeatureDataset.from_file(inputs["test"].path)
        image_ids = test_fd.metadata["image_id"].values
        indices = _shard_indices(image_ids, shard_idx, n_shards)
        shard_set = set(indices.tolist())

        calibration = None
        if self.has_train:
            with open(inputs["calibration"].path, "rb") as f:
                calibration = pickle.load(f)

        pipeline = build_pipeline(name, with_extractor=False, calibration=calibration)
        if calibration is not None:
            pipeline.calibration_done = True

        # Test vs Train
        if self.has_train:
            train_fd = FeatureDataset.from_file(inputs["train"].path)
            with open(inputs["priority_pairs"]["test_train"].path, "rb") as f:
                all_pairs = pickle.load(f)
            shard_pairs = [(i, j) for i, j in all_pairs if i in shard_set]
            scores = pipeline(test_fd, train_fd, pairs=shard_pairs)
            scores = _mask_to_pairs(scores, shard_pairs)
            np.savez(
                self.output()["test_train"].path,
                indices=indices,
                scores=scores[indices],
            )

        # Test vs Test
        with open(inputs["priority_pairs"]["test_test"].path, "rb") as f:
            all_pairs = pickle.load(f)
        shard_pairs = [(i, j) for i, j in all_pairs if i in shard_set]
        scores = pipeline(test_fd, test_fd, pairs=shard_pairs)
        scores = _mask_to_pairs(scores, shard_pairs)
        np.savez(
            self.output()["test_test"].path, indices=indices, scores=scores[indices]
        )


class ComputeExtractorScores(BaseTask):
    """Assemble shard-level score matrices into per-extractor score matrices.

    CPU-only task that vstacks shard outputs. GPU work is done by
    ScoreExtractorShard tasks.
    """

    extractor_name = luigi.Parameter(description="Extractor name")
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    num_shards = luigi.IntParameter(default=1, description="Number of scoring shards")

    def requires(self):
        return {
            f"shard_{s}": ScoreExtractorShard(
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
        name = str(self.extractor_name)
        outputs = {
            "test_test": self.output_path(
                "similarity", f"{name}_test_test_B{B}_ns{ns}.npy"
            ),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", f"{name}_test_train_B{B}_ns{ns}.npy"
            )
        return outputs

    def run(self):
        inputs = self.input()
        n_shards = int(self.num_shards)

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        def _assemble(key):
            """Reassemble full matrix from sharded .npz files."""
            first = np.load(inputs["shard_0"][key].path)
            n_cols = first["scores"].shape[1]
            # n_test = total rows across all shards
            n_rows = sum(
                len(np.load(inputs[f"shard_{s}"][key].path)["indices"])
                for s in range(n_shards)
            )
            assembled = np.full((n_rows, n_cols), np.nan)
            for s in range(n_shards):
                data = np.load(inputs[f"shard_{s}"][key].path)
                assembled[data["indices"]] = data["scores"]
            return assembled

        np.save(self.output()["test_test"].path, _assemble("test_test"))
        if self.has_train:
            np.save(self.output()["test_train"].path, _assemble("test_train"))


class ComputeFusedSimilarity(BaseTask):
    """Fuse per-extractor score matrices by averaging.

    Collects all per-extractor scores and produces fused test_test (always)
    and test_train (if training data) matrices, plus metadata for downstream.
    """

    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    num_shards = luigi.IntParameter(default=1, description="Number of scoring shards")

    def requires(self):
        deps = {
            name: ComputeExtractorScores(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=name,
                shortlist_B=self.shortlist_B,
                num_shards=self.num_shards,
            )
            for name in EXTRACTOR_NAMES
        }
        # Need megadescriptor features for metadata and dense backfill
        deps["mega_test_features"] = ExtractFeatures(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            extractor_name="megadescriptor",
            split="test",
        )
        if self.has_train:
            deps["mega_train_features"] = ExtractFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name="megadescriptor",
                split="train",
            )
        return deps

    def output(self):
        B = int(self.shortlist_B)
        ns = int(self.num_shards)
        outputs = {
            "test_test": self.output_path(
                "similarity", f"fused_test_test_B{B}_ns{ns}.npy"
            ),
            "metadata": self.output_path("similarity", f"metadata_B{B}_ns{ns}.pkl"),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", f"fused_test_train_B{B}_ns{ns}.npy"
            )
        return outputs

    def run(self):
        inputs = self.input()

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        # Compute dense raw cosine similarity as backfill for non-shortlisted
        # pairs.  Raw cosine (not isotonic-calibrated) is used because the
        # calibration was fitted only on top-B shortlisted pairs — applying it
        # to the full matrix would flatten the low-similarity regime to a
        # constant, defeating the purpose of providing distance resolution.
        mega_test = FeatureDataset.from_file(inputs["mega_test_features"].path)
        cosine = build_matcher("megadescriptor")

        # Fuse test_train scores
        if self.has_train:
            mega_train = FeatureDataset.from_file(inputs["mega_train_features"].path)
            backfill_tr = cosine(mega_test, mega_train)
            all_scores = [
                np.load(inputs[name]["test_train"].path) for name in EXTRACTOR_NAMES
            ]
            np.save(
                self.output()["test_train"].path,
                _fuse_scores(all_scores, backfill=backfill_tr, calibrated=True),
            )

        # Fuse test_test scores
        backfill_tt = cosine(mega_test, mega_test)
        all_scores = [
            np.load(inputs[name]["test_test"].path) for name in EXTRACTOR_NAMES
        ]
        np.save(
            self.output()["test_test"].path,
            _fuse_scores(all_scores, backfill=backfill_tt, calibrated=self.has_train),
        )

        # Save metadata
        meta = {"test_image_ids": mega_test.metadata["image_id"].values}
        if self.has_train:
            meta["train_identities"] = mega_train.metadata["identity"].values

        with open(self.output()["metadata"].path, "wb") as f:
            pickle.dump(meta, f)
