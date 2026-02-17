"""Similarity computation tasks: priority pairs, per-extractor scores, fusion."""

import pickle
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


def _fuse_scores(all_scores):
    """Average score matrices, replacing NaN (unscored pairs) with -inf."""
    fused = np.mean(all_scores, axis=0)
    return np.where(np.isnan(fused), -np.inf, fused)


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


class ComputeExtractorScores(BaseTask):
    """Score priority pairs with a single extractor's calibrated pipeline.

    Produces per-extractor score matrices for test_test (always) and
    test_train (if training data exists). These are fused downstream.
    """

    resources = {"gpu": 1}

    extractor_name = luigi.Parameter(description="Extractor name")
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")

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
            )
        return deps

    def output(self):
        B = int(self.shortlist_B)
        name = str(self.extractor_name)
        outputs = {
            "test_test": self.output_path("similarity", f"{name}_test_test_B{B}.npy"),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", f"{name}_test_train_B{B}.npy"
            )
        return outputs

    def run(self):
        inputs = self.input()
        name = str(self.extractor_name)

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        test_fd = FeatureDataset.from_file(inputs["test"].path)

        calibration = None
        if self.has_train:
            with open(inputs["calibration"].path, "rb") as f:
                calibration = pickle.load(f)

        pipeline = build_pipeline(name, with_extractor=False, calibration=calibration)

        # Test vs Train
        if self.has_train:
            train_fd = FeatureDataset.from_file(inputs["train"].path)
            with open(inputs["priority_pairs"]["test_train"].path, "rb") as f:
                pairs = pickle.load(f)
            scores = pipeline(test_fd, train_fd, pairs=pairs)
            np.save(self.output()["test_train"].path, scores)

        # Test vs Test
        with open(inputs["priority_pairs"]["test_test"].path, "rb") as f:
            pairs = pickle.load(f)
        scores = pipeline(test_fd, test_fd, pairs=pairs)
        np.save(self.output()["test_test"].path, scores)


class ComputeFusedSimilarity(BaseTask):
    """Fuse per-extractor score matrices by averaging.

    Collects all per-extractor scores and produces fused test_test (always)
    and test_train (if training data) matrices, plus metadata for downstream.
    """

    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")

    def requires(self):
        deps = {
            name: ComputeExtractorScores(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                extractor_name=name,
                shortlist_B=self.shortlist_B,
            )
            for name in EXTRACTOR_NAMES
        }
        # Need megadescriptor features for metadata (image_ids, identities)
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
        outputs = {
            "test_test": self.output_path("similarity", f"fused_test_test_B{B}.npy"),
            "metadata": self.output_path("similarity", f"metadata_B{B}.pkl"),
        }
        if self.has_train:
            outputs["test_train"] = self.output_path(
                "similarity", f"fused_test_train_B{B}.npy"
            )
        return outputs

    def run(self):
        inputs = self.input()

        out_dir = Path(self.output()["test_test"].path).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        # Fuse test_train scores
        if self.has_train:
            all_scores = [
                np.load(inputs[name]["test_train"].path) for name in EXTRACTOR_NAMES
            ]
            np.save(self.output()["test_train"].path, _fuse_scores(all_scores))

        # Fuse test_test scores
        all_scores = [
            np.load(inputs[name]["test_test"].path) for name in EXTRACTOR_NAMES
        ]
        np.save(self.output()["test_test"].path, _fuse_scores(all_scores))

        # Save metadata
        mega_test = FeatureDataset.from_file(inputs["mega_test_features"].path)
        meta = {"test_image_ids": mega_test.metadata["image_id"].values}
        if self.has_train:
            mega_train = FeatureDataset.from_file(inputs["mega_train_features"].path)
            meta["train_identities"] = mega_train.metadata["identity"].values

        with open(self.output()["metadata"].path, "wb") as f:
            pickle.dump(meta, f)
