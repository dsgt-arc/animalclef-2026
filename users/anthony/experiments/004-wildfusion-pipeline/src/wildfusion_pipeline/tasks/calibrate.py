"""Per-extractor calibration fitting task."""

import luigi
import pickle
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset
from wildlife_tools.similarity.calibration import IsotonicCalibration

from .base import BaseTask
from .extract import ExtractFeatures
from .builders import build_pipeline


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


class FitExtractorCalibration(BaseTask):
    """Fit isotonic calibration for a single extractor using train data.

    Splits train data 80/20 by identity (seed=42) into cal/val subsets,
    fits calibration, and pickles the fitted calibration object.

    Only valid for species with training data (SPECIES_WITH_TRAIN).
    """

    extractor_name = luigi.Parameter(description="Extractor name")

    def requires(self):
        return ExtractFeatures(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            extractor_name=self.extractor_name,
            split="train",
        )

    def output(self):
        return self.output_path("calibration", f"{self.extractor_name}.pkl")

    def run(self):
        if not self.has_train:
            raise ValueError(
                f"FitExtractorCalibration: {self.species} has no training data"
            )

        train_fd = FeatureDataset.from_file(self.input().path)

        identities = train_fd.metadata["identity"].unique()
        rng = np.random.default_rng(42)
        rng.shuffle(identities)
        split_idx = int(0.8 * len(identities))
        cal_ids = set(identities[:split_idx])

        cal_mask = train_fd.metadata["identity"].isin(cal_ids).values
        val_mask = ~cal_mask

        cal_fd = _slice_feature_dataset(train_fd, cal_mask)
        val_fd = _slice_feature_dataset(train_fd, val_mask)

        pipeline = build_pipeline(
            str(self.extractor_name),
            with_extractor=False,
            calibration=IsotonicCalibration(),
        )
        pipeline.fit_calibration(val_fd, cal_fd)

        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.output().path, "wb") as f:
            pickle.dump(pipeline.calibration, f)
