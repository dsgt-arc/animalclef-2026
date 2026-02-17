"""Feature extraction task."""

import luigi
import pandas as pd
from pathlib import Path
from wildlife_tools.data import WildlifeDataset

from .base import BaseTask
from .builders import build_extractor


class ExtractFeatures(BaseTask):
    """Extract features for one species/extractor/split combination.

    Saves a FeatureDataset via .save() (pickle with features + metadata).
    """

    resources = {"gpu": 1}

    extractor_name = luigi.Parameter(description="Extractor name (e.g. megadescriptor)")
    split = luigi.Parameter(description="Data split: train or test")

    def output(self):
        return self.output_path("features", f"{self.extractor_name}_{self.split}.pkl")

    def run(self):
        metadata = pd.read_csv(Path(str(self.data_root)) / "metadata.csv")
        sp_meta = metadata[metadata["dataset"] == str(self.species)]
        split_df = sp_meta[sp_meta["split"] == str(self.split)].copy()

        if split_df.empty:
            raise ValueError(f"No {self.split} data for {self.species} in metadata.csv")

        load_label = str(self.split) == "train"
        ds = WildlifeDataset(split_df, str(self.data_root), load_label=load_label)

        extractor, transform = build_extractor(str(self.extractor_name))
        ds.transform = transform
        feature_dataset = extractor(ds)

        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        feature_dataset.save(self.output().path)
