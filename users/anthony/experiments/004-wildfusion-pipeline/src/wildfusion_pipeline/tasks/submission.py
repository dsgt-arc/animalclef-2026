"""Merge per-species submission CSVs into final submission."""

import luigi
import pandas as pd
from pathlib import Path

from .base import ALL_SPECIES
from .cluster import GalleryMatchAndCluster


class MergeSubmission(luigi.Task):
    """Concatenate per-species submission CSVs into a single submission.csv."""

    data_root = luigi.Parameter(
        description="Path to competition data root (contains metadata.csv)"
    )
    artifact_root = luigi.Parameter(
        default="artifacts", description="Artifact output directory"
    )
    threshold = luigi.FloatParameter(
        default=0.5, description="Gallery matching threshold"
    )
    min_cluster_size = luigi.IntParameter(
        default=2, description="HDBSCAN min cluster size"
    )
    shortlist_B = luigi.IntParameter(default=20, description="Top-B shortlist size")
    num_shards = luigi.IntParameter(default=1, description="Number of scoring shards")
    species_list = luigi.ListParameter(
        default=ALL_SPECIES,
        description="Species to include in the merged submission",
    )

    def requires(self):
        return {
            sp: GalleryMatchAndCluster(
                species=sp,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                threshold=self.threshold,
                min_cluster_size=self.min_cluster_size,
                shortlist_B=self.shortlist_B,
                num_shards=self.num_shards,
            )
            for sp in self.species_list
        }

    def output(self):
        return luigi.LocalTarget(str(Path(str(self.artifact_root)) / "submission.csv"))

    def run(self):
        dfs = []
        for sp in self.species_list:
            df = pd.read_csv(self.input()[sp].path)
            dfs.append(df)

        merged = pd.concat(dfs, ignore_index=True)
        if not merged["image_id"].is_unique:
            raise ValueError("Duplicate image_ids across species!")

        Path(self.output().path).parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(self.output().path, index=False)
