"""Base Luigi task for the WildFusion pipeline."""

import luigi
from pathlib import Path
from typing import cast

# Species that have training data for gallery matching + calibration.
SPECIES_WITH_TRAIN = frozenset({"SeaTurtleID2022", "SalamanderID2025", "LynxID2025"})

ALL_SPECIES = (
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
)

EXTRACTOR_NAMES = ["megadescriptor", "superpoint", "disk", "aliked", "sift"]


class BaseTask(luigi.Task):
    """Base task with common parameters and output path helper."""

    species = luigi.Parameter(description="Species/dataset name")
    data_root = luigi.Parameter(
        description="Path to competition data root (contains metadata.csv)"
    )
    artifact_root = luigi.Parameter(
        default="artifacts", description="Artifact output directory"
    )

    @property
    def has_train(self):
        return str(self.species) in SPECIES_WITH_TRAIN

    def output_path(self, *parts):
        """Construct output path under artifact_root/species/parts..., return LocalTarget."""
        path = Path(cast(str, self.artifact_root)) / cast(str, self.species)
        for part in parts:
            path = path / part
        return luigi.LocalTarget(str(path))
