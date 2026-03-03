"""Base luigi task for WildFusion playground"""

import luigi
from pathlib import Path

# Species with training data for gallery matching + calibration
SPECIES_WITH_TRAIN = frozenset({"SeaTurtleID2022", "SalamanderID2025", "LynxID2025"})

ALL_SPECIES = (
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
)

EXTRACTOR_NAMES = ["megadescriptor", "superpoint", "disk", "aliked", "sift"]

class BaseTask(luigi.Task):
    """Base task with common parameters and output path helper"""
    species = luigi.Parameter(description="Species/dataset name")
    data_root = luigi.Parameter(
        description="Path to competition data root (contains metadata.csv)"
    )
    artifact_root = luigi.Parameter(
        default="artifacts", description="Artifact output directory"
    )

    @property
    def has_train(self) -> bool:
        """Check if current species has available training data"""
        return str(self.species) in SPECIES_WITH_TRAIN
    
    def output_path(self, *parts):
        """Construct output path under artifact_root/species/parts..., return LocalTarget"""
        path = Path(self.artifact_root) / self.species / Path(*parts)
        # auto-create directory if non-existant
        path.parent.mkdir(parents=True, exist_ok=True)
        return luigi.LocalTarget(str(path))