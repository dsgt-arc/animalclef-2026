"""Luigi base task, species / backbone constants.

Parameters common to every stage live here so each species' DAG can be
assembled from uniformly-parameterised tasks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, cast

import luigi


# Species whose train split has labelled identities (used for gallery matching
# and pair-model training). TexasHornedLizards is discovery-only.
SPECIES_WITH_TRAIN = frozenset({"SeaTurtleID2022", "SalamanderID2025", "LynxID2025"})

ALL_SPECIES: tuple[str, ...] = (
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
)

BACKBONE_NAMES: tuple[str, ...] = ("miewid", "megadescriptor")


class BaseTask(luigi.Task):
    """Luigi task with ``species``, ``data_root``, ``artifact_root`` params.

    Subclasses get an ``output_path(*parts)`` helper that constructs
    ``artifact_root/species/parts...`` paths under a LocalTarget.
    """

    species = luigi.Parameter(description="Species/dataset name")
    data_root = luigi.Parameter(
        description="Path to competition data root (contains metadata.csv)"
    )
    artifact_root = luigi.Parameter(
        default="artifacts", description="Artifact output directory"
    )
    config_path = luigi.Parameter(
        default="", description="Path to species_config.yaml (blank = package default)"
    )
    limit = luigi.IntParameter(
        default=0,
        description="Smoke-test sample size: keep first N rows per species/split (0 = all)",
    )

    @property
    def has_train(self) -> bool:
        return str(self.species) in SPECIES_WITH_TRAIN

    def output_path(self, *parts: str) -> luigi.LocalTarget:
        path = Path(cast(str, self.artifact_root)) / cast(str, self.species)
        for part in parts:
            path = path / part
        return luigi.LocalTarget(str(path))

    def species_cfg(self) -> Dict[str, Any]:
        """Load ``defaults`` merged with ``species.<name>`` overrides from YAML."""
        import yaml

        path = cast(str, self.config_path)
        if not path:
            return {}
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
        defaults = raw.get("defaults", {}) or {}
        overrides = (raw.get("species", {}) or {}).get(str(self.species), {}) or {}
        return {**defaults, **overrides}
