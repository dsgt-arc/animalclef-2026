"""Per-species task factory.

Each species can override the terminal Luigi task (usually
``BuildSpeciesSubmission``) or any of its dependencies. The factory
``get_species_task`` centralises the dispatch so ``cli.py`` stays
species-agnostic.
"""

from __future__ import annotations

from typing import Any, Dict

import luigi


def get_species_task(
    species: str,
    data_root: str,
    artifact_root: str,
    config_path: str,
    cfg: Dict[str, Any],
    limit: int = 0,
) -> luigi.Task:
    """Return the terminal Luigi task for a species run.

    Defaults to ``BuildSpeciesSubmission`` (generic). Species-specific
    subclassing lives in ``species/<name>.py``; register here.
    """
    from ..tasks.submission import BuildSpeciesSubmission

    # Hook point — species subclasses replace the default via entry in this map.
    if species == "TexasHornedLizards":
        from .lizard import LizardBuildSubmission

        return LizardBuildSubmission(
            species=species,
            data_root=data_root,
            artifact_root=artifact_root,
            config_path=config_path,
            limit=limit,
        )
    if species == "SeaTurtleID2022":
        from .sea_turtle import SeaTurtleBuildSubmission

        return SeaTurtleBuildSubmission(
            species=species,
            data_root=data_root,
            artifact_root=artifact_root,
            config_path=config_path,
            limit=limit,
        )

    return BuildSpeciesSubmission(
        species=species,
        data_root=data_root,
        artifact_root=artifact_root,
        config_path=config_path,
        limit=limit,
    )
