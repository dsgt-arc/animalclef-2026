"""Per-species task factory.

Single registry mapping species name → terminal Luigi task. Keeps
``cli.py`` species-agnostic and makes it easy to see every override in
one place.

::

    get_species_task(species, ...)
                │
                ▼
    registry (below):
        "TexasHornedLizards"  → LizardBuildSubmission     (lizard.py)
        "LynxID2025"          → LynxBuildSubmission       (lynx.py)
        "SalamanderID2025"    → SalamanderBuildSubmission (salamander.py)
        "SeaTurtleID2022"     → SeaTurtleBuildSubmission  (sea_turtle.py)
        default               → BuildSpeciesSubmission    (tasks/submission.py)

Adding a species
----------------
1. Create ``species/<name>.py`` with a ``<Name>BuildSubmission`` subclass
   of ``BuildSpeciesSubmission``.
2. Register the class in the registry below.
3. Add any per-species overrides (preprocessing, custom clustering, etc.)
   as subclasses of the relevant task and wire them in via ``requires()``.
"""

from __future__ import annotations

from typing import Any, Dict

import luigi

from ..tasks.submission import BuildSpeciesSubmission
from .lizard import LizardBuildSubmission
from .lynx import LynxBuildSubmission
from .salamander import SalamanderBuildSubmission
from .sea_turtle import SeaTurtleBuildSubmission


SPECIES_REGISTRY: Dict[str, type[BuildSpeciesSubmission]] = {
    "TexasHornedLizards": LizardBuildSubmission,
    "LynxID2025": LynxBuildSubmission,
    "SalamanderID2025": SalamanderBuildSubmission,
    "SeaTurtleID2022": SeaTurtleBuildSubmission,
}


def get_species_task(
    species: str,
    data_root: str,
    artifact_root: str,
    config_path: str,
    cfg: Dict[str, Any],
    limit: int = 0,
) -> luigi.Task:
    """Return the terminal Luigi task for a species run.

    Each species has its own module under ``species/``; most are
    pass-through stubs that will grow species-specific overrides later.
    """
    task_cls = SPECIES_REGISTRY.get(species, BuildSpeciesSubmission)
    return task_cls(
        species=species,
        data_root=data_root,
        artifact_root=artifact_root,
        config_path=config_path,
        limit=limit,
    )
