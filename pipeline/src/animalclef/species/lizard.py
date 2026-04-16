"""TexasHornedLizards override: discovery-only, no known-identity attach.

Lizards have no train set, so ``attach_components_to_known`` is a no-op and
should be skipped. This override reuses every other stage but replaces the
clustering + submission tasks with lizard-specific subclasses.
"""

from __future__ import annotations

from ..tasks.clustering import ClusterSpecies
from ..tasks.submission import BuildSpeciesSubmission


class LizardClusterSpecies(ClusterSpecies):
    """Clustering without the known-identity attachment step."""

    def run(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "LizardClusterSpecies.run() will be implemented in Phase B. "
            "Skip attach_components_to_known; write comp_attach as empty dict."
        )


class LizardBuildSubmission(BuildSpeciesSubmission):
    """Submission builder wired to the lizard-specific clustering task."""

    def requires(self):
        return LizardClusterSpecies(
            species=self.species,
            data_root=self.data_root,
            artifact_root=self.artifact_root,
            config_path=self.config_path,
        )
