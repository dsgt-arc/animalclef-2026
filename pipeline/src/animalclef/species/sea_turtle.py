"""SeaTurtleID2022 override: prepend dejpeg + super-resolution preprocessing.

See Experiment 008 (`users/anthony/experiments/008-sea-turtle-reid/`) for the
FBCNN -> DRCT pipeline this override is designed to wire in. Phase B will
subclass ``ExtractGlobalFeatures`` here.
"""

from __future__ import annotations

from ..tasks.features import ExtractGlobalFeatures
from ..tasks.submission import BuildSpeciesSubmission


class SeaTurtleExtractGlobalFeatures(ExtractGlobalFeatures):
    """ExtractGlobalFeatures with FBCNN dejpeg + DRCT SR preprocessing in ``requires()``."""

    def requires(self):  # pragma: no cover - Phase B
        raise NotImplementedError(
            "SeaTurtleExtractGlobalFeatures.requires() will be implemented in Phase B. "
            "It should emit a FBCNN dejpeg -> DRCT SR preprocessing chain. "
            "See users/anthony/experiments/008-sea-turtle-reid/ for the pipeline."
        )


class SeaTurtleBuildSubmission(BuildSpeciesSubmission):
    """Submission builder; currently defers to the generic clustering path.

    Phase B will override ``requires()`` to pull from a SeaTurtle-specific
    ``ClusterSpecies`` that uses ``SeaTurtleExtractGlobalFeatures``.
    """
