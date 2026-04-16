"""SeaTurtleID2022 override: currently a pass-through to the generic path.

Experiment 008 (`users/anthony/experiments/008-sea-turtle-reid/`) is building a
FBCNN dejpeg -> DRCT super-resolution preprocessing chain. When that lands,
``SeaTurtleExtractGlobalFeatures`` will subclass ``ExtractGlobalFeatures`` and
prepend the preprocessing tasks to ``requires()``.
"""

from __future__ import annotations

from ..tasks.submission import BuildSpeciesSubmission


class SeaTurtleBuildSubmission(BuildSpeciesSubmission):
    """Submission builder; defers to the generic clustering path for now."""
