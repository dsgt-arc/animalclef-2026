"""SeaTurtleID2022 override: currently a pass-through to the generic path.

Target shape (once experiment 008 lands)::

    SeaTurtleExtractGlobalFeatures
        │ requires():
        │     FBCNNDejpeg    ─► DRCTSuperres ─► (then normal ExtractGlobalFeatures loop)
        ▼
    downstream DAG unchanged

See ``users/anthony/experiments/008-sea-turtle-reid/`` for the
preprocessing pipeline. Until those tasks are ported into ``tasks/``, this
module stays a one-line pass-through.
"""

from __future__ import annotations

from ..tasks.submission import BuildSpeciesSubmission


class SeaTurtleBuildSubmission(BuildSpeciesSubmission):
    """Submission builder; defers to the generic clustering path for now."""
