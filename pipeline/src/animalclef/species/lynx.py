"""LynxID2025 override: currently a pass-through to the generic path.

Target shape (once experiment 002 or 003 lands)::

    LynxExtractGlobalFeatures
        │ requires():
        │     FaunaMeshFit ─► TextureStitch ─► (then normal ExtractGlobalFeatures loop)
        ▼
    downstream DAG unchanged

See ``users/anthony/experiments/002-lynx-texture-stitching/`` and
``003-gaussian-texture-fusion/``. Until those tasks are ported, this
module stays a one-line pass-through.
"""

from __future__ import annotations

from ..tasks.submission import BuildSpeciesSubmission


class LynxBuildSubmission(BuildSpeciesSubmission):
    """Submission builder; defers to the generic clustering path for now."""
