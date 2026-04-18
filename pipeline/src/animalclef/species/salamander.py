"""SalamanderID2025 override: currently a pass-through to the generic path.

Placeholder for future salamander-specific preprocessing or matching
overrides. Follow the pattern from ``species/lizard.py`` (override a leaf
task by subclassing it and wiring it into ``requires()``) or
``species/sea_turtle.py`` (prepend preprocessing to ``ExtractGlobalFeatures``)
when species-specific logic is needed.
"""

from __future__ import annotations

from ..tasks.submission import BuildSpeciesSubmission


class SalamanderBuildSubmission(BuildSpeciesSubmission):
    """Submission builder; defers to the generic clustering path for now."""
