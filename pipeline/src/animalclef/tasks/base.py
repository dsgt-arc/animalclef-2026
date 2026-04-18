"""Luigi base task + species / backbone constants.

Every task in ``tasks/*.py`` inherits :class:`BaseTask`, which declares the
five parameters the full DAG is keyed on:

::

    ┌───────────────────────────────────────────────────────────┐
    │ BaseTask parameters (propagate end-to-end through requires)│
    ├───────────────────────────────────────────────────────────┤
    │ species        str   one of ALL_SPECIES                    │
    │ data_root      str   competition data root                 │
    │ artifact_root  str   where LocalTargets land               │
    │ config_path    str   species_config.yaml (may be "")       │
    │ limit          int   smoke N-row cap (0 = all rows)        │
    └───────────────────────────────────────────────────────────┘

If you add a subclass that constructs another ``BaseTask`` in ``requires()``,
forward **all five** parameters — forgetting ``limit`` is the bug that
turned the 20-sample smoke run into a full-dataset 30-minute timeout (see
``species/lizard.py`` history).

Output convention
-----------------
``self.output_path("stage", "file.ext")`` →
``{artifact_root}/{species}/stage/file.ext``.

Config lookup
-------------
``self.species_cfg()`` loads ``species_config.yaml`` and merges
``defaults`` with ``species.<name>`` overrides. Empty ``config_path`` is
a valid signal for "use Luigi parameter defaults only".
"""

from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterator, cast

import luigi
import yaml


@contextmanager
def atomic_write_path(final_path: str) -> Iterator[str]:
    """Yield a sibling temp path that is renamed to ``final_path`` on success.

    Luigi targets handle task-level completion, but tasks that write multiple
    output files need per-file atomicity: if a crash occurs mid-run, each
    individual file is either fully written or absent.

    Guarantees: if the body raises, the temp file is removed and
    ``final_path`` is untouched; if the body completes, the rename is
    atomic (``os.replace`` on POSIX). The parent directory is created.
    """
    final_path = os.fspath(final_path)
    parent = os.path.dirname(final_path) or "."
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(
        parent, f".{os.path.basename(final_path)}.{uuid.uuid4().hex}.tmp"
    )
    try:
        yield tmp_path
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    else:
        os.replace(tmp_path, final_path)


@lru_cache(maxsize=None)
def _load_yaml_cached(path: str) -> Dict[str, Any]:
    """Cached YAML load keyed on absolute path.

    Every task in the DAG reads the same config; cache avoids redundant I/O.
    """
    with open(path) as f:
        return yaml.safe_load(f) or {}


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
        path = cast(str, self.config_path)
        if not path:
            return {}
        raw = _load_yaml_cached(os.path.abspath(path))
        defaults = raw.get("defaults", {}) or {}
        overrides = (raw.get("species", {}) or {}).get(str(self.species), {}) or {}
        return {**defaults, **overrides}
