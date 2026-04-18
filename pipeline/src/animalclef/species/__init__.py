"""Per-species overrides.

Most species use the generic DAG end-to-end and this subpackage's modules
are thin placeholders. Each module exposes a ``<Species>BuildSubmission``
subclass that the ``cli.py`` dispatches through
:func:`animalclef.species.base.get_species_task`.

::

    cli.species("LynxID2025")
            │
            ▼
    get_species_task("LynxID2025", ...)   ── species/base.py registry ──┐
                                                                         │
                                                                         ▼
                                          LynxBuildSubmission  →  BuildSpeciesSubmission
                                          (or species-specific override chain)

Override patterns
-----------------
- **Add preprocessing** (see ``sea_turtle.py`` TODO): subclass
  ``features.ExtractGlobalFeatures`` and prepend your preprocessing task
  to ``requires()``; then subclass ``BuildSpeciesSubmission`` to wire the
  custom feature task all the way through.
- **Skip attach-to-known** (see ``lizard.py``): subclass
  ``clustering.ClusterSpecies`` with a ``run()`` that ignores ``pair_tg``
  and writes an empty ``comp_attach.json``; then subclass
  ``BuildSpeciesSubmission`` to point at the new clustering task.

In every case: remember to forward **every** ``BaseTask`` parameter
(``species``, ``data_root``, ``artifact_root``, ``config_path``,
``limit``) when you construct a dependency inside ``requires()`` — missing
``limit`` is the bug that turned a 20-image smoke run into a full-dataset
30-minute timeout.
"""
