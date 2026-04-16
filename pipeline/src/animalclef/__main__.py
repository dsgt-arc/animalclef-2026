"""Entry point for ``python -m animalclef`` and the ``animalclef`` console script.

Kept as a one-liner that defers to :func:`animalclef.cli.main`. If you are
adding a new subcommand, register it on the Typer app in ``cli.py`` — nothing
needs to change here.
"""

from .cli import main


if __name__ == "__main__":
    main()
