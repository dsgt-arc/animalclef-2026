"""CLI for sea turtle re-identification."""

from __future__ import annotations

import typer

app = typer.Typer(help="Sea turtle re-identification for AnimalCLEF 2026")


@app.command("hello")
def hello():
    """Smoke test."""
    typer.echo("turtle-reid is installed")


def main():
    app()
