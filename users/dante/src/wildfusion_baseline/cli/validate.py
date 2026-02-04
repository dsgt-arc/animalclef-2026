import typer

from .app import app
from ..config import GLOBAL_EXTRACTORS, GLOBAL_SIMILARITIES, LOCAL_EXTRACTORS, LOCAL_SIMILARITIES
from ..token_pooling import TOKEN_REDUCE_OPTIONS, TOKEN_SOURCE_OPTIONS, validate_token_pooling_for_extractors
from ..utils import classify_extractor_similarity

@app.command()
def validate(
    extractor: str = typer.Argument(..., help="Feature extractor name"),
    similarity: str = typer.Argument(..., help="Similarity metric"),
    token_source: str = typer.Option(
        "auto",
        "--token-source",
        help=f"Token source ({', '.join(TOKEN_SOURCE_OPTIONS)})",
    ),
):
    """Validate extractor and similarity compatibility."""
    is_global_extractor, is_local_extractor, is_global_similarity, is_local_similarity = (
        classify_extractor_similarity(extractor, similarity)
    )

    if not (is_global_extractor or is_local_extractor):
        valid_extractors = ", ".join(GLOBAL_EXTRACTORS + LOCAL_EXTRACTORS)
        typer.secho(f"[X] INVALID: unknown extractor {extractor}", fg=typer.colors.RED)
        typer.secho(f"Known extractors: {valid_extractors}", fg=typer.colors.RED)
        raise typer.Exit(1)

    if not (is_global_similarity or is_local_similarity):
        valid_similarities = ", ".join(GLOBAL_SIMILARITIES + LOCAL_SIMILARITIES)
        typer.secho(f"[X] INVALID: unknown similarity {similarity}", fg=typer.colors.RED)
        typer.secho(f"Known similarities: {valid_similarities}", fg=typer.colors.RED)
        raise typer.Exit(1)

    if is_global_extractor and is_local_similarity:
        typer.secho(f"[X] INVALID: {extractor} (global) cannot use {similarity} (local)", fg=typer.colors.RED)
        raise typer.Exit(1)

    if is_local_extractor and is_global_similarity:
        typer.secho(f"[X] INVALID: {extractor} (local) cannot use {similarity} (global)", fg=typer.colors.RED)
        raise typer.Exit(1)

    try:
        validate_token_pooling_for_extractors([extractor], token_source, token_reduce)
    except ValueError as exc:
        typer.secho(f"[X] INVALID: {exc}", fg=typer.colors.RED)
        raise typer.Exit(1)

    typer.secho(f"[O] VALID: {extractor} + {similarity}", fg=typer.colors.GREEN)