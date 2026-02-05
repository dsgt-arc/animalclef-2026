import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from ..dataset_registry import dataset_slug
from .app import app


@app.command()
def summarize(
    data_root: str = typer.Option("~/scratch/animalclef", "--data-root", "-d", help="Root directory for data storage"),
    dataset: str = typer.Option(
        "WhaleSharkID",
        "--dataset",
        help=(
            "WildlifeDatasets dataset name/alias (e.g., WhaleSharkID, GiraffeZebraID; "
            "aliases: gzgc, whaleshark)"
        ),
    ),
    pipeline: str = typer.Option("all", "--pipeline", "-p", help="Pipeline to summarize (knn/fusion/all)"),
    sort_by: str = typer.Option("accuracy", "--sort-by", "-s", help="Sort results by (accuracy/ece)"),
    fmt: str = typer.Option("table", "--format", "-f", help="Output format: table|csv"),
    output: Optional[str] = typer.Option(
        None, "--output", "-o", help="Optional path to write the summarized table (CSV if --format=csv)"
    ),
):
    """Summarize results from JSON files as a pandas table."""
    processed_path = Path(data_root).expanduser() / "processed" / dataset_slug(dataset)

    results = []

    if pipeline in ["knn", "all"]:
        knn_results_dir = processed_path / "results_knn"
        if knn_results_dir.exists():
            for json_file in knn_results_dir.glob("*.json"):
                if json_file.name.endswith("_timing.json"):
                    continue
                with open(json_file) as f:
                    result = json.load(f)
                    result["pipeline"] = "knn"
                    result["file"] = json_file.name
                    results.append(result)

    if pipeline in ["fusion", "all"]:
        fusion_results_dir = processed_path / "results_wildfusion"
        if fusion_results_dir.exists():
            for json_file in fusion_results_dir.glob("*.json"):
                if json_file.name.endswith("_timing.json"):
                    continue
                with open(json_file) as f:
                    result = json.load(f)
                    result["pipeline"] = "wildfusion"
                    result["file"] = json_file.name
                    results.append(result)

    if not results:
        typer.secho("No results found!", fg=typer.colors.RED)
        return

    df = pd.DataFrame(results)
    if df.empty:
        typer.secho("No results found!", fg=typer.colors.RED)
        return

    df["model"] = df.apply(
        lambda r: r.get("extractor") if r.get("pipeline") == "knn" else r.get("priority_extractor"),
        axis=1,
    )
    df["sim"] = df.apply(lambda r: r.get("similarity") if r.get("pipeline") == "knn" else "-", axis=1)
    df["calibrated"] = df.apply(
        lambda r: ",".join(r.get("calibrated_extractors", [])) if r.get("pipeline") == "wildfusion" else "-",
        axis=1,
    )

    for col in ["accuracy", "ece", "k", "B"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    ascending = False if sort_by == "accuracy" else True
    if sort_by in df.columns:
        df = df.sort_values(by=sort_by, ascending=ascending, kind="mergesort")

    cols = ["dataset", "pipeline", "model", "sim", "calibrated", "calibration", "k", "B", "accuracy", "ece", "file"]
    cols = [c for c in cols if c in df.columns]
    view = df[cols].copy()

    if "accuracy" in view.columns:
        view["accuracy"] = (view["accuracy"].astype(float) * 100).astype(str)
    if "ece" in view.columns:
        view["ece"] = (view["ece"].astype(float) * 100).astype(str)

    if fmt == "csv":
        if output is None:
            typer.echo(view.to_csv(index=False))
        else:
            out_path = Path(output).expanduser()
            out_path.parent.mkdir(parents=True, exist_ok=True)
            view.to_csv(out_path, index=False)
            typer.secho(f"Wrote CSV to {out_path}", fg=typer.colors.GREEN)
    else:
        typer.secho(f"\n{'=' * 80}", fg=typer.colors.CYAN)
        typer.secho(f"Results Summary ({len(view)} experiments)", fg=typer.colors.CYAN, bold=True)
        typer.secho(f"{'=' * 80}\n", fg=typer.colors.CYAN)
        typer.echo(view.to_string(index=False))
