import typer
from .app import app

@app.command()
def knn(
    data_root: str = typer.Option("...", "--data-root", help="Root directory of dataset"),
    dataset: str = typer.Option(
        "...", 
        "--dataset", 
        help=(
            "WildlifeDatasets dataset name/alias (i.e. WhaleSharkID, GiraffeZebraID; "
            "aliases: whaleshark, gzgc)"
        ),
    ),
    use_bbox: bool = typer.Option(
        False,
        "--use-bbox",
        help="Use COCO bounding boxes for dataset images instead of full images",
    ),
    extractor: str = typer.Option("megadescriptor-l-384", "--extractor", "-e", help="Feature extractpr name"),
    similarity: str = typer.Option("cosine", "--similarity", "-s", help="Similarity metric"),
    calibration: str = typer.Option("isotonic", "--calibration", "-c", help="Calibration method (isotonic/logistic/none)"),
    k: int = typer.Option(1, "--k", "-k", help="Number of nearest neighbors for classification"),
    mu: float = typer.Option(0.5, "--mu", help="Local matcher confidence threshold (μ)"),
    train_ratio: float = typer.Option(0.8, "--train-ratio", "--train", help="Closed-set training ratio"),
    val_test_ratio: float = typer.Option(0.5, "--val-test-ratio", "--val-test", help="Validation/test split ratio for closed-set evaluation"),
    split_seed: int = typer.Option(0, "--seed", help="Random seed for dataset splitting"),
    max_identities: int = typer.Option(None, "--max-identities", help="Limit to n most common identities (faster training)"),
    max_images: int = typer.Option(None, "--max-images", help="Limit to n images per identity (reduces dataset size)")
    num_workers: int = typer.Option(32, "--num_workers", help="Number of data loading workers")
    
):
    """Run k-NN classification pipeline"""