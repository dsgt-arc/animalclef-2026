import json
import numpy as np
import typer

from wildlife_tools.inference import KnnClassifier
from wildlife_tools.similarity import SimilarityPipeline

from cow_core import (
    build_cows_metadata,
    build_local_pipeline,
    device_auto,
    make_calibrator,
    make_closed_set_splits_paper,
    top1_accuracy,
    write_json,
)

app = typer.Typer(help="Paper-faithful LOCAL baseline: local matcher score + 1-NN, optional calibration")


@app.command()
def run(
    data_root: str = typer.Option(..., "--data-root"),
    pipeline: str = typer.Option("loftr", "--pipeline"),
    mu: float = typer.Option(0.5, "--mu"),
    calibration: str = typer.Option("none", "--calibration", help="none/isotonic/logistic"),
    train_ratio: float = typer.Option(0.8, "--train-ratio"),
    cal_ratio_of_query: float = typer.Option(0.5, "--cal-ratio-of-query"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/local_paper.json", "--out-json"),
):
    meta = build_cows_metadata(data_root)
    idx = make_closed_set_splits_paper(meta, train_ratio=train_ratio, cal_ratio_of_query=cal_ratio_of_query, seed=seed)

    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_cal = meta.df.loc[idx["idx_cal"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    from wildlife_tools.data import ImageDataset
    dataset_train = ImageDataset(df_train, meta.root)
    dataset_cal = ImageDataset(df_cal, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    device = device_auto()
    pipe = build_local_pipeline(local=pipeline, mu=mu, device=device)

    cal = make_calibrator(calibration)
    if cal is not None:
        cal.fit(pipe, dataset_cal, dataset_train)
        pipe = SimilarityPipeline(pipe.features, pipe.similarity, calibration=cal)

    sim = pipe(dataset_test, dataset_train)

    classifier = KnnClassifier(k=1, database_labels=dataset_train.labels_string)
    top1_preds = classifier.predict_topk(sim, k=1)
    top1_preds = [p[0] for p in top1_preds]
    y_true = np.array(dataset_test.labels_string)

    payload = {
        "method": "local",
        "protocol": "closed-set 80/20 + 1NN (local score)",
        "pipeline": pipeline,
        "mu": mu,
        "calibration": calibration,
        "device": device,
        "train_ratio": train_ratio,
        "cal_ratio_of_query": cal_ratio_of_query,
        "seed": seed,
        "num_identities": meta.n_identities,
        "num_images_total": meta.n_images,
        "gallery_images": int(len(df_train)),
        "cal_images": int(len(df_cal)),
        "query_images": int(len(df_test)),
        "top1_acc": float(top1_accuracy(y_true, top1_preds)),
    }

    write_json(out_json, payload)
    typer.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()

