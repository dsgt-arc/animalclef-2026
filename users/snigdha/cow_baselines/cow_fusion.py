import json
import numpy as np
import typer

from wildlife_tools.inference import KnnClassifier

from cow_core import (
    build_cows_metadata,
    build_wildfusion,
    device_auto,
    make_closed_set_splits_paper,
    top1_accuracy,
    write_json,
)

app = typer.Typer(help="Paper-faithful FUSION baseline: WildFusion calibrated fusion + shortlist budget B")


@app.command()
def run(
    data_root: str = typer.Option(..., "--data-root"),
    priority_global: str = typer.Option("clip-vit-b-32", "--priority-global"),
    locals: str = typer.Option("loftr,superpoint-lightglue", "--locals"),
    calibration: str = typer.Option("isotonic", "--calibration", help="none/isotonic/logistic"),
    mu: float = typer.Option(0.5, "--mu"),
    budget_B: int = typer.Option(300, "--budget"),
    train_ratio: float = typer.Option(0.8, "--train-ratio"),
    cal_ratio_of_query: float = typer.Option(0.5, "--cal-ratio-of-query"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/fusion_paper.json", "--out-json"),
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
    wf = build_wildfusion(
        priority_global=priority_global,
        locals_csv=locals,
        mu=mu,
        calibration=calibration,
        device=device,
    )

    # Fit calibration on calibration split (WildFusion)
    if calibration.lower().strip() != "none":
        wf.fit_calibration(dataset_cal, dataset_train)

    # shortlist budget B per query
    sim = wf(dataset_test, dataset_train, B=budget_B)

    classifier = KnnClassifier(k=1, database_labels=dataset_train.labels_string)
    top1_preds = classifier.predict_topk(sim, k=1)
    top1_preds = [p[0] for p in top1_preds]
    y_true = np.array(dataset_test.labels_string)

    payload = {
        "method": "fusion",
        "protocol": "WildFusion calibrated fusion + shortlist budget B",
        "priority_global": priority_global,
        "locals": [x.strip() for x in locals.split(",") if x.strip()],
        "mu": mu,
        "calibration": calibration,
        "budget_B": budget_B,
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
