import json
import numpy as np
import typer

from wildlife_tools.inference import KnnClassifier

from cow_core import (
    build_cows_metadata,
    build_global_pipeline,
    device_auto,
    make_closed_set_splits_paper,
    top1_accuracy,
    write_json,
)

app = typer.Typer(help="Paper-faithful GLOBAL baseline: embeddings + cosine + 1-NN")


@app.command()
def run(
    data_root: str = typer.Option(..., "--data-root"),
    extractor: str = typer.Option("clip-vit-b-32", "--extractor"),
    train_ratio: float = typer.Option(0.8, "--train-ratio"),
    seed: int = typer.Option(0, "--seed"),
    out_json: str = typer.Option("outputs/global_paper.json", "--out-json"),
):
    meta = build_cows_metadata(data_root)
    idx = make_closed_set_splits_paper(meta, train_ratio=train_ratio, cal_ratio_of_query=0.5, seed=seed)

    df_train = meta.df.loc[idx["idx_train"]].reset_index(drop=True)
    df_test = meta.df.loc[idx["idx_test"]].reset_index(drop=True)

    from wildlife_tools.data import ImageDataset
    dataset_train = ImageDataset(df_train, meta.root)
    dataset_test = ImageDataset(df_test, meta.root)

    device = device_auto()
    pipe = build_global_pipeline(extractor=extractor, device=device)

    sim = pipe(dataset_test, dataset_train)

    # Paper baseline is 1-NN (CMC-1 / top-1)
    classifier = KnnClassifier(k=1, database_labels=dataset_train.labels_string)
    top1_preds = classifier.predict_topk(sim, k=1)
    # predict_topk returns list[list[str]] in many versions; convert to flat list
    top1_preds = [p[0] for p in top1_preds]
    y_true = np.array(dataset_test.labels_string)

    payload = {
        "method": "global",
        "protocol": "closed-set 80/20 + 1NN cosine",
        "extractor": extractor,
        "device": device,
        "train_ratio": train_ratio,
        "seed": seed,
        "num_identities": meta.n_identities,
        "num_images_total": meta.n_images,
        "gallery_images": int(len(df_train)),
        "query_images": int(len(df_test)),
        "top1_acc": float(top1_accuracy(y_true, top1_preds)),
    }

    write_json(out_json, payload)
    typer.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()

