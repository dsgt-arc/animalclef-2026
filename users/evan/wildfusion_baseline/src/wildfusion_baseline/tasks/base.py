import pickle
from pathlib import Path
from typing import Any, cast

import luigi
import numpy as np
from wildlife_datasets import splits

from ..dataset_registry import dataset_slug, resolve_dataset_class


class BaseTask(luigi.Task):
    """Base task with configurable raw and processed data paths."""

    data_root = luigi.Parameter(default="~/scratch/animalclef")
    dataset = luigi.Parameter(default="WhaleSharkID")

    @property
    def raw_path(self) -> str:
        return str(Path(cast(str, self.data_root)).expanduser())

    @property
    def dataset_dir(self) -> Path:
        return Path(self.raw_path) / dataset_slug(cast(str, self.dataset))

    @property
    def processed_path(self) -> str:
        return str(Path(self.raw_path) / "processed" / dataset_slug(cast(str, self.dataset)))

    def output_path(self, subfolder, *filenames):
        output_dir = Path(self.processed_path) / subfolder
        output_dir.mkdir(parents=True, exist_ok=True)
        return luigi.LocalTarget(output_dir / Path(*filenames))


class DownloadData(BaseTask):
    """Downloads a selected WildlifeDatasets dataset and saves the metadata object."""

    def run(self):
        data_dir = self.dataset_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        marker = data_dir / "already_downloaded"

        dataset_cls = resolve_dataset_class(str(self.dataset))

        # Only download if not already present
        if not marker.exists():
            dataset_cls.get_data(root=str(data_dir))
            marker.write_text("ok\n")

        metadata = dataset_cls(root=str(data_dir))

        with open(self.output().path, "wb") as f:
            pickle.dump(metadata, f)

    def output(self):  # type: ignore[override]
        return self.output_path("metadata", f"{dataset_slug(str(self.dataset))}.pkl")


class SplitData(BaseTask):
    """
    Paper-aligned split protocol:
    1) Closed-set train/test with ratio ~0.8/0.2 (identities appear in both).
    2) Split the held-out test set into val/test with ratio 0.5/0.5.
    """

    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    seed = luigi.IntParameter(default=0)

    def requires(self):  # type: ignore[override]
        return DownloadData(data_root=self.data_root, dataset=self.dataset)

    def run(self):
        np.random.seed(int(cast(int, self.seed)))

        input_target = cast(Any, self.input())
        with open(input_target.path, "rb") as f:
            metadata = pickle.load(f)
        df = metadata.df

        train_ratio = float(cast(float, self.train_ratio))
        val_ratio_of_test = float(cast(float, self.val_ratio_of_test))

        # Split 1: closed-set train vs. test
        splitter1 = splits.ClosedSetSplit(ratio_train=train_ratio)
        idx_train, idx_test_full = splitter1.split(df)[0]

        # Split 2: test -> val / test
        df_test_full = df.loc[idx_test_full]
        splitter2 = splits.ClosedSetSplit(ratio_train=val_ratio_of_test)
        idx_val, idx_test = splitter2.split(df_test_full)[0]

        splits_data = {"idx_train": idx_train, "idx_val": idx_val, "idx_test": idx_test}

        with open(self.output().path, "wb") as f:
            pickle.dump(splits_data, f)

    def output(self) -> Any:  # type: ignore[override]
        return self.output_path(
            "splits",
            f"closed_train{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.seed}.pkl",
        )
