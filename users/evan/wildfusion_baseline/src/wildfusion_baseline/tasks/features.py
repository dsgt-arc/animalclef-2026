import pickle
import time

import luigi

from ..dataset_registry import canonical_dataset_name, dataset_slug
from ..extractors import build_extractor_and_transform
from ..image_dataset import (
    build_image_dataset,
    mask_suffix_for_output,
    resolve_mask_cache_dir,
    resolve_mask_settings,
    should_use_bbox,
)
from ..timing import TimingRecorder, write_timing_json
from ..token_pooling import resolve_token_pooling, token_pooling_suffix
from ..utils import canonical_extractor, device
from .base import BaseTask, DownloadData, SplitData


class ExtractFeatures(BaseTask):
    """
    (Basic Pipeline) Extracts features for train, validation, and test sets.
    """

    extractor_name = luigi.Parameter(default="megadescriptor-l-384")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    token_source = luigi.Parameter(default="auto")
    token_reduce = luigi.Parameter(default="auto")
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    num_workers = luigi.IntParameter(default=32)
    use_bbox = luigi.BoolParameter(default=False)
    mask_source = luigi.Parameter(default="none")
    mask_mode = luigi.Parameter(default="mask")
    mask_prompt = luigi.Parameter(default=None)
    mask_cache_dir = luigi.Parameter(default=None)

    def requires(self):
        return {
            "data": DownloadData(
                data_root=self.data_root,
                dataset=self.dataset,
            ),
            "splits": SplitData(
                data_root=self.data_root,
                dataset=self.dataset,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                seed=self.split_seed,
            ),
        }

    def run(self):
        timing = TimingRecorder()
        bbox_enabled = should_use_bbox(str(self.dataset), bool(self.use_bbox))
        mask_source, mask_mode, mask_prompt = resolve_mask_settings(
            str(self.mask_source),
            str(self.mask_mode),
            self.mask_prompt,
            bool(self.use_bbox),
            str(self.dataset),
        )
        mask_cache_dir = None
        if mask_source == "sam3":
            mask_cache_dir = str(
                resolve_mask_cache_dir(
                    str(self.data_root),
                    str(self.dataset),
                    mask_prompt or "",
                    None if self.mask_cache_dir in (None, "None") else str(self.mask_cache_dir),
                    use_bbox=bool(self.use_bbox),
                )
            )
        token_source, token_reduce = resolve_token_pooling(str(self.token_source), str(self.token_reduce))
        timing.meta = {
            "task": "ExtractFeatures",
            "data_root": str(self.data_root),
            "dataset": str(self.dataset),
            "dataset_canonical": canonical_dataset_name(str(self.dataset)),
            "dataset_slug": dataset_slug(str(self.dataset)),
            "extractor": canonical_extractor(str(self.extractor_name)),
            "token_source": token_source,
            "token_reduce": token_reduce,
            "device": device(),
            "num_workers": int(self.num_workers),
            "use_bbox": bool(self.use_bbox),
            "bbox_enabled": bbox_enabled,
            "mask_source": mask_source,
            "mask_mode": mask_mode,
            "mask_prompt": mask_prompt,
            "mask_cache_dir": mask_cache_dir,
            "train_ratio": float(self.train_ratio),
            "val_ratio_of_test": float(self.val_ratio_of_test),
            "split_seed": int(self.split_seed),
            "max_identities": None if self.max_identities is None else int(self.max_identities),
            "max_images_per_identity": None
            if self.max_images_per_identity is None
            else int(self.max_images_per_identity),
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            with open(self.input()["data"].path, "rb") as f:
                metadata = pickle.load(f)
            with open(self.input()["splits"].path, "rb") as f:
                splits_idx = pickle.load(f)

            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]
            df_test = metadata.df.loc[splits_idx["idx_test"]]

            if self.max_identities is not None:
                top_identities = (
                    df_train[metadata.col_label]
                    .value_counts()
                    .head(self.max_identities)
                    .index.tolist()
                )
                df_train = df_train[df_train[metadata.col_label].isin(top_identities)]
                df_val = df_val[df_val[metadata.col_label].isin(top_identities)]
                df_test = df_test[df_test[metadata.col_label].isin(top_identities)]

            if self.max_images_per_identity is not None:
                df_train = df_train.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_val = df_val.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_test = df_test.groupby(metadata.col_label).head(self.max_images_per_identity)

            timing.meta.update(
                {
                    "n_train": int(len(df_train)),
                    "n_val": int(len(df_val)),
                    "n_test": int(len(df_test)),
                    "n_train_identities": int(df_train[metadata.col_label].nunique()),
                }
            )

            with timing.block("build_extractor_and_transform"):
                extractor, transform = build_extractor_and_transform(
                    self.extractor_name,
                    num_workers=self.num_workers,
                    device_name=device(),
                    token_source=token_source,
                    token_reduce=token_reduce,
                )

            datasets_out = {}
            features_out = {}
            for split, df in [("train", df_train), ("val", df_val), ("test", df_test)]:
                with timing.block(f"extract_features_{split}") as rec:
                    rec["n_images"] = int(len(df))
                    rec["n_identities"] = int(df[metadata.col_label].nunique())
                    dataset = build_image_dataset(
                        df,
                        metadata.root,
                        data_root=str(self.data_root),
                        dataset_name=str(self.dataset),
                        use_bbox=bool(self.use_bbox),
                        mask_source=mask_source,
                        mask_mode=mask_mode,
                        mask_prompt=mask_prompt,
                        mask_cache_dir=mask_cache_dir,
                        transform=transform,
                    )
                    datasets_out[f"labels_{split}"] = dataset.labels_string
                    features_out[f"features_{split}"] = extractor(dataset)

            with open(self.output().path, "wb") as f:
                pickle.dump({**datasets_out, **features_out}, f)

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = self.output().path
        timing_path = write_timing_json(self.output().path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        suffix = token_pooling_suffix(str(self.token_source), str(self.token_reduce)) + split_suffix
        if should_use_bbox(str(self.dataset), bool(self.use_bbox)):
            suffix += "_bbox"
        suffix += mask_suffix_for_output(
            self.mask_source,
            self.mask_mode,
            self.mask_prompt,
            str(self.dataset),
        )
        if self.max_identities is not None:
            suffix += f"_maxid{self.max_identities}"
        if self.max_images_per_identity is not None:
            suffix += f"_maximg{self.max_images_per_identity}"
        return self.output_path("features", f"{canonical_extractor(self.extractor_name)}{suffix}.pkl")
