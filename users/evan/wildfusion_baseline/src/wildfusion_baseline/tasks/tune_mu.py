import json
import pickle
import time

import luigi
import numpy as np
from wildlife_tools.inference import KnnClassifier

from ..dataset_registry import canonical_dataset_name, dataset_slug
from ..image_dataset import (
    build_image_dataset,
    mask_suffix_for_output,
    resolve_mask_cache_dir,
    resolve_mask_settings,
    should_use_bbox,
)
from ..pipelines import build_pipeline
from ..timing import TimingRecorder, write_timing_json
from ..token_pooling import resolve_token_pooling, token_pooling_suffix, validate_token_pooling_for_extractors
from ..utils import device
from .base import BaseTask, DownloadData, SplitData


class TuneMu(BaseTask):
    """
    Grid-search µ thresholds for local matchers (and LoFTR) on val vs. train.
    Uses CollectCounts with multiple thresholds in a single pass.
    """

    mu_candidates = luigi.ListParameter(default=[0.2, 0.4, 0.5, 0.6, 0.8])
    pipelines_to_tune = luigi.ListParameter(
        default=[
            "superpoint-lightglue",
            "disk-lightglue",
            "aliked-lightglue",
            "sift-lightglue",
            "loftr",
        ]
    )
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    token_source = luigi.Parameter(default="auto")
    token_reduce = luigi.Parameter(default="auto")
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    k = luigi.IntParameter(default=1)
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
        mu_grid = [float(x) for x in self.mu_candidates]
        device_name = device()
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
        token_source, token_reduce = resolve_token_pooling(self.token_source, self.token_reduce)
        timing.meta = {
            "task": "TuneMu",
            "data_root": str(self.data_root),
            "dataset": str(self.dataset),
            "dataset_canonical": canonical_dataset_name(self.dataset),
            "dataset_slug": dataset_slug(self.dataset),
            "pipelines": list(self.pipelines_to_tune),
            "mu_grid": mu_grid,
            "k": int(self.k),
            "token_source": token_source,
            "token_reduce": token_reduce,
            "device": device_name,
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
            validate_token_pooling_for_extractors(
                self.pipelines_to_tune,
                token_source,
                token_reduce,
            )
            with timing.block("load_metadata_and_splits"):
                with open(self.input()["data"].path, "rb") as f:
                    metadata = pickle.load(f)
                with open(self.input()["splits"].path, "rb") as f:
                    splits_idx = pickle.load(f)

            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]

            if self.max_identities is not None:
                top_identities = df_train[metadata.col_label].value_counts().head(self.max_identities).index.tolist()
                df_train = df_train[df_train[metadata.col_label].isin(top_identities)]
                df_val = df_val[df_val[metadata.col_label].isin(top_identities)]

            if self.max_images_per_identity is not None:
                df_train = df_train.groupby(metadata.col_label).head(self.max_images_per_identity)
                df_val = df_val.groupby(metadata.col_label).head(self.max_images_per_identity)

            timing.meta.update(
                {
                    "n_train": int(len(df_train)),
                    "n_val": int(len(df_val)),
                    "n_train_identities": int(df_train[metadata.col_label].nunique()),
                }
            )

            with timing.block("build_datasets"):
                dataset_train = build_image_dataset(
                    df_train,
                    metadata.root,
                    data_root=str(self.data_root),
                    dataset_name=str(self.dataset),
                    use_bbox=bool(self.use_bbox),
                    mask_source=mask_source,
                    mask_mode=mask_mode,
                    mask_prompt=mask_prompt,
                    mask_cache_dir=mask_cache_dir,
                )
                dataset_val = build_image_dataset(
                    df_val,
                    metadata.root,
                    data_root=str(self.data_root),
                    dataset_name=str(self.dataset),
                    use_bbox=bool(self.use_bbox),
                    mask_source=mask_source,
                    mask_mode=mask_mode,
                    mask_prompt=mask_prompt,
                    mask_cache_dir=mask_cache_dir,
                )

            results = {
                "_meta": {
                    "dataset": str(self.dataset),
                    "dataset_canonical": canonical_dataset_name(self.dataset),
                    "dataset_slug": dataset_slug(self.dataset),
                    "token_source": token_source,
                    "token_reduce": token_reduce,
                    "use_bbox": bool(self.use_bbox),
                    "bbox_enabled": bbox_enabled,
                    "mask_source": mask_source,
                    "mask_mode": mask_mode,
                    "mask_prompt": mask_prompt,
                    "mask_cache_dir": mask_cache_dir,
                }
            }
            classifier = KnnClassifier(k=self.k, database_labels=dataset_train.labels_string)

            def _pick_score(thresh_map, mu_value):
                if mu_value in thresh_map:
                    return thresh_map[mu_value]
                for key in thresh_map:
                    if str(key) == str(mu_value):
                        return thresh_map[key]
                return list(thresh_map.values())[0]

            for pipeline_name in self.pipelines_to_tune:
                with timing.block(f"build_pipeline_{pipeline_name}"):
                    pipeline = build_pipeline(
                        pipeline_name,
                        calibration_obj=None,
                        mu=tuple(mu_grid),
                        device_name=device_name,
                        num_workers=self.num_workers,
                        token_source=token_source,
                        token_reduce=token_reduce,
                    )

                with timing.block(f"score_pipeline_{pipeline_name}"):
                    scores = pipeline(dataset_val, dataset_train)
                    if isinstance(scores, dict):
                        score_map = scores
                    else:
                        score_map = {mu_grid[0]: scores}

                with timing.block(f"eval_grid_{pipeline_name}"):
                    acc_per_mu = {}
                    for mu in mu_grid:
                        sim = _pick_score(score_map, mu)
                        preds = classifier(sim)
                        acc_per_mu[mu] = float(np.mean(dataset_val.labels_string == preds))

                best_mu = max(acc_per_mu, key=acc_per_mu.get)
                results[pipeline_name] = {
                    "best_mu": float(best_mu),
                    "accuracy": acc_per_mu[best_mu],
                    "grid": acc_per_mu,
                }

            output_path = self.output().path
            with self.output().open("w") as f:
                json.dump(results, f, indent=2)
            print(f"[Result] wrote {output_path}")
            print(json.dumps(results, indent=2))

        timing.meta["ended_at_unix"] = float(time.time())
        timing.meta["output_path"] = output_path
        timing_path = write_timing_json(output_path, timing.as_dict())
        print(f"[Timing] wrote {timing_path}")

    def output(self):
        suffix = f"_train{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        if should_use_bbox(str(self.dataset), bool(self.use_bbox)):
            suffix += "_bbox"
        suffix += mask_suffix_for_output(
            self.mask_source,
            self.mask_mode,
            self.mask_prompt,
            str(self.dataset),
        )
        suffix = token_pooling_suffix(self.token_source, self.token_reduce) + suffix
        return self.output_path("tuning", f"mu_grid{suffix}.json")
