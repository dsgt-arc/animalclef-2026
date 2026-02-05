import inspect
import json
import pickle
import time
from pathlib import Path
from typing import Dict

import luigi
import numpy as np
from wildlife_tools.inference import KnnClassifier
from wildlife_tools.similarity.calibration import IsotonicCalibration, LogisticCalibration, reliability_diagram

from ..dataset_registry import canonical_dataset_name, dataset_slug
from ..image_dataset import (
    build_image_dataset,
    mask_suffix_for_output,
    resolve_mask_cache_dir,
    resolve_mask_settings,
    should_use_bbox,
)
from ..pipelines import build_pipeline, make_wildfusion
from ..timing import TimingRecorder, write_timing_json
from ..token_pooling import resolve_token_pooling, token_pooling_suffix, validate_token_pooling_for_extractors
from ..utils import canonical_extractor, device
from .base import BaseTask, DownloadData, SplitData


class EvaluateWildFusion(BaseTask):
    """(Complex Pipeline) Runs the full WildFusion pipeline."""

    k = luigi.IntParameter(default=1)
    B = luigi.IntParameter(default=300)
    priority_extractor = luigi.Parameter(default="megadescriptor-l-384")
    calibrated_extractors = luigi.ListParameter(
        default=[
            "megadescriptor-l-384",
            "superpoint-lightglue",
            "disk-lightglue",
            "aliked-lightglue",
            "sift-lightglue",
            "loftr",
        ]
    )
    calibration_name = luigi.Parameter(default="isotonic")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    token_source = luigi.Parameter(default="auto")
    token_reduce = luigi.Parameter(default="auto")
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    mu = luigi.FloatParameter(default=0.5)
    tuned_mu_path = luigi.Parameter(default=None)
    num_workers = luigi.IntParameter(default=32)
    batch_size = luigi.IntParameter(default=None)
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
        B_value = None if not self.B or self.B <= 0 else int(self.B)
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
            "task": "EvaluateWildFusion",
            "data_root": str(self.data_root),
            "dataset": str(self.dataset),
            "dataset_canonical": canonical_dataset_name(self.dataset),
            "dataset_slug": dataset_slug(self.dataset),
            "priority_extractor": canonical_extractor(self.priority_extractor),
            "calibrated_extractors": list(self.calibrated_extractors),
            "calibration": str(self.calibration_name),
            "k": int(self.k),
            "B": B_value,
            "token_source": token_source,
            "token_reduce": token_reduce,
            "mu_default": float(self.mu),
            "tuned_mu_path": None if self.tuned_mu_path is None else str(self.tuned_mu_path),
            "device": device(),
            "num_workers": int(self.num_workers),
            "batch_size": None if self.batch_size is None else int(self.batch_size),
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
            mu_map: Dict[str, float] = {}
            if self.tuned_mu_path:
                with timing.block("load_tuned_mu"):
                    try:
                        with open(Path(self.tuned_mu_path).expanduser()) as f:
                            raw_map = json.load(f)
                        for name, value in raw_map.items():
                            if isinstance(value, dict) and "best_mu" in value:
                                mu_map[name] = float(value["best_mu"])
                            else:
                                try:
                                    mu_map[name] = float(value)
                                except (TypeError, ValueError):
                                    continue
                    except FileNotFoundError:
                        print(f"[TuneMu] File not found at {self.tuned_mu_path}; using default mu={self.mu}")

            timing.meta["mu_map"] = mu_map

            validate_token_pooling_for_extractors(
                list(self.calibrated_extractors) + [self.priority_extractor],
                token_source,
                token_reduce,
            )

            with timing.block("load_metadata_and_splits"):
                with open(self.input()["data"].path, "rb") as f:
                    metadata = pickle.load(f)
                with open(self.input()["splits"].path, "rb") as f:
                    splits_idx = pickle.load(f)

            device_name = device()
            timing.meta["device"] = device_name

            def make_calibrator():
                if self.calibration_name == "isotonic":
                    return IsotonicCalibration()
                if self.calibration_name == "logistic":
                    return LogisticCalibration()
                if self.calibration_name == "none":
                    return None
                raise ValueError(f"Unknown calibration_name: {self.calibration_name}")

            # Priority (shortlist) pipeline: usually uncalibrated for ranking
            with timing.block("build_priority_pipeline"):
                priority_pipeline = build_pipeline(
                    self.priority_extractor,
                    calibration_obj=None,
                    mu=mu_map.get(self.priority_extractor, self.mu),
                    device_name=device_name,
                    num_workers=self.num_workers,
                    token_source=token_source,
                    token_reduce=token_reduce,
                    batch_size=self.batch_size,
                )

            calibrated_pipelines_list = []
            calibrated_names = []
            for extractor_name in self.calibrated_extractors:
                mu_value = mu_map.get(extractor_name, self.mu)
                with timing.block(f"build_calibrated_pipeline_{canonical_extractor(extractor_name)}") as rec:
                    rec["mu"] = float(mu_value)
                    calibrated_names.append(extractor_name)
                    calibrated_pipelines_list.append(
                        build_pipeline(
                            extractor_name,
                            calibration_obj=make_calibrator() if self.calibration_name != "none" else None,
                            mu=mu_value,
                            device_name=device_name,
                            num_workers=self.num_workers,
                            token_source=token_source,
                            token_reduce=token_reduce,
                            batch_size=self.batch_size,
                        )
                    )

            # Ensure priority extractor is also part of calibrated fusion set unless already included
            if self.priority_extractor not in self.calibrated_extractors:
                mu_value = mu_map.get(self.priority_extractor, self.mu)
                with timing.block(f"build_calibrated_pipeline_{canonical_extractor(self.priority_extractor)}") as rec:
                    rec["mu"] = float(mu_value)
                    calibrated_names.append(self.priority_extractor)
                    calibrated_pipelines_list.append(
                        build_pipeline(
                            self.priority_extractor,
                            calibration_obj=make_calibrator() if self.calibration_name != "none" else None,
                            mu=mu_value,
                            device_name=device_name,
                            num_workers=self.num_workers,
                            token_source=token_source,
                            token_reduce=token_reduce,
                            batch_size=self.batch_size,
                        )
                    )

            # Datasets
            df_train = metadata.df.loc[splits_idx["idx_train"]]
            df_val = metadata.df.loc[splits_idx["idx_val"]]
            df_test = metadata.df.loc[splits_idx["idx_test"]]

            if self.max_identities is not None:
                top_identities = df_train[metadata.col_label].value_counts().head(self.max_identities).index.tolist()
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
                dataset_test = build_image_dataset(
                    df_test,
                    metadata.root,
                    data_root=str(self.data_root),
                    dataset_name=str(self.dataset),
                    use_bbox=bool(self.use_bbox),
                    mask_source=mask_source,
                    mask_mode=mask_mode,
                    mask_prompt=mask_prompt,
                    mask_cache_dir=mask_cache_dir,
                )

            # Instantiate WildFusion (compat across wildlife-tools versions)
            with timing.block("init_wildfusion"):
                wildfusion = make_wildfusion(calibrated_pipelines_list, priority_pipeline)

            # Fit calibration models (paper step)
            if self.calibration_name != "none":
                print(f"Fitting {self.calibration_name} calibration models on val/train...")
                with timing.block("fit_calibration"):
                    wildfusion.fit_calibration(dataset_val, dataset_train)

            # Inference with shortlist budget B
            print(f"Running WildFusion inference with B={B_value}...")

            # Compat for call signature (B vs budget)
            call_sig = inspect.signature(wildfusion.__call__)
            call_params = set(call_sig.parameters.keys())
            call_kwargs = {}
            if B_value is not None:
                if "B" in call_params:
                    call_kwargs["B"] = B_value
                elif "budget" in call_params:
                    call_kwargs["budget"] = B_value
                # else: just call without shortlist param

            with timing.block("wildfusion_inference") as infer_rec:
                similarity = wildfusion(dataset_test, dataset_train, **call_kwargs)
                if isinstance(similarity, dict):
                    similarity_matrix = list(similarity.values())[0]
                else:
                    similarity_matrix = similarity
                infer_rec["B"] = B_value

            n_queries = int(len(dataset_test))
            if n_queries > 0 and isinstance(infer_rec.get("wall_s"), (float, int)):
                timing.meta["ms_per_query"] = float(1000.0 * float(infer_rec["wall_s"]) / n_queries)

            with timing.block("knn_predict"):
                classifier = KnnClassifier(k=self.k, database_labels=dataset_train.labels_string)
                predictions = classifier(similarity_matrix)
                accuracy = np.mean(dataset_test.labels_string == predictions)

            with timing.block("ece"):
                hits = dataset_test.labels_string[:, None] == dataset_train.labels_string[None, :]
                ece = reliability_diagram(
                    similarity_matrix.astype(np.float32).flatten(),
                    hits.flatten(),
                    skip_plot=True,
                )

            results = {
                "dataset": str(self.dataset),
                "dataset_canonical": canonical_dataset_name(self.dataset),
                "dataset_slug": dataset_slug(self.dataset),
                "priority_extractor": canonical_extractor(self.priority_extractor),
                "calibrated_extractors": calibrated_names,
                "calibration": self.calibration_name,
                "k": int(self.k),
                "B": B_value,
                "train_ratio": float(self.train_ratio),
                "val_ratio_of_test": float(self.val_ratio_of_test),
                "split_seed": int(self.split_seed),
                "token_source": token_source,
                "token_reduce": token_reduce,
                "mu_default": float(self.mu),
                "mu_map": mu_map,
                "use_bbox": bool(self.use_bbox),
                "bbox_enabled": bbox_enabled,
                "mask_source": mask_source,
                "mask_mode": mask_mode,
                "mask_prompt": mask_prompt,
                "mask_cache_dir": mask_cache_dir,
                "accuracy": float(accuracy),
                "ece": float(ece),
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
        priority_short = (
            canonical_extractor(self.priority_extractor)
            .replace("megadescriptor-l-384", "megaL384")
            .replace("megadescriptor-l-224", "megaL224")
            .replace("megadescriptor-b-224", "megaB224")
            .replace("megadescriptor-s-224", "megaS224")
            .replace("megadescriptor-t-224", "megaT224")
        )
        calibrated_short = "_".join([c.replace("superpoint-lightglue", "sp-lg") for c in self.calibrated_extractors])
        split_suffix = f"_tr{self.train_ratio}_val{self.val_ratio_of_test}_seed{self.split_seed}"
        if should_use_bbox(str(self.dataset), bool(self.use_bbox)):
            split_suffix += "_bbox"
        split_suffix += mask_suffix_for_output(
            self.mask_source,
            self.mask_mode,
            self.mask_prompt,
            str(self.dataset),
        )
        split_suffix = token_pooling_suffix(str(self.token_source), str(self.token_reduce)) + split_suffix
        filename = (
            f"p-{priority_short}_c-{calibrated_short}_cal-{self.calibration_name}_k-{self.k}_B-{self.B}{split_suffix}.json"
        )
        return self.output_path("results_wildfusion", filename)
