import json
import pickle
import time
from typing import Any, cast

import luigi
import numpy as np
from wildlife_tools.inference import KnnClassifier
from wildlife_tools.similarity.calibration import IsotonicCalibration, LogisticCalibration, reliability_diagram

from ..config import GLOBAL_EXTRACTORS, GLOBAL_SIMILARITIES, LOCAL_EXTRACTORS, LOCAL_SIMILARITIES
from ..dataset_registry import canonical_dataset_name, dataset_slug
from ..image_dataset import (
    mask_suffix_for_output,
    resolve_mask_cache_dir,
    resolve_mask_settings,
    should_use_bbox,
)
from ..timing import TimingRecorder, write_timing_json
from ..token_pooling import resolve_token_pooling, token_pooling_suffix, validate_token_pooling_for_extractor
from ..utils import canonical_extractor, classify_extractor_similarity, device
from .base import BaseTask
from .features import ExtractFeatures
from .similarity import CalculateSimilarity


class EvaluateModel(BaseTask):
    """(Basic Pipeline) Runs k-NN classification with optional calibration."""

    k = luigi.IntParameter(default=1)
    calibration_name = luigi.Parameter(default="none")
    similarity_name = luigi.Parameter(default="cosine")
    extractor_name = luigi.Parameter(default="megadescriptor-l-384")
    train_ratio = luigi.FloatParameter(default=0.8)
    val_ratio_of_test = luigi.FloatParameter(default=0.5)
    split_seed = luigi.IntParameter(default=0)
    token_source = luigi.Parameter(default="auto")
    token_reduce = luigi.Parameter(default="auto")
    mu = luigi.FloatParameter(default=0.5)
    max_identities = luigi.IntParameter(default=None)
    max_images_per_identity = luigi.IntParameter(default=None)
    num_workers = luigi.IntParameter(default=32)
    use_bbox = luigi.BoolParameter(default=False)
    mask_source = luigi.Parameter(default="none")
    mask_mode = luigi.Parameter(default="mask")
    mask_prompt = luigi.Parameter(default=None)
    mask_cache_dir = luigi.Parameter(default=None)

    def _validate_combination(self):
        is_global_extractor, is_local_extractor, is_global_similarity, is_local_similarity = (
            classify_extractor_similarity(str(self.extractor_name), str(self.similarity_name))
        )

        if not (is_global_extractor or is_local_extractor):
            valid_extractors = ", ".join(GLOBAL_EXTRACTORS + LOCAL_EXTRACTORS)
            raise ValueError(
                f"Unknown extractor_name: {self.extractor_name}. "
                f"Known extractors: {valid_extractors}."
            )

        if not (is_global_similarity or is_local_similarity):
            valid_similarities = ", ".join(GLOBAL_SIMILARITIES + LOCAL_SIMILARITIES)
            raise ValueError(
                f"Unknown similarity_name: {self.similarity_name}. "
                f"Known similarities: {valid_similarities}."
            )

        if is_global_extractor and is_local_similarity:
            raise ValueError(
                f"Invalid combination: {self.extractor_name} (global) cannot be used with "
                f"{self.similarity_name} (local)."
            )
        if is_local_extractor and is_global_similarity:
            raise ValueError(
                f"Invalid combination: {self.extractor_name} (local) cannot be used with "
                f"{self.similarity_name} (global)."
            )

        validate_token_pooling_for_extractor(
            str(self.extractor_name),
            str(self.token_source),
            str(self.token_reduce),
        )

        resolve_mask_settings(
            str(self.mask_source),
            str(self.mask_mode),
            self.mask_prompt,
            bool(self.use_bbox),
            str(self.dataset),
        )

    def requires(self):  # type: ignore[override]
        self._validate_combination()
        return {
            "features": ExtractFeatures(
                data_root=self.data_root,
                dataset=self.dataset,
                extractor_name=self.extractor_name,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                split_seed=self.split_seed,
                token_source=self.token_source,
                token_reduce=self.token_reduce,
                max_identities=self.max_identities,
                max_images_per_identity=self.max_images_per_identity,
                num_workers=self.num_workers,
                use_bbox=self.use_bbox,
                mask_source=self.mask_source,
                mask_mode=self.mask_mode,
                mask_prompt=self.mask_prompt,
                mask_cache_dir=self.mask_cache_dir,
            ),
            "similarity": CalculateSimilarity(
                data_root=self.data_root,
                dataset=self.dataset,
                extractor_name=self.extractor_name,
                similarity_name=self.similarity_name,
                train_ratio=self.train_ratio,
                val_ratio_of_test=self.val_ratio_of_test,
                split_seed=self.split_seed,
                token_source=self.token_source,
                token_reduce=self.token_reduce,
                mu=self.mu,
                max_identities=self.max_identities,
                max_images_per_identity=self.max_images_per_identity,
                num_workers=self.num_workers,
                use_bbox=self.use_bbox,
                mask_source=self.mask_source,
                mask_mode=self.mask_mode,
                mask_prompt=self.mask_prompt,
                mask_cache_dir=self.mask_cache_dir,
            ),
        }

    def run(self):
        timing = TimingRecorder()
        dataset_name = str(self.dataset)
        extractor_name = str(self.extractor_name)
        similarity_name = str(self.similarity_name)
        calibration_name = str(self.calibration_name)
        token_source, token_reduce = resolve_token_pooling(str(self.token_source), str(self.token_reduce))
        k = int(cast(int, self.k))
        mu = float(cast(float, self.mu))
        num_workers = int(cast(int, self.num_workers))
        train_ratio = float(cast(float, self.train_ratio))
        val_ratio_of_test = float(cast(float, self.val_ratio_of_test))
        split_seed = int(cast(int, self.split_seed))
        max_identities = None if self.max_identities is None else int(cast(int, self.max_identities))
        max_images_per_identity = (
            None if self.max_images_per_identity is None else int(cast(int, self.max_images_per_identity))
        )
        bbox_enabled = should_use_bbox(dataset_name, bool(self.use_bbox))
        mask_source, mask_mode, mask_prompt = resolve_mask_settings(
            str(self.mask_source),
            str(self.mask_mode),
            self.mask_prompt,
            bool(self.use_bbox),
            dataset_name,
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
        timing.meta = {
            "task": "EvaluateModel",
            "data_root": str(self.data_root),
            "dataset": dataset_name,
            "dataset_canonical": canonical_dataset_name(dataset_name),
            "dataset_slug": dataset_slug(dataset_name),
            "extractor": canonical_extractor(extractor_name),
            "similarity": similarity_name,
            "calibration": calibration_name,
            "k": k,
            "token_source": token_source,
            "token_reduce": token_reduce,
            "mu": mu,
            "device": device(),
            "num_workers": num_workers,
            "use_bbox": bool(self.use_bbox),
            "bbox_enabled": bbox_enabled,
            "mask_source": mask_source,
            "mask_mode": mask_mode,
            "mask_prompt": mask_prompt,
            "mask_cache_dir": mask_cache_dir,
            "train_ratio": train_ratio,
            "val_ratio_of_test": val_ratio_of_test,
            "split_seed": split_seed,
            "max_identities": max_identities,
            "max_images_per_identity": max_images_per_identity,
            "sync_cuda": bool(timing.sync_cuda),
            "started_at_unix": float(time.time()),
        }

        with timing.block("total"):
            inputs = cast(Any, self.input())
            features_target = cast(Any, inputs.get("features"))
            similarity_target = cast(Any, inputs.get("similarity"))
            with open(features_target.path, "rb") as f:
                features = pickle.load(f)
            with open(similarity_target.path, "rb") as f:
                similarity = pickle.load(f)

            labels_train = np.asarray(features["labels_train"])
            labels_val = np.asarray(features["labels_val"])
            labels_test = np.asarray(features["labels_test"])

            timing.meta.update(
                {
                    "n_train": int(len(labels_train)),
                    "n_val": int(len(labels_val)),
                    "n_test": int(len(labels_test)),
                }
            )

            eval_sim = similarity["eval_sim"]
            cal_sim = similarity["cal_sim"]

            if self.calibration_name != "none":
                with timing.block("calibration_fit_predict"):
                    if self.calibration_name == "isotonic":
                        calibrator = IsotonicCalibration()
                    elif self.calibration_name == "logistic":
                        calibrator = LogisticCalibration()
                    else:
                        raise ValueError(f"Unknown calibration_name: {self.calibration_name}")

                    hits = labels_val[:, None] == labels_train[None, :]
                    calibrator.fit(cal_sim.flatten(), hits.flatten())
                    eval_sim = calibrator.predict(eval_sim)

            with timing.block("knn_predict"):
                classifier = KnnClassifier(k=k, database_labels=labels_train)
                predictions = classifier(eval_sim)
                accuracy = np.mean(labels_test == predictions)

            with timing.block("ece"):
                hits_test = labels_test[:, None] == labels_train[None, :]
                ece = reliability_diagram(eval_sim.flatten(), hits_test.flatten(), skip_plot=True)

            results = {
                "dataset": dataset_name,
                "dataset_canonical": canonical_dataset_name(dataset_name),
                "dataset_slug": dataset_slug(dataset_name),
                "extractor": canonical_extractor(extractor_name),
                "similarity": similarity_name,
                "calibration": calibration_name,
                "k": k,
                "token_source": token_source,
                "token_reduce": token_reduce,
                "train_ratio": train_ratio,
                "val_ratio_of_test": val_ratio_of_test,
                "split_seed": split_seed,
                "mu": mu,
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

    def output(self) -> Any:  # type: ignore[override]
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
        if self.similarity_name == "lightglue":
            suffix += f"_mu{self.mu}"
        filename = (
            f"ext-{canonical_extractor(str(self.extractor_name))}_sim-{self.similarity_name}"
            f"_cal-{self.calibration_name}_k-{self.k}{suffix}.json"
        )
        return self.output_path("results_knn", filename)
