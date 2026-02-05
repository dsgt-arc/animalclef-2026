import pickle
import time

import luigi
from wildlife_tools.similarity import CosineSimilarity, MatchLightGlue
from wildlife_tools.similarity.pairwise.collectors import CollectCounts

from ..dataset_registry import canonical_dataset_name, dataset_slug
from ..image_dataset import (
    mask_suffix_for_output,
    resolve_mask_cache_dir,
    resolve_mask_settings,
    should_use_bbox,
)
from ..timing import TimingRecorder, write_timing_json
from ..token_pooling import resolve_token_pooling, token_pooling_suffix
from ..utils import canonical_extractor, device
from .base import BaseTask
from .features import ExtractFeatures


class CalculateSimilarity(BaseTask):
    """(Basic Pipeline) Calculates similarity matrices."""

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

    def requires(self):
        return ExtractFeatures(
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
        )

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
            "task": "CalculateSimilarity",
            "data_root": str(self.data_root),
            "dataset": str(self.dataset),
            "dataset_canonical": canonical_dataset_name(self.dataset),
            "dataset_slug": dataset_slug(self.dataset),
            "extractor": canonical_extractor(self.extractor_name),
            "token_source": token_source,
            "token_reduce": token_reduce,
            "similarity": str(self.similarity_name),
            "mu": float(self.mu),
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
            with open(self.input().path, "rb") as f:
                features = pickle.load(f)

            if "labels_train" in features:
                timing.meta.update(
                    {
                        "n_train": int(len(features["labels_train"])),
                        "n_val": int(len(features["labels_val"])),
                        "n_test": int(len(features["labels_test"])),
                    }
                )

            if self.similarity_name == "cosine":
                sim_func = CosineSimilarity()
                with timing.block("sim_val_train"):
                    cal_sim = sim_func(features["features_val"], features["features_train"])
                with timing.block("sim_test_train"):
                    eval_sim = sim_func(features["features_test"], features["features_train"])
            elif self.similarity_name == "lightglue":
                device_name = device()
                # extractor_name must be local feature type: superpoint/disk/aliked/sift
                local_name = canonical_extractor(self.extractor_name)
                timing.meta.update({"local_features": local_name, "device": device_name})

                with timing.block("init_matcher"):
                    matcher = MatchLightGlue(
                        features=local_name,
                        device=device_name,
                        batch_size=256,
                        init_threshold=0.0,
                        collector=CollectCounts(thresholds=(self.mu,)),
                    )

                def _extract_counts(sim_matrix):
                    if isinstance(sim_matrix, dict):
                        if self.mu in sim_matrix:
                            return sim_matrix[self.mu]
                        for key in sim_matrix:
                            if str(key) == str(self.mu):
                                return sim_matrix[key]
                        return list(sim_matrix.values())[0]
                    return sim_matrix

                with timing.block("match_val_train"):
                    cal_sim_raw = matcher(features["features_val"], features["features_train"])
                with timing.block("match_test_train"):
                    eval_sim_raw = matcher(features["features_test"], features["features_train"])

                cal_sim = _extract_counts(cal_sim_raw)
                eval_sim = _extract_counts(eval_sim_raw)
            else:
                raise ValueError(f"Unknown similarity_name: {self.similarity_name}")

            with open(self.output().path, "wb") as f:
                pickle.dump({"cal_sim": cal_sim, "eval_sim": eval_sim}, f)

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
        if self.similarity_name == "lightglue":
            suffix += f"_mu{self.mu}"
        return self.output_path(
            "similarity",
            f"ext-{canonical_extractor(self.extractor_name)}_sim-{self.similarity_name}{suffix}.pkl",
        )
