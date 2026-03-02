"""Similarity computation tasks: priority pairs, per-extractor scores, fusion"""

import pickle
import zlib
import luigi
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset

from .base import BaseTask, EXTRACTOR_NAMES
from .extract import ExtractFeatures
from .calibrate import FitExtractorCalibration
from .builders import build_pipeline, build_matcher

def _get_priority_pairs(scores, B):
    """Get top-B pairs per query from a priority similarity matrix"""
    pairs = []
    for i in range(scores.shape[0]):
        top_B = np.argsort(scores[i])[-B:]
        for j in top_B:
            pairs.append((i, int(j)))
    return pairs

def _mask_to_pairs(scores, pairs):
    """
    Mask non-shortlisted cells to NaN

    Some matchers (CosineSimilarity) return dense matrices ignoring
    pairs argument. This ensures only shortlisted cells survive,
    so that nan mean fusion treats all extractors uniformly -- only
    shortlisted pairs contribute
    """
    mask = np.ones(scores.shape, dtype=bool)
    if pairs:
        rows, cols = zip(*pairs)
        mask[rows, cols] = False
    scores[mask] = np.nan
    return scores

def _fuse_scores(all_scores, backfill=None, calibrated=False):
    """
    Fuse per-extractor score matrices into a single similarity matrix.

    When calibrated=True (species with training data), scores are already
    isotonic-calibrated P(same identity) on a common [0, 1] scale and are
    averaged directly.  When calibrated=False (discovery-only species),
    scores are on incompatible scales (cosine 0-1 vs match counts 0-512)
    and are min-max normalized to [0, 1] before averaging

    If backfill is provided, uses it to fill cells where all extractors
    are NaN (instead of -inf). This provides a baseline similarity for
    non-shortlisted pairs using dense MegaDescriptor cosine scores
    """
    if not calibrated:
        normalized = []
        for s in all_scores:
            finite = s[np.isfinite(s)]
            if len(finite) > 0 and finite.max() > finite.min():
                s = (s - finite.min()) / (finite.max() - finite.min())
            normalized.append(s)
        all_scores = normalized

    fused = np.nanmean(all_scores, axis=0)
    # Using np.where seamlessly handles substituting backfill vs -inf when NaNs occur
    return np.where(np.isnan(fused), backfill if backfill is not None else -np.inf, fused)

def _shard_indices(image_ids, shard, num_shards):
    """
    Return sorted row indices assigned to this shard via CRC32 hashing

    Deterministic: same image_id always maps to same shard regardless
    of dataset ordering. Uniform distribution across shards
    """
    return np.array([
        i for i, iid in enumerate(image_ids) 
        if zlib.crc32(str(iid).encode()) % num_shards == shard
    ], dtype=np.intp)

class ComputePriorityPairs(BaseTask):
    """
    Compute top-B shortlist pairs using uncalibrated MegaDescriptor cosine similarity

    Shared by all per-extractor scoring tasks to avoid redundant computation
    """
    shortlist_B = luigi.IntParameter(default=20)

    def requires(self):
        opts = {"species": self.species, "data_root": self.data_root, 
                "artifact_root": self.artifact_root, "extractor_name": "megadescriptor"}
        deps = {"mega_test": ExtractFeatures(split="test", **opts)}
        if self.has_train:
            deps["mega_train"] = ExtractFeatures(split="train", **opts)
        return deps

    def output(self):
        base = f"priority_pairs_test_test_B{self.shortlist_B}.pkl"
        out = {"test_test": self.output_path("similarity", base)}
        if self.has_train:
            out["test_train"] = self.output_path("similarity", base.replace("_test_test_", "_test_train_"))
        return out

    def run(self):
        Path(self.output()["test_test"].path).parent.mkdir(parents=True, exist_ok=True)
        matcher = build_matcher("megadescriptor")
        test_fd = FeatureDataset.from_file(self.input()["mega_test"].path)

        def _score_and_save(split_key, db_fd):
            pairs = _get_priority_pairs(matcher(test_fd, db_fd), self.shortlist_B)
            with open(self.output()[split_key].path, "wb") as f:
                pickle.dump(pairs, f)

        if self.has_train:
            _score_and_save("test_train", FeatureDataset.from_file(self.input()["mega_train"].path))
        _score_and_save("test_test", test_fd)


class ScoreExtractorShard(BaseTask):
    """
    Score a subset of test queries with a single extractor

    Images are assigned to shards via CRC32(image_id) % num_shards for
    deterministic, order-independent partitioning. Each shard saves its
    row indices and scores as .npz for reassembly downstream
    """
    resources = {"gpu": 1}
    CAL_NUM_SHARDS = 10
    extractor_name = luigi.Parameter()
    shortlist_B = luigi.IntParameter(default=20)
    shard = luigi.IntParameter()
    num_shards = luigi.IntParameter(default=1)

    def requires(self):
        common = {"species": self.species, "data_root": self.data_root, "artifact_root": self.artifact_root}
        deps = {
            "test": ExtractFeatures(extractor_name=self.extractor_name, split="test", **common),
            "priority_pairs": ComputePriorityPairs(shortlist_B=self.shortlist_B, **common),
        }
        if self.has_train:
            deps["train"] = ExtractFeatures(extractor_name=self.extractor_name, split="train", **common)
            deps["calibration"] = FitExtractorCalibration(extractor_name=self.extractor_name, shortlist_B=self.shortlist_B, num_shards=self.CAL_NUM_SHARDS, **common)
        return deps

    def output(self):
        base = f"{self.extractor_name}_test_test_B{self.shortlist_B}_s{self.shard}of{self.num_shards}.npz"
        out = {"test_test": self.output_path("similarity", "shards", base)}
        if self.has_train:
            out["test_train"] = self.output_path("similarity", "shards", base.replace("_test_test_", "_test_train_"))
        return out

    def run(self):
        Path(self.output()["test_test"].path).parent.mkdir(parents=True, exist_ok=True)
        test_fd = FeatureDataset.from_file(self.input()["test"].path)
        
        indices = _shard_indices(test_fd.metadata["image_id"].values, self.shard, self.num_shards)
        shard_set = set(indices)

        cal = None
        if self.has_train:
            with open(self.input()["calibration"].path, "rb") as f:
                cal = pickle.load(f)

        pipe = build_pipeline(self.extractor_name, with_extractor=False, calibration=cal)
        if cal is not None: 
            pipe.calibration_done = True

        def _process_split(split_key, db_fd):
            with open(self.input()["priority_pairs"][split_key].path, "rb") as f:
                shard_pairs = [(i, j) for i, j in pickle.load(f) if i in shard_set]
            
            scores = _mask_to_pairs(pipe(test_fd, db_fd, pairs=shard_pairs), shard_pairs)
            np.savez(self.output()[split_key].path, indices=indices, scores=scores[indices])

        if self.has_train:
            _process_split("test_train", FeatureDataset.from_file(self.input()["train"].path))
        _process_split("test_test", test_fd)


class ComputeExtractorScores(BaseTask):
    """
    Assemble shard-level score matrices into per-extractor score matrices

    CPU-only task that vstacks shard outputs. GPU work is done by
    ScoreExtractorShard tasks
    """
    extractor_name = luigi.Parameter()
    shortlist_B = luigi.IntParameter(default=20)
    num_shards = luigi.IntParameter(default=1)

    def requires(self):
        return {f"shard_{s}": ScoreExtractorShard(
            species=self.species, data_root=self.data_root, artifact_root=self.artifact_root,
            extractor_name=self.extractor_name, shortlist_B=self.shortlist_B, 
            shard=s, num_shards=self.num_shards
        ) for s in range(self.num_shards)}

    def output(self):
        base = f"{self.extractor_name}_test_test_B{self.shortlist_B}_ns{self.num_shards}.npy"
        out = {"test_test": self.output_path("similarity", base)}
        if self.has_train:
            out["test_train"] = self.output_path("similarity", base.replace("_test_test_", "_test_train_"))
        return out

    def run(self):
        Path(self.output()["test_test"].path).parent.mkdir(parents=True, exist_ok=True)

        def _assemble(key):
            # Load all shard files at once and use them to shape the final matrix
            data = [np.load(self.input()[f"shard_{s}"][key].path) for s in range(self.num_shards)]
            assembled = np.full((sum(len(d["indices"]) for d in data), data[0]["scores"].shape[1]), np.nan)
            
            for d in data: 
                assembled[d["indices"]] = d["scores"]
            return assembled

        np.save(self.output()["test_test"].path, _assemble("test_test"))
        if self.has_train:
            np.save(self.output()["test_train"].path, _assemble("test_train"))


class ComputeFusedSimilarity(BaseTask):
    """
    Fuse per-extractor score matrices by averaging

    Collects all per-extractor scores and produces fused test_test (always)
    and test_train (if training data) matrices, plus metadata for downstream
    """
    shortlist_B = luigi.IntParameter(default=20)
    num_shards = luigi.IntParameter(default=1)

    def requires(self):
        common = {"species": self.species, "data_root": self.data_root, "artifact_root": self.artifact_root}
        deps = {name: ComputeExtractorScores(extractor_name=name, shortlist_B=self.shortlist_B, 
                                             num_shards=self.num_shards, **common) for name in EXTRACTOR_NAMES}
        
        deps["mega_test"] = ExtractFeatures(extractor_name="megadescriptor", split="test", **common)
        if self.has_train:
            deps["mega_train"] = ExtractFeatures(extractor_name="megadescriptor", split="train", **common)
        return deps

    def output(self):
        base = f"fused_test_test_B{self.shortlist_B}_ns{self.num_shards}.npy"
        out = {
            "test_test": self.output_path("similarity", base), 
            "metadata": self.output_path("similarity", f"metadata_B{self.shortlist_B}_ns{self.num_shards}.pkl")
        }
        if self.has_train:
            out["test_train"] = self.output_path("similarity", base.replace("_test_test_", "_test_train_"))
        return out

    def run(self):
        Path(self.output()["test_test"].path).parent.mkdir(parents=True, exist_ok=True)

        # Compute dense raw cosine similarity as backfill for non-shortlisted
        # pairs.  Raw cosine (not isotonic-calibrated) is used because
        # calibration was fitted only on top-B shortlisted pairs — applying it
        # to full matrix would flatten the low-similarity regime to a
        # constant, defeating the purpose of providing distance resolution
        mega_test = FeatureDataset.from_file(self.input()["mega_test"].path)
        cosine = build_matcher("megadescriptor")

        def _process_fusion(split_key, db_fd):
            backfill = cosine(mega_test, db_fd)
            scores = [np.load(self.input()[name][split_key].path) for name in EXTRACTOR_NAMES]
            np.save(self.output()[split_key].path, _fuse_scores(scores, backfill, calibrated=self.has_train))

        if self.has_train:
            _process_fusion("test_train", FeatureDataset.from_file(self.input()["mega_train"].path))
        _process_fusion("test_test", mega_test)

        meta = {"test_image_ids": mega_test.metadata["image_id"].values}
        if self.has_train:
            meta["train_identities"] = FeatureDataset.from_file(self.input()["mega_train"].path).metadata["identity"].values

        with open(self.output()["metadata"].path, "wb") as f:
            pickle.dump(meta, f)