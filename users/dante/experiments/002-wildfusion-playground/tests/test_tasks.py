"""Tests for luigi task graph structure + output paths (no GPU)"""

import numpy as np
import pytest
from wildfusion_pipeline.tasks.base import ALL_SPECIES, SPECIES_WITH_TRAIN, EXTRACTOR_NAMES
from wildfusion_pipeline.tasks.extract import ExtractFeatures
from wildfusion_pipeline.tasks.calibrate import ScoreCalibrationShard, FitExtractorCalibration
from wildfusion_pipeline.tasks.similarity import (
    ComputePriorityPairs, ScoreExtractorShard, ComputeExtractorScores,
    ComputeFusedSimilarity, _shard_indices, _mask_to_pairs, _fuse_scores,
)
from wildfusion_pipeline.tasks.cluster import GalleryMatchAndCluster
from wildfusion_pipeline.tasks.submission import MergeSubmission

COMMON = dict(data_root="/fake/root", artifact_root="/fake/artifacts")

def get_path(task_cls, **kwargs):
    """Helper to get task output path quickly."""
    return task_cls(**{**COMMON, **kwargs}).output().path

class TestOutputPaths:
    """Verify output paths encode parameters correctly"""

    def test_paths(self):
        # Extract & Calibration
        assert "LynxID2025/features/megadescriptor_test.pkl" in get_path(ExtractFeatures, species="LynxID2025", extractor_name="megadescriptor", split="test")
        assert "calibration/shards/disk_B20_s2of10.npz" in get_path(ScoreCalibrationShard, species="Lynx", extractor_name="disk", shortlist_B=20, shard=2, num_shards=10)
        assert "calibration/disk_B20_ns10.pkl" in get_path(FitExtractorCalibration, species="Lynx", extractor_name="disk", shortlist_B=20, num_shards=10)

        # Similarity & Clustering
        cluster_task = GalleryMatchAndCluster(species="Lynx", threshold=0.5, min_cluster_size=2, shortlist_B=20, **COMMON)
        assert "results/submission_t0.5_mcs2_B20_ns1.csv" in cluster_task.output().path
        
    def test_priority_pairs_logic(self):
        # Check conditional train split existence
        has_train = ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON).output()
        no_train = ComputePriorityPairs(species="TexasHornedLizards", shortlist_B=20, **COMMON).output()
        assert "test_train" in has_train and "test_train" not in no_train

class TestHasTrainProperty:
    """Verify has_train property works on BaseTask subclasses"""

    def test_species_logic(self):
        for sp in ALL_SPECIES:
            task = ExtractFeatures(species=sp, extractor_name="sift", split="test", **COMMON)
            assert task.has_train == (sp in SPECIES_WITH_TRAIN)

class TestDependencies:
    """Verify requires() returns correct task types and parameters"""

    def test_task_graph_wiring(self):
        # Calibration wiring
        cal_shard = ScoreCalibrationShard(species="LynxID2025", extractor_name="disk", shortlist_B=20, shard=0, num_shards=10, **COMMON)
        deps = cal_shard.requires()
        assert isinstance(deps["train"], ExtractFeatures) and deps["train"].split == "train"
        assert isinstance(deps["mega_train"], ExtractFeatures) and deps["mega_train"].extractor_name == "megadescriptor"

        # Decoupling check: Scorer shards vs Cal shards
        task_s5 = ScoreExtractorShard(species="Lynx", extractor_name="sift", num_shards=5, **COMMON)
        task_s20 = ScoreExtractorShard(species="Lynx", extractor_name="sift", num_shards=20, **COMMON)
        assert task_s5.requires()["calibration"].task_id == task_s20.requires()["calibration"].task_id

    def test_merge_propagation(self):
        configs = {"LynxID2025": {"shortlist_B": 42, "num_shards": 5}}
        task = MergeSubmission(species_configs=configs, **COMMON)
        deps = task.requires()
        assert deps["LynxID2025"].shortlist_B == 42
        assert deps["SalamanderID2025"].shortlist_B == 20  # Default

class TestResourceDeclarations:
    """Verify GPU tasks declare resource requirements for luigi scheduling"""

    def test_gpu_resource_logic(self):
        gpu_tasks = [
            ExtractFeatures(species="L", extractor_name="m", split="t", **COMMON),
            ScoreExtractorShard(species="L", extractor_name="d", shard=0, num_shards=1, **COMMON)
        ]
        cpu_tasks = [
            ComputeFusedSimilarity(species="L", **COMMON),
            MergeSubmission(**COMMON)
        ]
        assert all(t.resources == {"gpu": 1} for t in gpu_tasks)
        assert all(t.resources == {} for t in cpu_tasks)

class TestShardIndices:
    """Verify CRC32-based shard assignment properties"""

    def test_shard_coverage(self):
        ids = [f"img_{i:04d}" for i in range(100)]
        shards = [_shard_indices(ids, s, 10) for s in range(10)]
        flat_indices = np.concatenate(shards)
        assert len(set(flat_indices)) == 100
        assert len(flat_indices) == 100 # Ensure no overlaps

class TestMathUtilities:
    """Logic checks for score manipulation"""

    def test_mask_to_pairs(self):
        scores = np.ones((3, 3))
        result = _mask_to_pairs(scores, [(0, 1)])
        assert result[0, 1] == 1.0
        assert np.isnan(result[0, 0])

    def test_fusion_normalization(self):
        # Verify min-max: [0, 100] should become [0, 1]
        a = np.array([[0.0, 100.0], [50.0, np.nan]])
        res = _fuse_scores([a])
        np.testing.assert_array_equal(res[~np.isinf(res)], [0.0, 1.0, 0.5])

    def test_fusion_backfill(self):
        a = np.full((2, 2), np.nan)
        bf = np.eye(2)
        res = _fuse_scores([a], backfill=bf)
        np.testing.assert_array_equal(res, bf)