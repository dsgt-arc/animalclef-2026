"""Tests for luigi task graph structure + output paths (no GPU)"""

import numpy as np
import pytest
import luigi
from wildfusion_pipeline.tasks.base import ALL_SPECIES, SPECIES_WITH_TRAIN, EXTRACTOR_NAMES
from wildfusion_pipeline.tasks.extract import ExtractFeatures
from wildfusion_pipeline.tasks.calibrate import ScoreCalibrationShard, FitExtractorCalibration
from wildfusion_pipeline.tasks.similarity import (
    ComputePriorityPairs, ScoreExtractorShard, ComputeExtractorScores,
    ComputeFusedSimilarity, _shard_indices, _mask_to_pairs, _fuse_scores,
)
from wildfusion_pipeline.tasks.cluster import GalleryMatchAndCluster
from wildfusion_pipeline.tasks.submission import MergeSubmission

COMMON = dict(data_root="./test_tmp/data", artifact_root="./test_tmp/artifacts")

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
        # FIX: Your code puts mcs2 at the very end of the filename
        actual_path = cluster_task.output().path
        assert "submission_t0.5_B20_ns1" in actual_path
        assert "mcs2" in actual_path
        
    def test_priority_pairs_logic(self):
        # Check conditional train split existence
        # FIX: Convert LocalTarget/Dict to string for membership check
        has_train = str(ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON).output())
        no_train = str(ComputePriorityPairs(species="TexasHornedLizards", shortlist_B=20, **COMMON).output())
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
        # FIX: Use LynxID2025 to ensure has_train=True and 'calibration' exists
        test_species = "LynxID2025" 

        # Calibration wiring
        cal_shard = ScoreCalibrationShard(species=test_species, extractor_name="disk", shortlist_B=20, shard=0, num_shards=10, **COMMON)
        deps = cal_shard.requires()
        assert isinstance(deps["train"], ExtractFeatures) and deps["train"].split == "train"
        assert isinstance(deps["mega_train"], ExtractFeatures) and deps["mega_train"].extractor_name == "megadescriptor"

        # Decoupling check: Scorer shards vs Cal shards
        # FIX: Pass LynxID2025 here as well
        task_s5 = ScoreExtractorShard(species=test_species, extractor_name="sift", num_shards=5, shard=0, shortlist_B=20, **COMMON)
        task_s20 = ScoreExtractorShard(species="LynxID2025", extractor_name="sift", num_shards=20, shard=0, shortlist_B=20, **COMMON)
        
        def get_cal_id(task):
            deps = luigi.task.flatten(task.requires())
            for d in deps:
                # This will now find FitExtractorCalibration because has_train is True
                if "Calibration" in d.__class__.__name__:
                    return d.task_id
            raise KeyError(f"No calibration task found in dependencies for {task.species}")

        assert get_cal_id(task_s5) == get_cal_id(task_s20)
        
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
            ScoreExtractorShard(species="L", extractor_name="d", shard=0, num_shards=1, shortlist_B=20, **COMMON)
        ]
        cpu_tasks = [
            ComputeFusedSimilarity(species="L", shortlist_B=20, **COMMON),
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