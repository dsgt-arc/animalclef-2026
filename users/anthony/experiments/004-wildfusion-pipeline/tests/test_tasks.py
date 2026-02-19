"""Tests for Luigi task graph structure and output paths (no GPU required)."""

import numpy as np

from wildfusion_pipeline.tasks.base import (
    ALL_SPECIES,
    SPECIES_WITH_TRAIN,
    EXTRACTOR_NAMES,
)
from wildfusion_pipeline.tasks.extract import ExtractFeatures
from wildfusion_pipeline.tasks.calibrate import (
    ScoreCalibrationShard,
    FitExtractorCalibration,
)
from wildfusion_pipeline.tasks.similarity import (
    ComputePriorityPairs,
    ScoreExtractorShard,
    ComputeExtractorScores,
    ComputeFusedSimilarity,
    _shard_indices,
    _mask_to_pairs,
    _fuse_scores,
)
from wildfusion_pipeline.tasks.cluster import GalleryMatchAndCluster
from wildfusion_pipeline.tasks.submission import MergeSubmission

COMMON = dict(data_root="/fake/root", artifact_root="/fake/artifacts")


class TestOutputPaths:
    """Verify output paths encode parameters correctly."""

    def test_extract_features_output(self):
        task = ExtractFeatures(
            species="LynxID2025",
            extractor_name="megadescriptor",
            split="test",
            **COMMON,
        )
        path = task.output().path
        assert "LynxID2025" in path
        assert "features/megadescriptor_test.pkl" in path

    def test_extract_features_train(self):
        task = ExtractFeatures(
            species="SeaTurtleID2022",
            extractor_name="sift",
            split="train",
            **COMMON,
        )
        path = task.output().path
        assert "SeaTurtleID2022" in path
        assert "features/sift_train.pkl" in path

    def test_calibration_shard_output(self):
        task = ScoreCalibrationShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=2,
            num_shards=10,
            **COMMON,
        )
        path = task.output().path
        assert "calibration/shards/disk_B20_s2of10.npz" in path

    def test_calibration_output(self):
        task = FitExtractorCalibration(
            species="LynxID2025", extractor_name="megadescriptor", **COMMON
        )
        path = task.output().path
        assert "LynxID2025" in path
        assert "calibration/megadescriptor_B20_ns1.pkl" in path

    def test_calibration_output_with_shards(self):
        task = FitExtractorCalibration(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        path = task.output().path
        assert "calibration/disk_B20_ns10.pkl" in path

    def test_priority_pairs_output_with_train(self):
        task = ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON)
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" in outputs
        assert "priority_pairs_test_test_B20.pkl" in outputs["test_test"].path
        assert "priority_pairs_test_train_B20.pkl" in outputs["test_train"].path

    def test_priority_pairs_output_no_train(self):
        task = ComputePriorityPairs(
            species="TexasHornedLizards", shortlist_B=20, **COMMON
        )
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" not in outputs

    def test_shard_output_with_train(self):
        task = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=3,
            num_shards=10,
            **COMMON,
        )
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" in outputs
        assert "shards/disk_test_test_B20_s3of10.npz" in outputs["test_test"].path
        assert "shards/disk_test_train_B20_s3of10.npz" in outputs["test_train"].path

    def test_shard_output_no_train(self):
        task = ScoreExtractorShard(
            species="TexasHornedLizards",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=5,
            **COMMON,
        )
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" not in outputs
        assert "shards/sift_test_test_B20_s0of5.npz" in outputs["test_test"].path

    def test_extractor_scores_output(self):
        task = ComputeExtractorScores(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        outputs = task.output()
        assert "disk_test_test_B20_ns10.npy" in outputs["test_test"].path
        assert "disk_test_train_B20_ns10.npy" in outputs["test_train"].path

    def test_extractor_scores_default_shards(self):
        task = ComputeExtractorScores(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            **COMMON,
        )
        outputs = task.output()
        assert "disk_test_test_B20_ns1.npy" in outputs["test_test"].path

    def test_extractor_scores_no_train(self):
        task = ComputeExtractorScores(
            species="TexasHornedLizards",
            extractor_name="sift",
            shortlist_B=20,
            **COMMON,
        )
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" not in outputs

    def test_similarity_output_with_train(self):
        task = ComputeFusedSimilarity(species="LynxID2025", shortlist_B=20, **COMMON)
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" in outputs
        assert "metadata" in outputs
        assert "fused_test_test_B20_ns1.npy" in outputs["test_test"].path
        assert "fused_test_train_B20_ns1.npy" in outputs["test_train"].path

    def test_similarity_output_no_train(self):
        task = ComputeFusedSimilarity(
            species="TexasHornedLizards", shortlist_B=20, **COMMON
        )
        outputs = task.output()
        assert "test_test" in outputs
        assert "test_train" not in outputs
        assert "metadata" in outputs

    def test_similarity_B_in_path(self):
        task = ComputeFusedSimilarity(species="LynxID2025", shortlist_B=50, **COMMON)
        outputs = task.output()
        assert "B50" in outputs["test_test"].path

    def test_cluster_output(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        path = task.output().path
        assert "results/submission_t0.5_mcs2_B20_ns1.csv" in path

    def test_cluster_output_different_params(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.3,
            min_cluster_size=5,
            shortlist_B=20,
            **COMMON,
        )
        path = task.output().path
        assert "submission_t0.3_mcs5_B20_ns1.csv" in path

    def test_merge_output(self):
        task = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            species_configs={
                "LynxID2025": {"shortlist_B": 20, "num_shards": 10},
                "TexasHornedLizards": {"shortlist_B": 274, "num_shards": 10},
            },
            **COMMON,
        )
        path = task.output().path
        assert path.endswith("submission.csv")


class TestHasTrainProperty:
    """Verify has_train property works on BaseTask subclasses."""

    def test_species_with_train(self):
        for sp in SPECIES_WITH_TRAIN:
            task = ExtractFeatures(
                species=sp, extractor_name="megadescriptor", split="test", **COMMON
            )
            assert task.has_train is True

    def test_species_without_train(self):
        task = ExtractFeatures(
            species="TexasHornedLizards",
            extractor_name="megadescriptor",
            split="test",
            **COMMON,
        )
        assert task.has_train is False


class TestDependencies:
    """Verify requires() returns correct task types and parameters."""

    def test_extract_has_no_deps(self):
        task = ExtractFeatures(
            species="LynxID2025",
            extractor_name="megadescriptor",
            split="test",
            **COMMON,
        )
        deps = task.requires()
        assert deps == []

    def test_calibration_shard_requires_train_features(self):
        task = ScoreCalibrationShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        deps = task.requires()
        assert "train" in deps
        assert "mega_train" in deps
        assert isinstance(deps["train"], ExtractFeatures)
        assert str(deps["train"].extractor_name) == "disk"
        assert str(deps["train"].split) == "train"
        assert isinstance(deps["mega_train"], ExtractFeatures)
        assert str(deps["mega_train"].extractor_name) == "megadescriptor"

    def test_calibration_requires_shards(self):
        task = FitExtractorCalibration(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        deps = task.requires()
        assert len(deps) == 10
        for s in range(10):
            key = f"shard_{s}"
            assert key in deps
            assert isinstance(deps[key], ScoreCalibrationShard)
            assert int(deps[key].shard) == s
            assert str(deps[key].extractor_name) == "disk"

    def test_calibration_single_shard_default(self):
        task = FitExtractorCalibration(
            species="LynxID2025", extractor_name="disk", **COMMON
        )
        deps = task.requires()
        assert len(deps) == 1
        assert "shard_0" in deps
        assert int(deps["shard_0"].num_shards) == 1

    def test_priority_pairs_requires_mega_features(self):
        task = ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON)
        deps = task.requires()
        assert "mega_test" in deps
        assert "mega_train" in deps
        assert isinstance(deps["mega_test"], ExtractFeatures)
        assert str(deps["mega_test"].extractor_name) == "megadescriptor"

    def test_priority_pairs_no_train(self):
        task = ComputePriorityPairs(
            species="TexasHornedLizards", shortlist_B=20, **COMMON
        )
        deps = task.requires()
        assert "mega_test" in deps
        assert "mega_train" not in deps

    def test_shard_requires_features_and_calibration(self):
        task = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        deps = task.requires()
        assert "test" in deps
        assert "train" in deps
        assert "calibration" in deps
        assert "priority_pairs" in deps
        assert isinstance(deps["test"], ExtractFeatures)
        assert isinstance(deps["train"], ExtractFeatures)
        assert isinstance(deps["calibration"], FitExtractorCalibration)
        assert isinstance(deps["priority_pairs"], ComputePriorityPairs)
        assert str(deps["test"].extractor_name) == "sift"
        assert str(deps["calibration"].extractor_name) == "sift"

    def test_shard_propagates_params_to_calibration(self):
        task = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        cal = task.requires()["calibration"]
        assert int(cal.shortlist_B) == 20
        # Calibration shards are fixed at CAL_NUM_SHARDS, independent of scoring shards
        assert int(cal.num_shards) == ScoreExtractorShard.CAL_NUM_SHARDS

    def test_calibration_shards_decoupled_from_scoring_shards(self):
        """Changing num_shards should NOT change the calibration dependency."""
        task1 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=5,
            **COMMON,
        )
        task2 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=20,
            **COMMON,
        )
        cal1 = task1.requires()["calibration"]
        cal2 = task2.requires()["calibration"]
        # Same calibration task regardless of scoring shard count
        assert cal1.task_id == cal2.task_id
        assert int(cal1.num_shards) == ScoreExtractorShard.CAL_NUM_SHARDS
        assert int(cal2.num_shards) == ScoreExtractorShard.CAL_NUM_SHARDS

    def test_shard_no_train(self):
        task = ScoreExtractorShard(
            species="TexasHornedLizards",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=5,
            **COMMON,
        )
        deps = task.requires()
        assert "test" in deps
        assert "priority_pairs" in deps
        assert "train" not in deps
        assert "calibration" not in deps

    def test_extractor_scores_requires_shards(self):
        task = ComputeExtractorScores(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        deps = task.requires()
        assert len(deps) == 10
        for s in range(10):
            key = f"shard_{s}"
            assert key in deps
            assert isinstance(deps[key], ScoreExtractorShard)
            assert int(deps[key].shard) == s
            assert int(deps[key].num_shards) == 10
            assert str(deps[key].extractor_name) == "sift"

    def test_extractor_scores_single_shard_default(self):
        task = ComputeExtractorScores(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            **COMMON,
        )
        deps = task.requires()
        assert len(deps) == 1
        assert "shard_0" in deps
        assert int(deps["shard_0"].num_shards) == 1

    def test_fused_similarity_requires_all_extractor_scores(self):
        task = ComputeFusedSimilarity(species="LynxID2025", shortlist_B=20, **COMMON)
        deps = task.requires()
        for name in EXTRACTOR_NAMES:
            assert name in deps
            assert isinstance(deps[name], ComputeExtractorScores)
            assert str(deps[name].extractor_name) == name
        assert "mega_test_features" in deps
        assert "mega_train_features" in deps

    def test_fused_similarity_no_train(self):
        task = ComputeFusedSimilarity(
            species="TexasHornedLizards", shortlist_B=20, **COMMON
        )
        deps = task.requires()
        for name in EXTRACTOR_NAMES:
            assert name in deps
        assert "mega_test_features" in deps
        assert "mega_train_features" not in deps

    def test_fused_similarity_propagates_num_shards(self):
        task = ComputeFusedSimilarity(
            species="LynxID2025", shortlist_B=20, num_shards=10, **COMMON
        )
        deps = task.requires()
        for name in EXTRACTOR_NAMES:
            assert int(deps[name].num_shards) == 10

    def test_cluster_requires_similarity(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        deps = task.requires()
        assert "fused" in deps
        assert isinstance(deps["fused"], ComputeFusedSimilarity)
        assert int(deps["fused"].shortlist_B) == 20

    def test_cluster_propagates_num_shards(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        deps = task.requires()
        assert int(deps["fused"].num_shards) == 10

    def test_cluster_louvain_requires_extractors(self):
        task = GalleryMatchAndCluster(
            species="TexasHornedLizards",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=274,
            cluster_method="louvain",
            **COMMON,
        )
        deps = task.requires()
        assert "fused" in deps
        for name in EXTRACTOR_NAMES:
            key = f"extractor_{name}"
            assert key in deps
            assert isinstance(deps[key], ComputeExtractorScores)
            assert str(deps[key].extractor_name) == name

    def test_cluster_hdbscan_no_extractor_deps(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            cluster_method="hdbscan",
            **COMMON,
        )
        deps = task.requires()
        assert "fused" in deps
        assert not any(k.startswith("extractor_") for k in deps)

    def test_cluster_louvain_output_path(self):
        task = GalleryMatchAndCluster(
            species="TexasHornedLizards",
            threshold=0.5,
            shortlist_B=274,
            cluster_method="louvain",
            knn_k=15,
            louvain_resolution=1.0,
            **COMMON,
        )
        path = task.output().path
        assert "louvain_k15_r1.0" in path
        assert "mcs" not in path

    def test_merge_requires_all_species(self):
        task = MergeSubmission(threshold=0.5, min_cluster_size=2, **COMMON)
        deps = task.requires()
        expected = set(ALL_SPECIES)
        assert set(deps.keys()) == expected
        for sp, dep in deps.items():
            assert isinstance(dep, GalleryMatchAndCluster)
            assert str(dep.species) == sp

    def test_merge_custom_species_list(self):
        task = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            species_list=["LynxID2025", "TexasHornedLizards"],
            **COMMON,
        )
        deps = task.requires()
        assert set(deps.keys()) == {"LynxID2025", "TexasHornedLizards"}

    def test_merge_propagates_per_species_config(self):
        task = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            species_configs={
                "LynxID2025": {"shortlist_B": 20, "num_shards": 10},
                "TexasHornedLizards": {"shortlist_B": 274, "num_shards": 10},
            },
            **COMMON,
        )
        deps = task.requires()
        assert int(deps["LynxID2025"].shortlist_B) == 20
        assert int(deps["LynxID2025"].num_shards) == 10
        assert int(deps["TexasHornedLizards"].shortlist_B) == 274
        assert int(deps["TexasHornedLizards"].num_shards) == 10
        # Unconfigured species get defaults
        assert int(deps["SalamanderID2025"].shortlist_B) == 20
        assert int(deps["SalamanderID2025"].num_shards) == 1

    def test_merge_propagates_cluster_method(self):
        task = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            species_configs={
                "TexasHornedLizards": {
                    "shortlist_B": 274,
                    "num_shards": 10,
                    "cluster_method": "louvain",
                    "knn_k": 15,
                    "louvain_resolution": 1.0,
                },
                "LynxID2025": {"shortlist_B": 20, "num_shards": 10},
            },
            **COMMON,
        )
        deps = task.requires()
        assert str(deps["TexasHornedLizards"].cluster_method) == "louvain"
        assert int(deps["TexasHornedLizards"].knn_k) == 15
        assert str(deps["LynxID2025"].cluster_method) == "hdbscan"


class TestParameterPropagation:
    """Verify parameter changes only affect the right tasks."""

    def test_threshold_change_only_affects_cluster_output(self):
        task1 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.3,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        task2 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.7,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        # Same similarity dependency
        dep1 = task1.requires()["fused"]
        dep2 = task2.requires()["fused"]
        assert dep1.task_id == dep2.task_id
        # Different cluster outputs
        assert task1.output().path != task2.output().path

    def test_shortlist_B_propagates_to_similarity(self):
        task1 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=10,
            **COMMON,
        )
        task2 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=50,
            **COMMON,
        )
        dep1 = task1.requires()["fused"]
        dep2 = task2.requires()["fused"]
        # Different B → different similarity tasks
        assert dep1.task_id != dep2.task_id
        assert int(dep1.shortlist_B) == 10
        assert int(dep2.shortlist_B) == 50

    def test_min_cluster_size_only_affects_cluster(self):
        task1 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        task2 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=5,
            shortlist_B=20,
            **COMMON,
        )
        dep1 = task1.requires()["fused"]
        dep2 = task2.requires()["fused"]
        assert dep1.task_id == dep2.task_id
        assert task1.output().path != task2.output().path

    def test_num_shards_propagates_to_similarity(self):
        task1 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            num_shards=1,
            **COMMON,
        )
        task2 = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            num_shards=10,
            **COMMON,
        )
        dep1 = task1.requires()["fused"]
        dep2 = task2.requires()["fused"]
        # Different num_shards → different similarity tasks
        assert dep1.task_id != dep2.task_id
        assert int(dep1.num_shards) == 1
        assert int(dep2.num_shards) == 10

    def test_species_list_encoded_in_merge_task_id(self):
        """Changing species_list should produce a different task_id."""
        task1 = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            **COMMON,
        )
        task2 = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            species_list=["LynxID2025"],
            **COMMON,
        )
        assert task1.task_id != task2.task_id

    def test_shards_share_priority_pairs(self):
        """Different shards for the same extractor/species/B should share priority pairs."""
        task1 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        task2 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=5,
            num_shards=10,
            **COMMON,
        )
        pp1 = task1.requires()["priority_pairs"]
        pp2 = task2.requires()["priority_pairs"]
        assert pp1.task_id == pp2.task_id

    def test_different_extractors_share_priority_pairs(self):
        """Different extractors for the same species/B should share priority pairs."""
        task1 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        task2 = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="sift",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        pp1 = task1.requires()["priority_pairs"]
        pp2 = task2.requires()["priority_pairs"]
        assert pp1.task_id == pp2.task_id


class TestResourceDeclarations:
    """Verify GPU tasks declare resource requirements for Luigi scheduling."""

    def test_gpu_tasks_declare_gpu_resource(self):
        """ExtractFeatures and ScoreCalibrationShard and ScoreExtractorShard need GPU."""
        extract = ExtractFeatures(
            species="LynxID2025",
            extractor_name="megadescriptor",
            split="test",
            **COMMON,
        )
        cal_shard = ScoreCalibrationShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        score_shard = ScoreExtractorShard(
            species="LynxID2025",
            extractor_name="disk",
            shortlist_B=20,
            shard=0,
            num_shards=10,
            **COMMON,
        )
        assert extract.resources == {"gpu": 1}
        assert cal_shard.resources == {"gpu": 1}
        assert score_shard.resources == {"gpu": 1}

    def test_cpu_tasks_have_no_gpu_resource(self):
        """CPU-only tasks should not declare GPU resource."""
        calibrate = FitExtractorCalibration(
            species="LynxID2025", extractor_name="disk", **COMMON
        )
        priority = ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON)
        scorer = ComputeExtractorScores(
            species="LynxID2025", extractor_name="disk", shortlist_B=20, **COMMON
        )
        fused = ComputeFusedSimilarity(species="LynxID2025", shortlist_B=20, **COMMON)
        cluster = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        for task in [calibrate, priority, scorer, fused, cluster]:
            assert task.resources == {}


class TestShardIndices:
    """Verify CRC32-based shard assignment properties."""

    def test_all_indices_covered(self):
        """Every index appears in exactly one shard."""
        image_ids = [f"img_{i:04d}" for i in range(100)]
        num_shards = 10
        all_indices = set()
        for s in range(num_shards):
            indices = _shard_indices(image_ids, s, num_shards)
            assert len(set(indices) & all_indices) == 0, "overlap between shards"
            all_indices.update(indices.tolist())
        assert all_indices == set(range(100))

    def test_deterministic(self):
        """Same image_id always maps to the same shard."""
        image_ids = [f"img_{i:04d}" for i in range(50)]
        for s in range(5):
            a = _shard_indices(image_ids, s, 5)
            b = _shard_indices(image_ids, s, 5)
            np.testing.assert_array_equal(a, b)

    def test_single_shard_gets_all(self):
        """With num_shards=1, shard 0 gets everything."""
        image_ids = [f"img_{i}" for i in range(20)]
        indices = _shard_indices(image_ids, 0, 1)
        assert len(indices) == 20
        np.testing.assert_array_equal(indices, np.arange(20))

    def test_order_independent(self):
        """Shard assignment depends on image_id, not position."""
        ids_a = ["alpha", "beta", "gamma", "delta"]
        ids_b = ["delta", "gamma", "beta", "alpha"]
        # "alpha" should land in the same shard regardless of position
        for s in range(2):
            a_idx = _shard_indices(ids_a, s, 2)
            b_idx = _shard_indices(ids_b, s, 2)
            a_ids = {ids_a[i] for i in a_idx}
            b_ids = {ids_b[i] for i in b_idx}
            assert a_ids == b_ids


class TestMaskToPairs:
    """Verify _mask_to_pairs masks non-shortlisted cells to NaN."""

    def test_only_pairs_survive(self):
        """Non-shortlisted cells should be NaN after masking."""
        scores = np.ones((4, 5))
        pairs = [(0, 1), (1, 3), (2, 0)]
        result = _mask_to_pairs(scores.copy(), pairs)
        for i, j in pairs:
            assert result[i, j] == 1.0
        # All other cells should be NaN
        mask = np.full((4, 5), True)
        for i, j in pairs:
            mask[i, j] = False
        assert np.all(np.isnan(result[mask]))

    def test_empty_pairs(self):
        """With no pairs, everything should be NaN."""
        scores = np.ones((3, 3))
        result = _mask_to_pairs(scores.copy(), [])
        assert np.all(np.isnan(result))

    def test_preserves_original_values(self):
        """Shortlisted cells should keep their original values, including NaN."""
        scores = np.array([[0.5, 0.9], [np.nan, 0.3]])
        pairs = [(0, 0), (0, 1), (1, 0), (1, 1)]
        result = _mask_to_pairs(scores.copy(), pairs)
        assert result[0, 0] == 0.5
        assert result[0, 1] == 0.9
        assert np.isnan(result[1, 0])  # was NaN, stays NaN
        assert result[1, 1] == 0.3


class TestFuseScores:
    """Verify _fuse_scores normalizes and averages correctly."""

    def test_single_extractor(self):
        """Single extractor should be min-max normalized."""
        scores = np.array([[0.0, 100.0], [50.0, np.nan]])
        result = _fuse_scores([scores])
        assert result[0, 0] == 0.0
        assert result[0, 1] == 1.0
        assert result[1, 0] == 0.5
        assert result[1, 1] == -np.inf  # all-NaN -> -inf

    def test_mixed_scales(self):
        """Extractors at different scales should contribute equally after normalization."""
        # Extractor A: cosine-like (0 to 1)
        a = np.array([[0.0, 1.0], [0.5, np.nan]])
        # Extractor B: count-like (0 to 300)
        b = np.array([[0.0, 300.0], [150.0, np.nan]])
        result = _fuse_scores([a, b])
        # After normalization both are [0, 1, 0.5, nan] -- identical
        assert result[0, 0] == 0.0
        assert result[0, 1] == 1.0
        assert result[1, 0] == 0.5
        assert result[1, 1] == -np.inf

    def test_all_nan_extractor(self):
        """An all-NaN extractor should not affect the fusion result."""
        a = np.array([[0.0, 1.0], [0.5, 0.8]])
        b = np.full((2, 2), np.nan)
        result = _fuse_scores([a, b])
        # Only extractor A contributes
        assert result[0, 0] == 0.0
        assert result[0, 1] == 1.0

    def test_constant_extractor_passthrough(self):
        """Extractor with all-same finite values should pass through unchanged."""
        a = np.array([[5.0, 5.0], [5.0, 5.0]])
        result = _fuse_scores([a])
        # min == max, so no normalization; raw values passed through
        assert result[0, 0] == 5.0

    def test_negative_inf_for_all_nan_cells(self):
        """Cells that are NaN across all extractors should be -inf."""
        a = np.array([[1.0, np.nan], [np.nan, 0.0]])
        b = np.array([[0.5, np.nan], [np.nan, 0.5]])
        result = _fuse_scores([a, b])
        assert result[0, 1] == -np.inf
        assert result[1, 0] == -np.inf

    def test_backfill_replaces_all_nan_cells(self):
        """With backfill, all-NaN cells should use backfill instead of -inf."""
        a = np.array([[1.0, np.nan], [np.nan, 0.0]])
        b = np.array([[0.5, np.nan], [np.nan, 0.5]])
        backfill = np.array([[0.1, 0.2], [0.3, 0.4]])
        result = _fuse_scores([a, b], backfill=backfill)
        # Scored cells keep fused values
        assert result[0, 0] != 0.2  # has real scores, not backfill
        assert result[1, 1] != 0.4
        # All-NaN cells get backfill
        assert result[0, 1] == 0.2
        assert result[1, 0] == 0.3

    def test_calibrated_skips_minmax(self):
        """Calibrated mode averages probabilities directly without normalization."""
        # Two extractors already on P(match) scale
        a = np.array([[0.2, 0.8], [0.1, np.nan]])
        b = np.array([[0.4, 0.6], [0.3, np.nan]])
        result = _fuse_scores([a, b], calibrated=True)
        # Direct average, no min-max distortion
        np.testing.assert_almost_equal(result[0, 0], 0.3)
        np.testing.assert_almost_equal(result[0, 1], 0.7)
        np.testing.assert_almost_equal(result[1, 0], 0.2)

    def test_uncalibrated_applies_minmax(self):
        """Uncalibrated mode (default) normalizes before averaging."""
        # Cosine-like (0-1) and count-like (0-300)
        a = np.array([[0.0, 1.0], [0.5, 0.5]])
        b = np.array([[0.0, 300.0], [150.0, 150.0]])
        result = _fuse_scores([a, b], calibrated=False)
        # After min-max both become [0, 1, 0.5, 0.5], so average = same
        np.testing.assert_almost_equal(result[0, 0], 0.0)
        np.testing.assert_almost_equal(result[0, 1], 1.0)
        np.testing.assert_almost_equal(result[1, 0], 0.5)
