"""Tests for Luigi task graph structure and output paths (no GPU required)."""

from wildfusion_pipeline.tasks.base import (
    ALL_SPECIES,
    SPECIES_WITH_TRAIN,
    EXTRACTOR_NAMES,
)
from wildfusion_pipeline.tasks.extract import ExtractFeatures
from wildfusion_pipeline.tasks.calibrate import FitExtractorCalibration
from wildfusion_pipeline.tasks.similarity import (
    ComputePriorityPairs,
    ComputeExtractorScores,
    ComputeFusedSimilarity,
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

    def test_calibration_output(self):
        task = FitExtractorCalibration(
            species="LynxID2025", extractor_name="megadescriptor", **COMMON
        )
        path = task.output().path
        assert "LynxID2025" in path
        assert "calibration/megadescriptor.pkl" in path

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

    def test_extractor_scores_output(self):
        task = ComputeExtractorScores(
            species="LynxID2025", extractor_name="disk", shortlist_B=20, **COMMON
        )
        outputs = task.output()
        assert "disk_test_test_B20.npy" in outputs["test_test"].path
        assert "disk_test_train_B20.npy" in outputs["test_train"].path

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
        assert "fused_test_test_B20.npy" in outputs["test_test"].path
        assert "fused_test_train_B20.npy" in outputs["test_train"].path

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
        assert "results/submission_t0.5_mcs2_B20.csv" in path

    def test_cluster_output_different_params(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.3,
            min_cluster_size=5,
            shortlist_B=20,
            **COMMON,
        )
        path = task.output().path
        assert "submission_t0.3_mcs5_B20.csv" in path

    def test_merge_output(self):
        task = MergeSubmission(
            threshold=0.5, min_cluster_size=2, shortlist_B=20, **COMMON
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

    def test_calibration_requires_single_train_extractor(self):
        task = FitExtractorCalibration(
            species="LynxID2025", extractor_name="disk", **COMMON
        )
        dep = task.requires()
        assert isinstance(dep, ExtractFeatures)
        assert str(dep.split) == "train"
        assert str(dep.extractor_name) == "disk"
        assert str(dep.species) == "LynxID2025"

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

    def test_extractor_scores_requires_features_and_calibration(self):
        task = ComputeExtractorScores(
            species="LynxID2025", extractor_name="sift", shortlist_B=20, **COMMON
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

    def test_extractor_scores_no_train(self):
        task = ComputeExtractorScores(
            species="TexasHornedLizards",
            extractor_name="sift",
            shortlist_B=20,
            **COMMON,
        )
        deps = task.requires()
        assert "test" in deps
        assert "priority_pairs" in deps
        assert "train" not in deps
        assert "calibration" not in deps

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

    def test_cluster_requires_similarity(self):
        task = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        dep = task.requires()
        assert isinstance(dep, ComputeFusedSimilarity)
        assert int(dep.shortlist_B) == 20

    def test_merge_requires_all_species(self):
        task = MergeSubmission(
            threshold=0.5, min_cluster_size=2, shortlist_B=20, **COMMON
        )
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
            shortlist_B=20,
            species_list=["LynxID2025", "TexasHornedLizards"],
            **COMMON,
        )
        deps = task.requires()
        assert set(deps.keys()) == {"LynxID2025", "TexasHornedLizards"}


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
        dep1 = task1.requires()
        dep2 = task2.requires()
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
        dep1 = task1.requires()
        dep2 = task2.requires()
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
        dep1 = task1.requires()
        dep2 = task2.requires()
        assert dep1.task_id == dep2.task_id
        assert task1.output().path != task2.output().path

    def test_species_list_encoded_in_merge_task_id(self):
        """Changing species_list should produce a different task_id."""
        task1 = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        task2 = MergeSubmission(
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            species_list=["LynxID2025"],
            **COMMON,
        )
        assert task1.task_id != task2.task_id

    def test_extractor_scores_share_priority_pairs(self):
        """Different extractors for the same species/B should share priority pairs."""
        task1 = ComputeExtractorScores(
            species="LynxID2025", extractor_name="disk", shortlist_B=20, **COMMON
        )
        task2 = ComputeExtractorScores(
            species="LynxID2025", extractor_name="sift", shortlist_B=20, **COMMON
        )
        pp1 = task1.requires()["priority_pairs"]
        pp2 = task2.requires()["priority_pairs"]
        assert pp1.task_id == pp2.task_id


class TestResourceDeclarations:
    """Verify GPU tasks declare resource requirements for Luigi scheduling."""

    def test_gpu_tasks_declare_gpu_resource(self):
        """ExtractFeatures and ComputeExtractorScores need GPU serialization."""
        extract = ExtractFeatures(
            species="LynxID2025",
            extractor_name="megadescriptor",
            split="test",
            **COMMON,
        )
        scorer = ComputeExtractorScores(
            species="LynxID2025", extractor_name="disk", shortlist_B=20, **COMMON
        )
        assert extract.resources == {"gpu": 1}
        assert scorer.resources == {"gpu": 1}

    def test_cpu_tasks_have_no_gpu_resource(self):
        """CPU-only tasks should not declare GPU resource."""
        calibrate = FitExtractorCalibration(
            species="LynxID2025", extractor_name="disk", **COMMON
        )
        priority = ComputePriorityPairs(species="LynxID2025", shortlist_B=20, **COMMON)
        fused = ComputeFusedSimilarity(species="LynxID2025", shortlist_B=20, **COMMON)
        cluster = GalleryMatchAndCluster(
            species="LynxID2025",
            threshold=0.5,
            min_cluster_size=2,
            shortlist_B=20,
            **COMMON,
        )
        for task in [calibrate, priority, fused, cluster]:
            assert task.resources == {}
