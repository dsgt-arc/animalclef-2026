"""Tests for Luigi task graph wiring and output paths (no GPU)."""

from __future__ import annotations

from animalclef.tasks.base import (
    ALL_SPECIES,
    BACKBONE_NAMES,
    SPECIES_WITH_TRAIN,
)
from animalclef.tasks.calibration import FitPairModel, ScorePairs
from animalclef.tasks.clustering import ClusterSpecies
from animalclef.tasks.features import ExtractGlobalFeatures
from animalclef.tasks.matching import RunLocalMatching
from animalclef.tasks.preprocessing import (
    BuildSpeciesCanonical,
    PreprocessSplitImages,
)
from animalclef.tasks.retrieval import TopKRetrieval
from animalclef.tasks.submission import BuildSpeciesSubmission, MergeSubmission


COMMON = dict(data_root="/fake/data", artifact_root="/fake/artifacts")


class TestConstants:
    def test_all_species_covers_competition(self):
        assert set(ALL_SPECIES) == {
            "LynxID2025",
            "SalamanderID2025",
            "SeaTurtleID2022",
            "TexasHornedLizards",
        }

    def test_species_with_train_excludes_lizards(self):
        assert "TexasHornedLizards" not in SPECIES_WITH_TRAIN

    def test_backbone_names(self):
        assert set(BACKBONE_NAMES) == {"miewid", "megadescriptor"}


class TestOutputPaths:
    def test_extract_global_features_path(self):
        task = ExtractGlobalFeatures(
            species="LynxID2025", backbone="miewid", split="test", **COMMON
        )
        assert "LynxID2025/features/miewid_test.pt" in task.output().path

    def test_extract_global_features_train_path(self):
        task = ExtractGlobalFeatures(
            species="SeaTurtleID2022",
            backbone="megadescriptor",
            split="train",
            **COMMON,
        )
        assert "SeaTurtleID2022/features/megadescriptor_train.pt" in task.output().path

    def test_topk_retrieval_path(self):
        task = TopKRetrieval(
            species="SalamanderID2025",
            backbone="miewid",
            retrieval_k_test=60,
            retrieval_k_train=30,
            **COMMON,
        )
        assert "SalamanderID2025/retrieval/knn_miewid.npz" in task.output().path

    def test_fit_pair_model_outputs(self):
        task = FitPairModel(data_root="/fake/data", artifact_root="/fake/artifacts")
        outs = task.output()
        assert outs["model"].path == "/fake/artifacts/pair_model/pair_model.pkl"
        assert outs["iso_map"].path == "/fake/artifacts/pair_model/iso_map.pkl"

    def test_cluster_species_outputs(self):
        task = ClusterSpecies(species="LynxID2025", **COMMON)
        outs = task.output()
        assert "clustering/labels.npy" in outs["labels"].path
        assert "clustering/comp_attach.json" in outs["attach"].path

    def test_build_species_submission_output(self):
        task = BuildSpeciesSubmission(species="LynxID2025", **COMMON)
        assert "submission/species_submission.csv" in task.output().path

    def test_merge_submission_output(self):
        task = MergeSubmission(data_root="/fake/data", artifact_root="/fake/artifacts")
        assert task.output().path == "/fake/artifacts/submission.csv"


class TestWiring:
    def test_cluster_species_requires_score_pairs(self):
        task = ClusterSpecies(species="LynxID2025", **COMMON)
        req = task.requires()
        assert isinstance(req, ScorePairs)

    def test_build_species_submission_requires_cluster(self):
        task = BuildSpeciesSubmission(species="LynxID2025", **COMMON)
        assert isinstance(task.requires(), ClusterSpecies)

    def test_merge_submission_requires_all_species(self):
        task = MergeSubmission(data_root="/fake/data", artifact_root="/fake/artifacts")
        reqs = task.requires()
        assert len(reqs) == len(ALL_SPECIES)
        assert {r.species for r in reqs} == set(ALL_SPECIES)

    def test_topk_retrieval_requires_features_for_species_with_train(self):
        task = TopKRetrieval(
            species="LynxID2025",
            backbone="miewid",
            retrieval_k_test=40,
            retrieval_k_train=30,
            **COMMON,
        )
        reqs = task.requires()
        assert "test_feats" in reqs
        assert "train_feats" in reqs

    def test_topk_retrieval_skips_train_for_lizards(self):
        task = TopKRetrieval(
            species="TexasHornedLizards",
            backbone="miewid",
            retrieval_k_test=60,
            retrieval_k_train=0,
            **COMMON,
        )
        reqs = task.requires()
        assert "test_feats" in reqs
        assert "train_feats" not in reqs

    def test_extract_global_features_requires_preprocess_when_configured(
        self, tmp_path
    ):
        cfg_path = tmp_path / "species_config.yaml"
        cfg_path.write_text(
            "species:\n"
            "  SeaTurtleID2022:\n"
            "    preprocess_steps:\n"
            "      - op: upscale\n"
            "        min_shorter_side: 128\n"
        )
        task = ExtractGlobalFeatures(
            species="SeaTurtleID2022",
            backbone="megadescriptor",
            split="test",
            config_path=str(cfg_path),
            **COMMON,
        )
        req = task.requires()
        assert isinstance(req, PreprocessSplitImages)
        assert req.split == "test"

    def test_run_local_matching_requires_preprocess_manifests_when_configured(
        self, tmp_path
    ):
        cfg_path = tmp_path / "species_config.yaml"
        cfg_path.write_text(
            "species:\n"
            "  SeaTurtleID2022:\n"
            "    preprocess_steps:\n"
            "      - op: upscale\n"
            "        min_shorter_side: 128\n"
        )
        task = RunLocalMatching(
            species="SeaTurtleID2022",
            config_path=str(cfg_path),
            **COMMON,
        )
        reqs = task.requires()
        assert isinstance(reqs, dict)
        assert isinstance(reqs["retrieval"], TopKRetrieval)
        assert isinstance(reqs["preprocess_test"], PreprocessSplitImages)
        assert isinstance(reqs["preprocess_train"], PreprocessSplitImages)

    def test_preprocess_split_requires_canonical_mesh_when_canonical_uv_active(
        self, tmp_path
    ):
        cfg_path = tmp_path / "species_config.yaml"
        cfg_path.write_text(
            "species:\n"
            "  LynxID2025:\n"
            "    preprocess_steps:\n"
            "      - op: fauna_canonical_uv\n"
            "        texture_resolution: 512\n"
        )
        task = PreprocessSplitImages(
            species="LynxID2025",
            config_path=str(cfg_path),
            split="test",
            **COMMON,
        )
        reqs = task.requires()
        assert isinstance(reqs, dict)
        assert isinstance(reqs["canonical_mesh"], BuildSpeciesCanonical)
        # Both splits must depend on the same single consensus mesh.
        train_task = PreprocessSplitImages(
            species="LynxID2025",
            config_path=str(cfg_path),
            split="train",
            **COMMON,
        )
        train_reqs = train_task.requires()
        assert (
            train_reqs["canonical_mesh"].output().path
            == reqs["canonical_mesh"].output().path
        )

    def test_preprocess_split_no_canonical_dep_for_drct_only(self, tmp_path):
        cfg_path = tmp_path / "species_config.yaml"
        cfg_path.write_text(
            "species:\n"
            "  SeaTurtleID2022:\n"
            "    preprocess_steps:\n"
            "      - op: drct_upscale\n"
            "        min_shorter_side: 128\n"
        )
        task = PreprocessSplitImages(
            species="SeaTurtleID2022",
            config_path=str(cfg_path),
            split="test",
            **COMMON,
        )
        reqs = task.requires()
        # No canonical mesh dependency when canonical_uv is not configured.
        assert reqs == {}

    def test_build_species_canonical_output_path(self):
        task = BuildSpeciesCanonical(species="LynxID2025", **COMMON)
        assert task.output().path.endswith("LynxID2025/preprocess/canonical_mesh.pt")


class TestGPUResources:
    def test_gpu_tasks_reserve_gpu(self):
        task = ExtractGlobalFeatures(
            species="LynxID2025", backbone="miewid", split="test", **COMMON
        )
        assert task.resources == {"gpu": 1}

    def test_topk_reserves_gpu(self):
        task = TopKRetrieval(
            species="LynxID2025",
            backbone="miewid",
            retrieval_k_test=40,
            **COMMON,
        )
        assert task.resources == {"gpu": 1}

    def test_run_local_matching_reserves_gpu(self):
        task = RunLocalMatching(species="LynxID2025", **COMMON)
        assert task.resources == {"gpu": 1}

    def test_cpu_only_tasks_do_not_reserve_gpu(self):
        task = ClusterSpecies(species="LynxID2025", **COMMON)
        # Default luigi.Task has empty resources dict.
        assert task.resources == {}


class TestBaseTask:
    def test_has_train_true_for_sea_turtle(self):
        task = ExtractGlobalFeatures(
            species="SeaTurtleID2022", backbone="megadescriptor", split="test", **COMMON
        )
        assert task.has_train is True

    def test_has_train_false_for_lizards(self):
        task = ExtractGlobalFeatures(
            species="TexasHornedLizards", backbone="miewid", split="test", **COMMON
        )
        assert task.has_train is False


class TestSpeciesDispatch:
    def test_lizards_dispatch_to_lizard_submission(self):
        from animalclef.species.base import get_species_task
        from animalclef.species.lizard import LizardBuildSubmission

        task = get_species_task(
            species="TexasHornedLizards",
            data_root="/fake/data",
            artifact_root="/fake/artifacts",
            config_path="",
            cfg={},
        )
        assert isinstance(task, LizardBuildSubmission)

    def test_lizard_clustering_subclasses_generic(self):
        from animalclef.species.lizard import LizardClusterSpecies

        task = LizardClusterSpecies(species="TexasHornedLizards", **COMMON)
        assert isinstance(task, ClusterSpecies)

    def test_salamander_dispatch(self):
        from animalclef.species.base import get_species_task
        from animalclef.species.salamander import SalamanderBuildSubmission

        task = get_species_task(
            species="SalamanderID2025",
            data_root="/fake/data",
            artifact_root="/fake/artifacts",
            config_path="",
            cfg={},
        )
        assert isinstance(task, SalamanderBuildSubmission)

    def test_lynx_dispatch(self):
        from animalclef.species.base import get_species_task
        from animalclef.species.lynx import LynxBuildSubmission

        task = get_species_task(
            species="LynxID2025",
            data_root="/fake/data",
            artifact_root="/fake/artifacts",
            config_path="",
            cfg={},
        )
        assert isinstance(task, LynxBuildSubmission)

    def test_unknown_species_dispatch(self):
        from animalclef.species.base import get_species_task

        task = get_species_task(
            species="UnknownSpecies",
            data_root="/fake/data",
            artifact_root="/fake/artifacts",
            config_path="",
            cfg={},
        )
        assert isinstance(task, BuildSpeciesSubmission)
