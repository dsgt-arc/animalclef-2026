"""Per-extractor calibration fitting task"""

import pickle
import zlib
import luigi
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset
from wildlife_tools.similarity.calibration import IsotonicCalibration

from .base import BaseTask
from .extract import ExtractFeatures
from .builders import build_matcher

import pickle
import zlib
import luigi
import numpy as np
from pathlib import Path
from wildlife_tools.data.dataset import FeatureDataset
from wildlife_tools.similarity.calibration import IsotonicCalibration

from .base import BaseTask
from .extract import ExtractFeatures
from .builders import build_matcher

def _slice_feature_dataset(fd, mask):
    """Slice FeatureDataset by boolean mask array"""
    indices = np.where(mask)[0]
    feat = [fd.features[i] for i in indices] if isinstance(fd.features, list) else fd.features[indices]
    return FeatureDataset(
        features=feat,
        metadata=fd.metadata.iloc[indices].reset_index(drop=True),
        col_label=fd.col_label,
        load_label=fd.load_label,
    )

def _split_cal_val(train_fd):
    """
    Split train FeatureDataset into cal (80%) and val (20%) by stratified image sampling

    Splits images within each identity so both halves share identities,
    ensuring positive matches (same-identity pairs) exist across splits

    Identities with only 1 image go entirely to cal. This is intentional:
    singletons cannot contribute positive pairs in val (no second image to
    match), so they are only useful as gallery candidates in the cal set.
    Identities with 2 images get 1 in each split (max(1, int(0.8*2)) = 1).
    """
    rng = np.random.default_rng(42)
    cal_idx, val_idx = [], []

    for _, group in train_fd.metadata.groupby("identity"):
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        split = max(1, int(0.8 * len(idx)))
        cal_idx.extend(idx[:split])
        val_idx.extend(idx[split:])

    # Helper converts index list -> boolean mask
    def get_mask(idx_list):
        mask = np.zeros(len(train_fd.metadata), dtype=bool)
        mask[idx_list] = True
        return mask

    return _slice_feature_dataset(train_fd, get_mask(cal_idx)), \
           _slice_feature_dataset(train_fd, get_mask(val_idx))

def _shard_indices(image_ids, shard, num_shards):
    """Return sorted row indices assigned to this shard via CRC32 hashing"""
    return np.array([
        i for i, iid in enumerate(image_ids)
        if zlib.crc32(str(iid).encode()) % num_shards == shard
    ], dtype=np.intp)

def _get_priority_pairs(scores, B):
    """Get top-B pairs per query from similarity matrix"""
    # Using a list comprehension for a tighter loop
    return [(i, int(j)) for i in range(scores.shape[0]) for j in np.argsort(scores[i])[-B:]]

class ScoreCalibrationShard(BaseTask):
    """
    Score a shard of val queries against the full cal set for calibration
    
    Uses megadescriptor cosine similarity to shortlist top-B pairs, then
    scores with target extractor's LightGlue matcher. Saves row indices,
    scores, and identity-match hits for downstream isotonic fitting
    """
    resources = {"gpu": 1}
    extractor_name = luigi.Parameter()
    shortlist_B = luigi.IntParameter(default=20)
    shard = luigi.IntParameter()
    num_shards = luigi.IntParameter(default=1)

    def requires(self):
        opts = {"species": self.species, "data_root": self.data_root, 
                "artifact_root": self.artifact_root, "split": "train"}
        return {
            "train": ExtractFeatures(extractor_name=self.extractor_name, **opts),
            "mega_train": ExtractFeatures(extractor_name="megadescriptor", **opts),
        }

    def output(self):
        return self.output_path("calibration", "shards", 
                                f"{self.extractor_name}_B{self.shortlist_B}_s{self.shard}of{self.num_shards}.npz")

    def run(self):
        # Setup output
        self.output().path.parent.mkdir(parents=True, exist_ok=True)

        # Load and split
        train_fd = FeatureDataset.from_file(self.input()["train"].path)
        mega_fd = FeatureDataset.from_file(self.input()["mega_train"].path)
        cal_fd, val_fd = _split_cal_val(train_fd)
        m_cal_fd, m_val_fd = _split_cal_val(mega_fd)

        # Sharding
        indices = _shard_indices(val_fd.metadata["image_id"].values, self.shard, self.num_shards)
        shard_set = set(indices)

        # Shortlist and Score
        p_scores = build_matcher("megadescriptor")(m_val_fd, m_cal_fd)
        shard_pairs = [(i, j) for i, j in _get_priority_pairs(p_scores, self.shortlist_B) if i in shard_set]
        scores = build_matcher(self.extractor_name)(val_fd, cal_fd, pairs=shard_pairs)

        # Identity-match
        v_labels, c_labels = val_fd.metadata["identity"].values, cal_fd.metadata["identity"].values
        hits = v_labels[indices, None] == c_labels[None, :]

        np.savez(self.output().path, indices=indices, scores=scores[indices], hits=hits)

class FitExtractorCalibration(BaseTask):
    """
    Assemble calibration shards and fit isotonic calibration
    
    CPU-only task: loads shard .npz files, fits isotonic regression on
    non-NaN (shortlisted) score/hit pairs
    """
    extractor_name = luigi.Parameter()
    shortlist_B = luigi.IntParameter(default=20)
    num_shards = luigi.IntParameter(default=1)

    def requires(self):
        return {f"shard_{s}": ScoreCalibrationShard(
            species=self.species, data_root=self.data_root, artifact_root=self.artifact_root,
            extractor_name=self.extractor_name, shortlist_B=self.shortlist_B,
            shard=s, num_shards=self.num_shards
        ) for s in range(self.num_shards)}

    def output(self):
        return self.output_path("calibration", f"{self.extractor_name}_B{self.shortlist_B}_ns{self.num_shards}.pkl")

    def run(self):
        if not self.has_train:
            raise ValueError(f"{self.species} has no training data")

        all_scores, all_hits = [], []
        for inp in self.input().values():
            data = np.load(inp.path)
            s, h = data["scores"].flatten(), data["hits"].flatten()
            mask = ~np.isnan(s)
            all_scores.append(s[mask])
            all_hits.append(h[mask])

        calibration = IsotonicCalibration().fit(np.concatenate(all_scores), 
                                                np.concatenate(all_hits).astype(float))

        self.output().path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output().path, "wb") as f:
            pickle.dump(calibration, f)