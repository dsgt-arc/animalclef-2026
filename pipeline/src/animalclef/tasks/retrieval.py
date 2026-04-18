"""GPU top-K retrieval and symmetric / directed pair enumeration.

Stage 2 of the DAG. Turns per-image global embeddings into per-pair
candidate lists for both the test-test (discovery) and test-train (gallery
lookup) collections.

::

    ExtractGlobalFeatures(test)  ──┐
                                   ├──► TopKRetrieval(backbone)
    ExtractGlobalFeatures(train) ──┘           │
                       (if has_train)          │
                                               ▼
                                  {species}/retrieval/knn_{backbone}.npz
                                   arrays: tt_idx, tt_sim, [tg_idx, tg_sim]
                                               │
                                               ▼
                                     matching.RunLocalMatching

Collections
-----------
- ``tt`` = test-test (symmetric; ``unique_sym_pairs``; used to find
  discovery components).
- ``tg`` = test-gallery (asymmetric; ``directed_pairs``; used to attach
  discovery components to known training identities in
  ``clustering.attach_components_to_known``).

CPU vs GPU
----------
``build_neighbor_sets``, ``unique_sym_pairs``, ``directed_pairs`` are pure
numpy and unit-tested. ``topk_search_gpu`` needs CUDA (tested only under
``pytest -m gpu``).
"""

from __future__ import annotations

from typing import List, Set, Tuple

import luigi
import numpy as np
import torch

from ..timing import timed_event
from .base import BaseTask, atomic_write_path
from .features import ExtractGlobalFeatures


def build_neighbor_sets(knn_idx: np.ndarray) -> List[Set[int]]:
    """Each row of kNN indices -> a set of neighbour IDs."""
    return [set(map(int, row.tolist())) for row in knn_idx]


def unique_sym_pairs(
    knn_idx: np.ndarray, knn_sim: np.ndarray
) -> List[Tuple[int, int, float, int]]:
    """Collect deduplicated ``(i, j, sim, rank)`` pairs with ``i < j``.

    Each pair is kept once even if it appears as ``j`` in ``row i`` and as
    ``i`` in ``row j``. ``rank`` is the rank that produced the pair (i.e. the
    first time it was emitted, ordered by ``i`` then ``rank``).
    """
    seen: Set[Tuple[int, int]] = set()
    pairs: List[Tuple[int, int, float, int]] = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            j = int(j)
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b, float(knn_sim[i, rank]), rank))
    return pairs


def directed_pairs(
    knn_idx: np.ndarray, knn_sim: np.ndarray
) -> List[Tuple[int, int, float, int]]:
    """Return every ``(i, j, sim, rank)`` without deduplication.

    Used for query/gallery retrieval where ``i`` is a test image and ``j`` is a
    train-gallery image (asymmetric collection).
    """
    pairs: List[Tuple[int, int, float, int]] = []
    for i, row in enumerate(knn_idx):
        for rank, j in enumerate(row):
            pairs.append((i, int(j), float(knn_sim[i, rank]), rank))
    return pairs


def topk_search_gpu(
    query_feats,
    gallery_feats,
    k: int,
    exclude_self: bool = False,
    same_collection: bool = False,
    chunk_size: int = 4096,
    device=None,
):
    """GPU cosine top-K search (torch.matmul + torch.topk in chunks).

    Competitive with FAISS at this scale (~15K images) and avoids an extra
    compiled dependency.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_query = int(query_feats.shape[0])
    n_gallery = int(gallery_feats.shape[0])
    if n_query == 0 or n_gallery == 0 or k <= 0:
        return (
            np.empty((n_query, 0), dtype=np.int32),
            np.empty((n_query, 0), dtype=np.float32),
        )

    effective_k = n_gallery - 1 if exclude_self and same_collection else n_gallery
    effective_k = min(k, effective_k)
    if effective_k <= 0:
        return (
            np.empty((n_query, 0), dtype=np.int32),
            np.empty((n_query, 0), dtype=np.float32),
        )

    gallery = gallery_feats.to(device, dtype=torch.float32, non_blocking=True)
    gallery_t = gallery.t().contiguous()

    idx_chunks: List[np.ndarray] = []
    sim_chunks: List[np.ndarray] = []
    with torch.inference_mode():
        # Process in chunks to avoid OOM on the full (n_query x n_gallery) matrix.
        for start in range(0, n_query, chunk_size):
            end = min(n_query, start + chunk_size)
            q = query_feats[start:end].to(
                device, dtype=torch.float32, non_blocking=True
            )
            sims = q @ gallery_t
            if exclude_self and same_collection:
                local_rows = torch.arange(end - start, device=sims.device)
                global_cols = torch.arange(start, end, device=sims.device)
                sims[local_rows, global_cols] = -1e9

            vals, idx = torch.topk(
                sims, k=effective_k, dim=1, largest=True, sorted=True
            )
            idx_chunks.append(idx.cpu().numpy().astype(np.int32, copy=False))
            sim_chunks.append(vals.cpu().numpy().astype(np.float32, copy=False))

    return np.concatenate(idx_chunks, axis=0), np.concatenate(sim_chunks, axis=0)


class TopKRetrieval(BaseTask):
    """Run GPU top-K retrieval for one species; write ``retrieval/knn.npz``.

    Phase B: ``run()`` will load cached global features, call
    ``topk_search_gpu`` for both test-test and (if the species has train)
    test-train, and persist both index + similarity arrays.
    """

    backbone = luigi.Parameter()
    retrieval_k_test = luigi.IntParameter()
    retrieval_k_train = luigi.IntParameter(default=0)

    resources = {"gpu": 1}

    def requires(self):
        reqs = {
            "test_feats": ExtractGlobalFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
                backbone=self.backbone,
                split="test",
            )
        }
        if self.has_train and int(self.retrieval_k_train) > 0:
            reqs["train_feats"] = ExtractGlobalFeatures(
                species=self.species,
                data_root=self.data_root,
                artifact_root=self.artifact_root,
                config_path=self.config_path,
                limit=self.limit,
                backbone=self.backbone,
                split="train",
            )
        return reqs

    def output(self):
        return self.output_path("retrieval", f"knn_{self.backbone}.npz")

    def run(self):
        reqs = self.requires()
        test_payload = torch.load(reqs["test_feats"].output().path, weights_only=False)
        test_feats = test_payload["features"]

        with timed_event(
            "topk_retrieval_tt",
            species=str(self.species),
            backbone=str(self.backbone),
            n_test=int(test_feats.shape[0]),
            k=int(self.retrieval_k_test),
        ):
            tt_idx, tt_sim = topk_search_gpu(
                test_feats,
                test_feats,
                k=int(self.retrieval_k_test),
                exclude_self=True,
                same_collection=True,
            )

        arrays = {"tt_idx": tt_idx, "tt_sim": tt_sim}
        if "train_feats" in reqs:
            train_payload = torch.load(
                reqs["train_feats"].output().path, weights_only=False
            )
            train_feats = train_payload["features"]
            with timed_event(
                "topk_retrieval_tg",
                species=str(self.species),
                backbone=str(self.backbone),
                n_test=int(test_feats.shape[0]),
                n_train=int(train_feats.shape[0]),
                k=int(self.retrieval_k_train),
            ):
                tg_idx, tg_sim = topk_search_gpu(
                    test_feats,
                    train_feats,
                    k=int(self.retrieval_k_train),
                    exclude_self=False,
                    same_collection=False,
                )
            arrays["tg_idx"] = tg_idx
            arrays["tg_sim"] = tg_sim

        with atomic_write_path(self.output().path) as tmp_path:
            # np.savez_compressed appends ".npz" when given a string path,
            # so pass an open file handle to keep the exact tmp path.
            with open(tmp_path, "wb") as f:
                np.savez_compressed(f, **arrays)
