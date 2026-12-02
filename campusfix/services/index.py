"""Glue between stored complaints, the embedding cache and the encoder."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from campusfix.services.db import Storage
from campusfix.services.matching import Candidate
from campusfix.services.ml import Encoder, complaint_text, l2_normalize, text_hash


def embed_candidates(
    storage: Storage, encoder: Encoder, model_name: str, candidates: Sequence[Candidate]
) -> np.ndarray:
    """Return one unit vector per candidate, encoding only rows missing from the cache.

    The cache key includes a hash of the embedded text, so an edited complaint is
    re-encoded instead of reusing a stale vector.
    """
    if not candidates:
        return np.zeros((0, 0), dtype=np.float32)
    texts = [complaint_text(c.title, c.description) for c in candidates]
    hashes = [text_hash(t) for t in texts]
    cached = storage.load_embeddings([c.public_id for c in candidates], model_name)

    vectors: list[np.ndarray | None] = []
    missing_idx: list[int] = []
    for i, c in enumerate(candidates):
        hit = cached.get(c.public_id)
        if hit is not None and hit[0] == hashes[i]:
            vectors.append(hit[1])
        else:
            vectors.append(None)
            missing_idx.append(i)

    if missing_idx:
        fresh = encoder.encode([texts[i] for i in missing_idx])
        to_save = []
        for k, i in enumerate(missing_idx):
            vectors[i] = fresh[k]
            to_save.append((candidates[i].public_id, hashes[i], fresh[k]))
        storage.save_embeddings(to_save, model_name)

    return l2_normalize(np.vstack(vectors))
