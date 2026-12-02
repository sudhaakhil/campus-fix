"""Sentence-embedding service and similarity maths.

The only model used is a pretrained Sentence-Transformer
(`sentence-transformers/all-MiniLM-L6-v2`, 384-dimensional output).
It is used *only* to turn text into vectors; similarity is plain cosine
similarity computed with NumPy. The model is not fine-tuned and does not
predict categories, urgency or anything else.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np


class Encoder(Protocol):
    """Anything that maps a list of strings to a 2-D float array (n, dim)."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return row-wise unit vectors. Zero rows stay zero instead of becoming NaN."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity between every row of `a` and every row of `b`.

    cos(u, v) = (u . v) / (|u| |v|). After L2 normalisation |u| = |v| = 1,
    so the cosine is just the dot product, and the whole matrix is a @ b.T.
    """
    a_n = l2_normalize(a)
    b_n = l2_normalize(b)
    sims = a_n @ b_n.T
    # Floating-point error can push values a hair outside [-1, 1].
    return np.clip(sims, -1.0, 1.0)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    return float(cosine_similarity_matrix(u, v)[0, 0])


def complaint_text(title: str, description: str) -> str:
    """The exact text that gets embedded for a complaint."""
    title = (title or "").strip()
    description = (description or "").strip()
    if title and description:
        return f"{title}. {description}"
    return title or description


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class ModelInfo:
    name: str
    dimension: int
    load_seconds: float
    device: str


class EmbeddingService:
    """Thin wrapper around a SentenceTransformer that always returns unit vectors."""

    def __init__(self, model_name: str):
        # Imported lazily so the rest of the app (and the unit tests) do not need torch.
        from sentence_transformers import SentenceTransformer

        start = time.perf_counter()
        self._model = SentenceTransformer(model_name, device="cpu")
        elapsed = time.perf_counter() - start
        get_dim = getattr(self._model, "get_embedding_dimension", None) or             self._model.get_sentence_embedding_dimension  # renamed in newer sentence-transformers
        dim = get_dim()
        self.info = ModelInfo(name=model_name, dimension=int(dim), load_seconds=elapsed, device="cpu")

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.info.dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        # normalize_embeddings already gives unit vectors; re-normalising is a cheap safety net.
        return l2_normalize(vectors)


def try_load_embedding_service(model_name: str) -> tuple[EmbeddingService | None, str | None]:
    """Load the model, returning (service, None) or (None, human-readable error)."""
    try:
        return EmbeddingService(model_name), None
    except Exception as exc:  # network failure, missing package, corrupt cache, ...
        return None, f"{type(exc).__name__}: {exc}"
