"""Local embeddings with zero required dependencies.

Default backend: signed feature-hashing TF-IDF vectors (unigrams + bigrams).
Deterministic, CPU-only, no downloads, no API key. It is a lexical embedding
— weaker than a neural model on deep paraphrase, but honest, fast, and enough
to demonstrate the gating architecture end to end.

Optional backend: sentence-transformers, if installed
(`pip install gated-rag-assistant[neural]`), for semantic embeddings.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, Sequence

from .text import content_tokens, stem

Vector = dict[int, float]  # sparse vector: dimension -> weight


class Embedder(Protocol):
    def fit(self, texts: Sequence[str]) -> None: ...
    def embed(self, text: str) -> Vector: ...


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.md5(feature.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "little") % dim
    sign = 1.0 if digest[4] % 2 == 0 else -1.0
    return index, sign


class HashingTfidfEmbedder:
    """Sparse TF-IDF vectors via feature hashing. Fit computes IDF."""

    def __init__(self, dim: int = 4096) -> None:
        self.dim = dim
        self.idf: dict[str, float] = {}
        self.default_idf = 0.25

    @staticmethod
    def _features(text: str) -> list[str]:
        tokens = [stem(t) for t in content_tokens(text)]
        bigrams = [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams

    def fit(self, texts: Sequence[str]) -> None:
        doc_freq: Counter[str] = Counter()
        for text in texts:
            for feature in set(self._features(text)):
                doc_freq[feature] += 1
        n = max(len(texts), 1)
        self.idf = {
            feature: math.log((n + 1) / (df + 1)) + 1.0
            for feature, df in doc_freq.items()
        }
        self.default_idf = 0.25  # unseen query terms cannot match; keep them from diluting the vector

    def embed(self, text: str) -> Vector:
        counts = Counter(self._features(text))
        vector: Vector = {}
        for feature, count in counts.items():
            index, sign = _hash_feature(feature, self.dim)
            weight = (1.0 + math.log(count)) * self.idf.get(feature, self.default_idf)
            # Bigrams are more specific; weight them a little higher.
            if " " in feature:
                weight *= 1.5
            vector[index] = vector.get(index, 0.0) + sign * weight
        return _normalize(vector)


class SentenceTransformerEmbedder:
    """Optional neural embeddings via sentence-transformers (extra install)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "sentence-transformers is not installed; "
                "pip install 'gated-rag-assistant[neural]'"
            ) from exc
        self._model = SentenceTransformer(model_name)

    def fit(self, texts: Sequence[str]) -> None:
        return None

    def embed(self, text: str) -> Vector:
        dense = self._model.encode(text, normalize_embeddings=True)
        return {i: float(v) for i, v in enumerate(dense) if v != 0.0}


def _normalize(vector: Vector) -> Vector:
    norm = math.sqrt(sum(v * v for v in vector.values()))
    if norm == 0:
        return {}
    return {k: v / norm for k, v in vector.items()}


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity of two L2-normalized sparse vectors."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(weight * b.get(index, 0.0) for index, weight in a.items())
