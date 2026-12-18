"""Text embedders for failure signatures.

``SBERTEmbedder`` uses sentence-transformers (all-MiniLM-L6-v2 by default). When the library or the
model weights are unavailable (offline CI, locked-down networks), ``TfidfEmbedder`` gives a fast
LSA embedding (TF-IDF + truncated SVD) with the same interface.
"""
from __future__ import annotations

import logging
from typing import Protocol

import numpy as np

log = logging.getLogger("afr.embeddings")


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SBERTEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"sbert:{model_name}"

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False))


class TfidfEmbedder:
    def __init__(self, dims: int = 64, seed: int = 0) -> None:
        self.dims = dims
        self.seed = seed
        self.name = f"tfidf-lsa:{dims}"

    def encode(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z_.]+\b").fit_transform(texts)
        k = max(2, min(self.dims, tfidf.shape[1] - 1, len(texts) - 1))
        reduced = TruncatedSVD(n_components=k, random_state=self.seed).fit_transform(tfidf)
        return normalize(reduced)


def get_embedder(kind: str = "auto", sbert_model: str = "all-MiniLM-L6-v2") -> Embedder:
    if kind in ("auto", "sbert"):
        try:
            return SBERTEmbedder(sbert_model)
        except Exception as exc:  # noqa: BLE001 - ImportError, download failure, ...
            if kind == "sbert":
                raise
            log.warning("sentence-transformers unavailable (%s); falling back to TF-IDF/LSA embeddings",
                        type(exc).__name__)
    return TfidfEmbedder()
