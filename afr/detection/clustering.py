"""Group failure signatures into a taxonomy: embed -> UMAP -> HDBSCAN -> c-TF-IDF labels."""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("afr.clustering")


@dataclass
class ClusterResult:
    labels: np.ndarray        # cluster id per item, -1 = noise
    coords: np.ndarray        # 2-D layout for the dashboard
    names: dict[int, str]     # human-readable label per cluster
    reducer: str
    clusterer: str


def reduce(emb: np.ndarray, n_components: int, seed: int = 42) -> tuple[np.ndarray, str]:
    if len(emb) <= n_components + 2:
        return np.zeros((len(emb), n_components)), "none"
    try:
        import umap

        n_neighbors = max(2, min(15, len(emb) - 1))
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.05,
                            metric="cosine", random_state=seed)
        return reducer.fit_transform(emb), "umap"
    except Exception as exc:  # noqa: BLE001
        log.warning("UMAP unavailable (%s); using PCA", type(exc).__name__)
        from sklearn.decomposition import PCA

        return PCA(n_components=n_components, random_state=seed).fit_transform(emb), "pca"


def cluster(points: np.ndarray, min_cluster_size: int = 6) -> tuple[np.ndarray, str]:
    if len(points) < min_cluster_size * 2:
        return np.full(len(points), -1), "none"
    try:
        import hdbscan  # the reference implementation, if installed

        model = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=3)
        return model.fit_predict(points), "hdbscan"
    except ImportError:
        from sklearn.cluster import HDBSCAN

        model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=3)
        return model.fit_predict(points), "sklearn.HDBSCAN"


def label_clusters(texts: list[str], labels: np.ndarray, top_k: int = 3) -> dict[int, str]:
    """c-TF-IDF: terms frequent inside a cluster but rare across clusters."""
    from sklearn.feature_extraction.text import CountVectorizer

    ids = sorted(set(labels.tolist()) - {-1})
    if not ids:
        return {}
    docs = [" ".join(t for t, l in zip(texts, labels) if l == cid) for cid in ids]
    vec = CountVectorizer(token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z_.]{2,}\b",
                          stop_words=["tools", "answer", "rules", "status", "the", "and", "for", "stop",
                                      "end_turn", "ok", "llm", "tool", "errors", "none"])
    counts = vec.fit_transform(docs).toarray().astype(float)
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    idf = np.log(1 + counts.sum() / np.maximum(counts.sum(axis=0), 1))
    scores = tf * idf
    vocab = np.array(vec.get_feature_names_out())
    return {cid: " · ".join(vocab[np.argsort(-scores[i])[:top_k]]) for i, cid in enumerate(ids)}


def cluster_signatures(emb: np.ndarray, texts: list[str], min_cluster_size: int = 6, seed: int = 42) -> ClusterResult:
    # Cluster in a 5-D UMAP space (denser, better for HDBSCAN); draw a separate 2-D layout.
    space, reducer = reduce(emb, n_components=min(5, max(2, emb.shape[1] - 1)), seed=seed)
    labels, clusterer = cluster(space, min_cluster_size=min_cluster_size)
    coords, _ = reduce(emb, n_components=2, seed=seed)
    return ClusterResult(labels, coords, label_clusters(texts, labels), reducer, clusterer)


def cluster_purity(labels: np.ndarray, truth: list[str]) -> float:
    """Share of clustered items whose cluster's majority category matches their own."""
    good = total = 0
    for cid in set(labels.tolist()) - {-1}:
        members = [truth[i] for i in np.where(labels == cid)[0]]
        good += Counter(members).most_common(1)[0][1]
        total += len(members)
    return good / total if total else 0.0
