from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import Document, SearchHit


def _normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


@dataclass(slots=True)
class Community:
    id: int
    member_indices: list[int]
    centroid: np.ndarray
    summary: str


class GraphIndex:
    """Weighted cosine kNN graph with deterministic label propagation."""

    def __init__(self, k: int = 8, iterations: int = 30, seed: int = 42) -> None:
        self.k, self.iterations, self.seed = k, iterations, seed
        self.documents: list[Document] = []
        self.coordinates = np.empty((0, 0), dtype=np.float32)
        self.adjacency: list[dict[int, float]] = []
        self.labels = np.empty(0, dtype=np.int32)
        self.communities: dict[int, Community] = {}

    def build(self, documents: list[Document], coordinates: np.ndarray) -> None:
        if len(documents) != len(coordinates):
            raise ValueError("documents and coordinates must have equal length")
        self.documents, self.coordinates = documents, coordinates.astype(np.float32)
        n = len(documents)
        self.adjacency = [dict() for _ in range(n)]
        if not n:
            self.labels = np.empty(0, dtype=np.int32)
            self.communities = {}
            return
        normalized = _normalize(self.coordinates)
        similarities = normalized @ normalized.T
        np.fill_diagonal(similarities, -np.inf)
        for i in range(n):
            count = min(self.k, n - 1)
            neighbors = np.argsort(-similarities[i])[:count]
            for j in neighbors:
                weight = max(float(similarities[i, j]), 0.0) + 1e-6
                self.adjacency[i][int(j)] = weight
                self.adjacency[int(j)][i] = max(self.adjacency[int(j)].get(i, 0), weight)
        self.labels = self._label_propagation()
        self._make_communities()

    def _label_propagation(self) -> np.ndarray:
        labels = np.arange(len(self.documents), dtype=np.int32)
        rng = np.random.default_rng(self.seed)
        for _ in range(self.iterations):
            changed = False
            for node in rng.permutation(len(labels)):
                totals: dict[int, float] = {}
                for neighbor, weight in self.adjacency[int(node)].items():
                    label = int(labels[neighbor])
                    totals[label] = totals.get(label, 0.0) + weight
                if totals:
                    best = min(totals, key=lambda label: (-totals[label], label))
                    if best != labels[node]:
                        labels[node], changed = best, True
            if not changed:
                break
        unique = {label: index for index, label in enumerate(sorted(set(labels.tolist())))}
        return np.asarray([unique[int(label)] for label in labels], dtype=np.int32)

    def _make_communities(self) -> None:
        self.communities = {}
        for label in sorted(set(self.labels.tolist())):
            members = np.flatnonzero(self.labels == label).tolist()
            texts = [self.documents[i].text.strip().replace("\n", " ") for i in members[:3]]
            summary = " ".join(texts)[:600]
            self.communities[label] = Community(
                id=label,
                member_indices=members,
                centroid=self.coordinates[members].mean(axis=0),
                summary=summary,
            )

    def nearest_community(self, coordinate: np.ndarray) -> tuple[Community, float]:
        return self.nearest_communities(coordinate, 1)[0]

    def nearest_communities(self, coordinate: np.ndarray, count: int) -> list[tuple[Community, float]]:
        if not self.communities:
            raise RuntimeError("graph has no communities")
        communities = list(self.communities.values())
        centroids = _normalize(np.stack([c.centroid for c in communities]))
        query = coordinate / max(float(np.linalg.norm(coordinate)), 1e-12)
        scores = centroids @ query
        order = np.argsort(-scores)[: min(count, len(communities))]
        return [(communities[int(i)], float(scores[i])) for i in order]

    def search_community(self, community: Community, coordinate: np.ndarray, top_k: int) -> list[SearchHit]:
        indices = np.asarray(community.member_indices)
        points = _normalize(self.coordinates[indices])
        query = coordinate / max(float(np.linalg.norm(coordinate)), 1e-12)
        scores = points @ query
        order = np.argsort(-scores)[:top_k]
        return [SearchHit(self.documents[int(indices[i])], float(scores[i])) for i in order]
