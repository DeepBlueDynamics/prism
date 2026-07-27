from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import PipelineConfig
from .drafter import Drafter, ExtractiveDrafter
from .embeddings import Embedder, GeminiEmbedding2, HashingEmbedder
from .graph import GraphIndex
from .pca import PCAGate
from .sparse import BM25Index
from .types import Document, QueryResult
from .verifier import GroundingVerifier, Verifier


class GraphVectorDrafter:
    def __init__(
        self,
        config: PipelineConfig | None = None,
        embedder: Embedder | None = None,
        drafter: Drafter | None = None,
        verifier: Verifier | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.embedder = embedder or self._make_embedder()
        self.drafter = drafter or ExtractiveDrafter()
        self.verifier = verifier or GroundingVerifier()
        self.pca = PCAGate(self.config.pca_dimensions, self.config.outlier_percentile)
        self.graph = GraphIndex(self.config.knn_k, self.config.community_iterations, self.config.random_seed)
        self.outliers = BM25Index()
        self.documents: list[Document] = []
        self.outlier_ids: set[str] = set()
        self.errors = np.empty(0, dtype=np.float32)
        self.coordinates = np.empty((0, 0), dtype=np.float32)

    def fit(self, documents: Sequence[Document]) -> "GraphVectorDrafter":
        self.documents = list(documents)
        if len(self.documents) < 3:
            raise ValueError("at least three documents are required")
        if len({doc.id for doc in self.documents}) != len(self.documents):
            raise ValueError("document ids must be unique")
        vectors = self.embedder.embed_documents([
            (str(doc.metadata.get("title")) if doc.metadata.get("title") is not None else None, doc.text)
            for doc in self.documents
        ])
        self.pca.fit(vectors)
        coordinates, self.errors, mask = self.pca.split(vectors)
        self.coordinates = coordinates
        inlier_docs = [doc for doc, is_outlier in zip(self.documents, mask) if not is_outlier]
        outlier_docs = [doc for doc, is_outlier in zip(self.documents, mask) if is_outlier]
        self.outlier_ids = {doc.id for doc in outlier_docs}
        self.graph.build(inlier_docs, coordinates[~mask])
        self.outliers.build(outlier_docs)
        return self

    def query(self, text: str) -> QueryResult:
        self._check_fitted()
        sparse_hits = self.outliers.search(text, self.config.sparse_top_k)
        # Residual novelty alone is not enough to hijack a query. Sparse routing
        # requires an explicitly curated outlier label; otherwise auto-detected
        # residuals cannot hijack ordinary semantic queries.
        eligible_sparse_hits = [
            hit for hit in sparse_hits if self._explicit_outlier(hit.document, text)
        ]
        if eligible_sparse_hits:
            max_score = eligible_sparse_hits[0].score
            query_terms = max(len(text.split()), 1)
            normalized_score = max_score / query_terms
            if normalized_score >= self.config.outlier_route_threshold:
                answer = "\n\n".join(hit.document.text for hit in eligible_sparse_hits)
                return QueryResult(
                    route="outlier",
                    answer=answer,
                    hits=eligible_sparse_hits,
                    verified=True,
                    diagnostics={"bm25_score": max_score, "normalized_bm25_score": normalized_score},
                )
        vector = self.embedder.embed_query(text)
        coordinate = self.pca.transform(vector[None, :])[0]
        probes = self.graph.nearest_communities(coordinate, self.config.community_probe_count)
        community, centroid_score = probes[0]
        candidates = []
        for probed, _ in probes:
            candidates.extend(
                self.graph.search_community(probed, coordinate, len(probed.member_indices))
            )
        hits = sorted(candidates, key=lambda hit: hit.score, reverse=True)[: self.config.dense_top_k]
        draft = self.drafter.draft(text, coordinate, community, hits)
        answer, verified = self.verifier.verify(text, draft, hits)
        return QueryResult(
            route="graph",
            answer=answer,
            hits=hits,
            community_id=community.id,
            draft=draft,
            verified=verified,
            diagnostics={
                "centroid_cosine_similarity": centroid_score,
                "communities_probed": [item.id for item, _ in probes],
            },
        )

    def save(self, directory: str | Path) -> None:
        self._check_fitted()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        manifest = {
            "config": self.config.to_dict(),
            "documents": [
                {"id": doc.id, "text": doc.text, "metadata": doc.metadata} for doc in self.documents
            ],
        }
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        np.savez_compressed(
            target / "index.npz",
            pca_mean=self.pca.mean_,
            pca_components=self.pca.components_,
            pca_threshold=np.asarray([self.pca.threshold_]),
            errors=self.errors,
            coordinates=self.coordinates,
            outlier_indices=np.asarray(
                [i for i, doc in enumerate(self.documents) if doc.id in self.outlier_ids], dtype=np.int64
            ),
        )

    @classmethod
    def load(cls, directory: str | Path) -> "GraphVectorDrafter":
        source = Path(directory)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        arrays = np.load(source / "index.npz")
        pipeline = cls(PipelineConfig(**manifest["config"]))
        pipeline.documents = [Document(**item) for item in manifest["documents"]]
        pipeline.pca.mean_ = arrays["pca_mean"]
        pipeline.pca.components_ = arrays["pca_components"]
        pipeline.pca.threshold_ = float(arrays["pca_threshold"][0])
        pipeline.errors = arrays["errors"]
        pipeline.coordinates = arrays["coordinates"]
        outlier_indices = set(arrays["outlier_indices"].tolist())
        pipeline.outlier_ids = {pipeline.documents[i].id for i in outlier_indices}
        inlier_docs = [doc for i, doc in enumerate(pipeline.documents) if i not in outlier_indices]
        outlier_docs = [doc for i, doc in enumerate(pipeline.documents) if i in outlier_indices]
        inlier_indices = [i for i in range(len(pipeline.documents)) if i not in outlier_indices]
        pipeline.graph.build(inlier_docs, pipeline.coordinates[inlier_indices])
        pipeline.outliers.build(outlier_docs)
        return pipeline

    def stats(self) -> dict[str, object]:
        self._check_fitted()
        return {
            "documents": len(self.documents),
            "inliers": len(self.graph.documents),
            "outliers": len(self.outlier_ids),
            "communities": len(self.graph.communities),
            "pca_dimensions": int(self.pca.components_.shape[0]),
            "pca_threshold": self.pca.threshold_,
        }

    def _check_fitted(self) -> None:
        if self.pca.components_ is None or not self.documents:
            raise RuntimeError("pipeline is not fitted")

    def _make_embedder(self) -> Embedder:
        if self.config.embedding_provider == "gemini":
            return GeminiEmbedding2(
                self.config.embedding_model,
                self.config.embedding_dimensions,
                self.config.embedding_task_name,
            )
        return HashingEmbedder(self.config.embedding_dimensions)

    @staticmethod
    def _explicit_outlier(document: Document, query: str) -> bool:
        marker = document.metadata.get("is_outlier")
        marked = marker is True or (isinstance(marker, str) and marker.lower() in {"true", "1"})
        terms = document.metadata.get("outlier_terms", [])
        if isinstance(terms, str):
            terms = [terms]
        query_lower = query.lower()
        return marked or any(str(term).lower() in query_lower for term in terms)
