from __future__ import annotations

import numpy as np

from graph_vector_drafter import Document, GraphVectorDrafter, PipelineConfig
from graph_vector_drafter.drafter import build_torch_projection
from graph_vector_drafter.embeddings import GeminiEmbedding2
from graph_vector_drafter.pca import PCAGate
from graph_vector_drafter.sparse import BM25Index


def corpus() -> list[Document]:
    return [
        Document("space-1", "Mars rovers explore red planet geology and ancient river beds."),
        Document("space-2", "Orbital telescopes observe distant galaxies, stars, and nebulae."),
        Document("space-3", "Astronaut missions use rockets and spacecraft for lunar exploration."),
        Document("db-1", "Database indexes accelerate SQL queries over structured tables."),
        Document("db-2", "PostgreSQL supports transactions, relational joins, and query planning."),
        Document("db-3", "Vector databases retrieve embeddings with nearest neighbor search."),
        Document("rare", "Zymurgy quokka zeolite xenolith: a deliberately singular vocabulary anomaly."),
    ]


def test_pca_gate_flags_large_residual() -> None:
    normal = np.asarray([[x, x * 2, 0.0] for x in range(10)], dtype=np.float32)
    vectors = np.vstack([normal, [0, 0, 100]])
    gate = PCAGate(dimensions=1, percentile=90).fit(vectors)
    _, errors, mask = gate.split(vectors)
    assert mask.sum() >= 1
    assert errors.shape == (11,)


def test_bm25_returns_keyword_match() -> None:
    index = BM25Index()
    index.build(corpus())
    hits = index.search("zymurgy xenolith")
    assert hits[0].document.id == "rare"


def test_pipeline_round_trip(tmp_path) -> None:
    config = PipelineConfig(
        embedding_provider="hashing",
        embedding_dimensions=64,
        pca_dimensions=3,
        outlier_percentile=80,
        knn_k=2,
    )
    pipeline = GraphVectorDrafter(config).fit(corpus())
    assert pipeline.stats()["documents"] == 7
    result = pipeline.query("How do databases retrieve vectors?")
    assert result.hits
    assert result.route in {"graph", "outlier"}
    if result.route == "graph":
        assert result.diagnostics["communities_probed"]
    pipeline.save(tmp_path)
    loaded = GraphVectorDrafter.load(tmp_path)
    assert loaded.stats() == pipeline.stats()
    assert loaded.query("galaxies and telescopes").hits


def test_projection_shape_if_torch_installed() -> None:
    try:
        import torch
    except ImportError:
        return
    projection = build_torch_projection(16, 32, prefix_tokens=4)
    assert projection(torch.randn(2, 16)).shape == (2, 4, 32)


def test_gemini_embedding_prefixes_dimensions_and_normalizes() -> None:
    class Embedding:
        values = [3.0, 4.0]

    class Result:
        embeddings = [Embedding()]

    class Models:
        def __init__(self) -> None:
            self.calls = []

        def embed_content(self, **kwargs):
            self.calls.append(kwargs)
            return Result()

    class Client:
        models = Models()

    client = Client()
    embedder = GeminiEmbedding2(dimensions=2, client=client)
    documents = embedder.embed_documents([("A title", "A body")])
    query = embedder.embed_query("What body?")
    assert documents.shape == (1, 2)
    assert np.allclose(np.linalg.norm(query), 1.0)
    assert client.models.calls[0]["contents"] == "title: A title | text: A body"
    assert client.models.calls[1]["contents"] == "task: question answering | query: What body?"
    assert client.models.calls[0]["config"] == {"output_dimensionality": 2}


def test_gemini_missing_credentials_has_actionable_error(monkeypatch) -> None:
    from google import genai

    def missing_client():
        raise ValueError("missing key")

    monkeypatch.setattr(genai, "Client", missing_client)
    try:
        GeminiEmbedding2()
    except RuntimeError as exc:
        assert "GOOGLE_API_KEY" in str(exc)
    else:
        raise AssertionError("expected missing credentials to fail")
