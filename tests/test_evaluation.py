from __future__ import annotations

import json
from pathlib import Path
import pytest
import numpy as np

from graph_vector_drafter import Document, GraphVectorDrafter, PipelineConfig
from graph_vector_drafter.evaluation import (
    calculate_purity,
    calculate_nmi,
    calculate_ari,
    evaluate_retrieval,
    run_evaluation,
)
from graph_vector_drafter.cli import main


def test_metric_helpers() -> None:
    # Test Purity
    y_true = ["ml", "ml", "graph", "graph", "safety"]
    y_pred = [0, 0, 1, 2, 2]
    # Cluster 0: ['ml', 'ml'] -> max count is 2 (ml)
    # Cluster 1: ['graph'] -> max count is 1 (graph)
    # Cluster 2: ['graph', 'safety'] -> max count is 1 (either)
    # Correct = 2 + 1 + 1 = 4. Purity = 4/5 = 0.8
    assert calculate_purity(y_true, y_pred) == 0.8

    # Test NMI and ARI do not crash and return valid range [-1, 1]
    nmi = calculate_nmi(y_true, y_pred)
    ari = calculate_ari(y_true, y_pred)
    assert 0.0 <= nmi <= 1.0
    assert -1.0 <= ari <= 1.0

    # Test evaluate_retrieval
    hits = ["doc-1", "doc-2", "doc-3", "doc-4", "doc-5"]
    relevant = ["doc-2", "doc-4"]
    metrics = evaluate_retrieval(hits, relevant, [1, 3, 5])
    # Recall@1: doc-1 is not relevant -> 0/2 = 0
    # Recall@3: doc-2 is retrieved -> 1/2 = 0.5
    # Recall@5: doc-2 and doc-4 are retrieved -> 2/2 = 1.0
    # MRR: doc-2 is first relevant doc at index 1 -> 1 / (1+1) = 0.5
    assert metrics["recall_at_1"] == 0.0
    assert metrics["recall_at_3"] == 0.5
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mrr"] == 0.5


def test_evaluation_run(tmp_path: Path) -> None:
    # 1. Prepare synthetic corpus with metadata
    corpus = [
        Document("doc-1", "Space telescope observes distant stars.", {"topic": "space", "is_outlier": False}),
        Document("doc-2", "Astronaut rockets to the Moon.", {"topic": "space", "is_outlier": False}),
        Document("doc-3", "Mars rover lands on geological site.", {"topic": "space", "is_outlier": False}),
        Document("doc-4", "SQL database index planning queries.", {"topic": "database", "is_outlier": False}),
        Document("doc-5", "PostgreSQL tables store relational joins.", {"topic": "database", "is_outlier": False}),
        Document("doc-6", "Vector store nearest neighbor retrieval.", {"topic": "database", "is_outlier": False}),
        Document("doc-7", "Zymurgy Xenolith anomaly singular data.", {"topic": "isolated", "is_outlier": True}),
    ]

    # 2. Build index
    config = PipelineConfig(
        embedding_provider="hashing",
        embedding_dimensions=32,
        pca_dimensions=3,
        outlier_percentile=80,
        knn_k=2,
    )
    pipeline = GraphVectorDrafter(config).fit(corpus)
    index_dir = tmp_path / "gvd_index"
    pipeline.save(index_dir)

    # 3. Create queries file
    queries_file = tmp_path / "queries.jsonl"
    queries_data = [
        {"query": "Mars rover telescope", "relevant_doc_ids": ["doc-1", "doc-3"]},
        {"query": "SQL relational database query planning", "relevant_doc_ids": ["doc-4", "doc-5"]},
        {"query": "Xenolith anomaly", "relevant_doc_ids": ["doc-7"]},
    ]
    with queries_file.open("w", encoding="utf-8") as f:
        for q in queries_data:
            f.write(json.dumps(q) + "\n")

    # 4. Run evaluation
    report = run_evaluation(index_dir, queries_file)

    # 5. Assert report structure
    assert "query_evaluation" in report
    assert "community_evaluation" in report
    assert "clustering_stability" in report
    assert "pca_ablation" in report
    assert "outlier_evaluation" in report

    query_metrics = report["query_evaluation"]["metrics"]
    assert "recall_at_1" in query_metrics
    assert "recall_at_3" in query_metrics
    assert "mrr" in query_metrics
    assert "ndcg_at_5" in query_metrics

    comm_metrics = report["community_evaluation"]
    assert comm_metrics["num_documents_evaluated"] > 0
    assert comm_metrics["purity"] is not None
    assert comm_metrics["normalized_mutual_information"] is not None
    assert comm_metrics["adjusted_rand_index"] is not None

    stability = report["clustering_stability"]
    assert "mean_pairwise_adjusted_rand_index" in stability

    ablation = report["pca_ablation"]
    assert "top_k_overlap_jaccard_at_5" in ablation
    assert "raw_space_metrics" in ablation
    assert "pca_space_metrics" in ablation

    outliers = report["outlier_evaluation"]
    assert outliers["num_documents_evaluated"] == len(corpus)
    assert "precision" in outliers
    assert "recall" in outliers
    assert "f1_score" in outliers


def test_cli_evaluation(tmp_path: Path) -> None:
    # 1. Prepare corpus and build
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_data = [
        {"id": "doc-1", "text": "Space telescope observes distant stars.", "metadata": {"topic": "space", "is_outlier": False}},
        {"id": "doc-2", "text": "Astronaut rockets to the Moon.", "metadata": {"topic": "space", "is_outlier": False}},
        {"id": "doc-3", "text": "Mars rover lands on geological site.", "metadata": {"topic": "space", "is_outlier": False}},
        {"id": "doc-4", "text": "SQL database index planning queries.", "metadata": {"topic": "database", "is_outlier": False}},
        {"id": "doc-5", "text": "PostgreSQL tables store relational joins.", "metadata": {"topic": "database", "is_outlier": False}},
        {"id": "doc-6", "text": "Vector store nearest neighbor retrieval.", "metadata": {"topic": "database", "is_outlier": False}},
        {"id": "doc-7", "text": "Zymurgy Xenolith anomaly singular data.", "metadata": {"topic": "isolated", "is_outlier": True}},
    ]
    with corpus_file.open("w", encoding="utf-8") as f:
        for doc in corpus_data:
            f.write(json.dumps(doc) + "\n")

    index_dir = tmp_path / "gvd_index"

    # Run CLI build
    exit_code_build = main([
        "build",
        str(corpus_file),
        str(index_dir),
        "--embedding-provider", "hashing",
        "--embedding-dimensions", "32",
        "--pca-dimensions", "3",
        "--outlier-percentile", "80",
    ])
    assert exit_code_build == 0

    # 2. Prepare queries and run evaluate
    queries_file = tmp_path / "queries.jsonl"
    queries_data = [
        {"query": "Mars rover telescope", "relevant_doc_ids": ["doc-1", "doc-3"]},
        {"query": "SQL relational database query planning", "relevant_doc_ids": ["doc-4", "doc-5"]},
        {"query": "Xenolith anomaly", "relevant_doc_ids": ["doc-7"]},
    ]
    with queries_file.open("w", encoding="utf-8") as f:
        for q in queries_data:
            f.write(json.dumps(q) + "\n")

    report_file = tmp_path / "report.json"
    exit_code_eval = main([
        "evaluate",
        str(index_dir),
        str(queries_file),
        "--output", str(report_file),
    ])
    assert exit_code_eval == 0
    assert report_file.exists()

    report = json.loads(report_file.read_text(encoding="utf-8"))
    assert "query_evaluation" in report
    assert "community_evaluation" in report
