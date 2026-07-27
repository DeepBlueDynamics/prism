from __future__ import annotations

import json
from pathlib import Path
import pytest
import torch

from graph_vector_drafter import Document, GraphVectorDrafter, PipelineConfig
from graph_vector_drafter.train_cli import train_vector_drafter
from graph_vector_drafter.cli import main


@pytest.fixture
def mock_books_index(tmp_path: Path) -> Path:
    # Create synthetic documents with chapters and title matching Monte Cristo
    corpus = [
        Document("d-1", "Dantes was locked in the Chateau.", {"title": "The Count of Monte Cristo", "chapter": "Chapter 14"}),
        Document("d-2", "Faria told him about the treasure.", {"title": "The Count of Monte Cristo", "chapter": "Chapter 14"}),
        Document("d-3", "He escaped inside the burial sack.", {"title": "The Count of Monte Cristo", "chapter": "Chapter 20"}),
        Document("d-4", "The count arrived in Paris.", {"title": "The Count of Monte Cristo", "chapter": "Chapter 40"}),
        Document("d-5", "Villefort family suffered poisonings.", {"title": "The Count of Monte Cristo", "chapter": "Chapter 79"}),
    ]
    config = PipelineConfig(
        embedding_provider="hashing",
        embedding_dimensions=16,
        pca_dimensions=4,
        knn_k=2,
    )
    pipeline = GraphVectorDrafter(config).fit(corpus)
    index_dir = tmp_path / "books-index"
    pipeline.save(index_dir)
    return index_dir


def test_train_vector_drafter_mock(mock_books_index, tmp_path: Path) -> None:
    output_dir = tmp_path / "train_output"

    # Run mock training (mock_lm=True)
    report = train_vector_drafter(
        index_path=mock_books_index,
        output_dir=output_dir,
        model_name="dummy-lm",
        epochs=2,
        batch_size=2,
        lr=1e-3,
        gradient_accumulation_steps=1,
        prefix_tokens=4,
        seed=123,
        mock_lm=True,
    )

    # Assert output files exist
    assert (output_dir / "projection_checkpoint.pt").exists()
    assert (output_dir / "alignment_projection.pt").exists()
    assert (output_dir / "metrics.json").exists()

    # Check report fields
    assert "provenance" in report
    assert "metrics_history" in report
    assert len(report["metrics_history"]) == 2

    prov = report["provenance"]
    assert prov["dataset"]["total_count"] == 5
    assert len(prov["dataset"]["train_chapters"]) > 0
    assert len(prov["dataset"]["val_chapters"]) > 0
    assert prov["training_config"]["epochs"] == 2
    assert prov["training_config"]["prefix_tokens"] == 4

    # Check resuming capability
    report_resume = train_vector_drafter(
        index_path=mock_books_index,
        output_dir=output_dir,
        model_name="dummy-lm",
        epochs=3,  # Run 1 more epoch
        batch_size=2,
        lr=1e-3,
        gradient_accumulation_steps=1,
        prefix_tokens=4,
        seed=123,
        mock_lm=True,
    )
    assert len(report_resume["metrics_history"]) == 3
    assert report_resume["metrics_history"][2]["epoch"] == 2


def test_train_cli_subcommand(mock_books_index, tmp_path: Path) -> None:
    output_dir = tmp_path / "cli_train_output"

    # Run via CLI
    exit_code = main([
        "train-vector-drafter",
        str(mock_books_index),
        str(output_dir),
        "--model-name", "dummy-lm",
        "--epochs", "2",
        "--batch-size", "2",
        "--prefix-tokens", "4",
        "--mock-lm"
    ])

    assert exit_code == 0
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "alignment_projection.pt").exists()
