from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from graph_vector_drafter import Document, GraphVectorDrafter, PipelineConfig
from graph_vector_drafter.generator import generate_on_policy_corpus
from graph_vector_drafter.cli import main


@pytest.fixture
def mock_index_and_queries(tmp_path: Path):
    # Create a small corpus
    corpus = [
        Document("doc-1", "Dantes was a sailor from Marseilles.", {"topic": "fiction"}),
        Document("doc-2", "Abbe Faria revealed the hidden treasure.", {"topic": "fiction"}),
        Document("doc-3", "The Count of Monte Cristo sought vengeance.", {"topic": "fiction"}),
    ]
    config = PipelineConfig(
        embedding_provider="hashing",
        embedding_dimensions=32,
        pca_dimensions=3,
        knn_k=2,
    )
    pipeline = GraphVectorDrafter(config).fit(corpus)
    index_dir = tmp_path / "gvd_index"
    pipeline.save(index_dir)

    # Create query
    queries_file = tmp_path / "queries.jsonl"
    with queries_file.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"query": "Dantes Marseilles", "source_id": "q-1"}) + "\n")

    return index_dir, queries_file


@patch("urllib.request.urlopen")
def test_generate_on_policy_corpus(mock_urlopen, mock_index_and_queries, tmp_path: Path) -> None:
    index_dir, queries_file = mock_index_and_queries
    output_file = tmp_path / "on_policy_corpus.jsonl"

    # Configure mock response
    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [
            {
                "message": {
                    "content": "This is a simulated target response for Dantes."
                }
            }
        ]
    }).encode("utf-8")
    mock_urlopen.return_value.__enter__.return_value = mock_resp

    # Run generator
    count = generate_on_policy_corpus(
        index_dir,
        queries_file,
        output_file,
        model="test-gpt-model",
        api_base="http://localhost:12345/v1",
        api_key="sk-test-key",
    )

    assert count == 1
    assert output_file.exists()

    # Verify file contents
    records = []
    with output_file.open(encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    assert len(records) == 1
    rec = records[0]
    assert rec["source_id"] == "q-1"
    assert "Context:" in rec["prompt"]
    assert "Dantes Marseilles" in rec["prompt"]
    assert rec["target_text"] == "This is a simulated target response for Dantes."
    assert rec["target_model"] == "test-gpt-model"
    assert len(rec["evidence_ids"]) > 0

    # Check mock call arguments
    args, kwargs = mock_urlopen.call_args
    req = args[0]
    assert isinstance(req, urllib.request.Request)
    assert req.full_url == "http://localhost:12345/v1/chat/completions"
    assert req.get_header("Content-type") == "application/json"
    assert req.get_header("Authorization") == "Bearer sk-test-key"

    # Parse and verify request payload
    data = json.loads(req.data.decode("utf-8"))
    assert data["model"] == "test-gpt-model"
    assert data["temperature"] == 0.0
    assert data["messages"][0]["content"] == rec["prompt"]


@patch("urllib.request.urlopen")
def test_cli_generate_on_policy(mock_urlopen, mock_index_and_queries, tmp_path: Path) -> None:
    index_dir, queries_file = mock_index_and_queries
    output_file = tmp_path / "on_policy_corpus.jsonl"

    mock_resp = MagicMock()
    mock_resp.read.return_value = json.dumps({
        "choices": [
            {
                "message": {
                    "content": "Simulated output."
                }
            }
        ]
    }).encode("utf-8")
    mock_urlopen.return_value.__enter__.return_value = mock_resp

    # Run CLI
    exit_code = main([
        "generate-on-policy",
        str(index_dir),
        str(queries_file),
        str(output_file),
        "--model", "cli-model",
        "--api-base", "http://localhost:9999"
    ])

    assert exit_code == 0
    assert output_file.exists()

    records = []
    with output_file.open(encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))

    assert len(records) == 1
    assert records[0]["target_model"] == "cli-model"
    assert records[0]["target_text"] == "Simulated output."
