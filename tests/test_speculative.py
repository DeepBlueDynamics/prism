from __future__ import annotations

import json
from pathlib import Path
import pytest

from graph_vector_drafter.speculative import (
    BackoffNGramDrafter,
    deterministic_split,
    simulate_speculative_verification,
    run_speculative_evaluation,
    tokenize,
)
from graph_vector_drafter.cli import main


def test_tokenization_and_ngram() -> None:
    text = "The quick brown fox jumps over the lazy dog."
    tokens = tokenize(text)
    assert tokens[0] == "the"
    assert tokens[-1] == "."

    drafter = BackoffNGramDrafter(n=3)
    drafter.fit([text])

    # Check predictions
    # Given "the", "quick", most common next should be "brown"
    pred1 = drafter.predict_next(["the", "quick"])
    assert pred1 == "brown"

    # Given only "quick", it falls back to bigram "quick" -> "brown"
    pred2 = drafter.predict_next(["quick"])
    assert pred2 == "brown"

    # Test generation of length 3
    gen = drafter.generate(["the", "quick"], k=3)
    assert gen == ["brown", "fox", "jumps"]


def test_speculative_simulation() -> None:
    # Set up some simple training and test records
    train_texts = [
        "the cat sat on the mat",
        "the dog sat on the rug",
        "the cat ate the fish",
    ]
    drafter = BackoffNGramDrafter(n=3)
    drafter.fit(train_texts)

    test_records = [
        {"prompt": "the cat", "target_text": "sat on the mat"},
        {"prompt": "the dog", "target_text": "sat on the rug"},
    ]

    metrics = simulate_speculative_verification(drafter, test_records, k=2)
    assert "mean_accepted_tokens_per_verify" in metrics
    assert "mean_tokens_per_verify" in metrics
    assert "accepted_fraction" in metrics
    assert metrics["exact_target_preservation"] is True


def test_deterministic_split() -> None:
    records = [{"prompt": f"prompt-{i}", "target_text": f"target-{i}"} for i in range(50)]
    train, test = deterministic_split(records, train_ratio=0.8)
    assert len(train) + len(test) == 50
    # Splits should be fully reproducible
    train2, test2 = deterministic_split(records, train_ratio=0.8)
    assert train == train2
    assert test == test2


def test_speculative_evaluation_cli(tmp_path: Path) -> None:
    # 1. Create a synthetic corpus file
    corpus_file = tmp_path / "on_policy_corpus.jsonl"
    corpus_data = [
        {"prompt": "the cat", "target_text": "sat on the mat and slept"},
        {"prompt": "the dog", "target_text": "sat on the rug and slept"},
        {"prompt": "the bird", "target_text": "sat on the branch and sang"},
        {"prompt": "the cow", "target_text": "sat in the field and ate"},
        {"prompt": "the pig", "target_text": "sat in the mud and slept"},
    ]
    with corpus_file.open("w", encoding="utf-8") as f:
        for rec in corpus_data:
            f.write(json.dumps(rec) + "\n")

    # 2. Run run_speculative_evaluation
    report = run_speculative_evaluation(corpus_file)
    assert "dataset_statistics" in report
    assert "sweep_results" in report
    assert "best_k" in report

    # 3. Test CLI command
    report_file = tmp_path / "report.json"
    exit_code = main([
        "draft-evaluate",
        str(corpus_file),
        "--output", str(report_file)
    ])
    assert exit_code == 0
    assert report_file.exists()

    cli_report = json.loads(report_file.read_text(encoding="utf-8"))
    assert "best_k" in cli_report
