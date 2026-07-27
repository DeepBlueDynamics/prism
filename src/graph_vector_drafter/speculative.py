from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def tokenize(text: str) -> list[str]:
    # Tokenize ignoring case, splitting words and punctuation
    return re.findall(r"(?u)\b\w+\b|[^\w\s]", text.lower())


class BackoffNGramDrafter:
    def __init__(self, n: int = 3) -> None:
        self.n = n
        self.unigrams: Counter[str] = Counter()
        self.bigrams: dict[str, Counter[str]] = defaultdict(Counter)
        self.trigrams: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.most_common_unigram: str = ""

    def fit(self, texts: list[str]) -> None:
        for text in texts:
            tokens = tokenize(text)
            for i, token in enumerate(tokens):
                self.unigrams[token] += 1
                if i >= 1:
                    self.bigrams[tokens[i-1]][token] += 1
                if i >= 2:
                    self.trigrams[(tokens[i-2], tokens[i-1])][token] += 1
        if self.unigrams:
            self.most_common_unigram = self.unigrams.most_common(1)[0][0]

    def predict_next(self, history: list[str]) -> str:
        # Trigram match
        if self.n >= 3 and len(history) >= 2:
            key = (history[-2].lower(), history[-1].lower())
            if key in self.trigrams:
                return self.trigrams[key].most_common(1)[0][0]
        # Bigram match
        if self.n >= 2 and len(history) >= 1:
            key = history[-1].lower()
            if key in self.bigrams:
                return self.bigrams[key].most_common(1)[0][0]
        # Unigram fallback
        return self.most_common_unigram

    def generate(self, history: list[str], k: int) -> list[str]:
        gen = []
        temp_history = list(history)
        for _ in range(k):
            pred = self.predict_next(temp_history)
            gen.append(pred)
            temp_history.append(pred)
        return gen


def deterministic_split(
    records: list[dict], train_ratio: float = 0.8
) -> tuple[list[dict], list[dict]]:
    train_records = []
    test_records = []
    for r in records:
        # Keep related records together when a source/session id is available;
        # hashing individual targets leaks near-duplicate continuations.
        prompt = r.get("prompt", "")
        key = str(r.get("source_id") or r.get("session_id") or prompt)
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        val = int(h[:8], 16) / 0xffffffff
        if val < train_ratio:
            train_records.append(r)
        else:
            test_records.append(r)
    return train_records, test_records


def simulate_speculative_verification(
    drafter: BackoffNGramDrafter, test_records: list[dict], k: int
) -> dict[str, Any]:
    total_accepted = 0
    total_drafted = 0
    total_verifies = 0
    all_exact_preserved = True
    total_generated = 0

    for r in test_records:
        prompt = r.get("prompt", "")
        target_text = r.get("target_text", "")

        prompt_tokens = tokenize(prompt)
        target_tokens = tokenize(target_text)

        if not target_tokens:
            continue

        total_generated += len(target_tokens)
        verified_tokens = list(prompt_tokens)
        num_target = len(target_tokens)

        while True:
            curr_idx = len(verified_tokens) - len(prompt_tokens)
            if curr_idx >= num_target:
                break

            # Draft K tokens
            draft_len = min(k, num_target - curr_idx)
            draft_tokens = drafter.generate(verified_tokens, draft_len)
            total_drafted += draft_len
            total_verifies += 1

            # Verify draft
            a = 0
            while (
                a < draft_len
                and curr_idx + a < num_target
                and draft_tokens[a] == target_tokens[curr_idx + a]
            ):
                a += 1

            total_accepted += a

            # Update verified tokens
            if curr_idx + a < num_target:
                # Accept a, plus 1 correction token
                verified_tokens.extend(target_tokens[curr_idx : curr_idx + a + 1])
            else:
                # Accept remaining
                verified_tokens.extend(target_tokens[curr_idx : curr_idx + a])

        # Check exact target-token preservation
        final_generated = verified_tokens[len(prompt_tokens):]
        if final_generated != target_tokens:
            all_exact_preserved = False

    mean_accepted = total_accepted / total_verifies if total_verifies > 0 else 0.0
    mean_tokens = total_generated / total_verifies if total_verifies > 0 else 0.0
    accepted_fraction = total_accepted / total_drafted if total_drafted > 0 else 0.0

    return {
        "mean_accepted_tokens_per_verify": float(mean_accepted),
        "mean_tokens_per_verify": float(mean_tokens),
        "accepted_fraction": float(accepted_fraction),
        "exact_target_preservation": bool(all_exact_preserved),
    }


def run_speculative_evaluation(corpus_path: str | Path) -> dict[str, Any]:
    records = []
    with Path(corpus_path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        raise ValueError("Corpus is empty")

    train_records, test_records = deterministic_split(records, train_ratio=0.8)

    # Include prompt context so the first continuation transitions are learned.
    train_texts = [
        f"{r.get('prompt', '')} {r.get('target_text', '')}"
        for r in train_records
        if r.get("target_text")
    ]
    drafter = BackoffNGramDrafter(n=3)
    drafter.fit(train_texts)

    k_values = [1, 2, 3, 5, 7]
    sweep_results = {}

    best_k = None
    best_tokens_per_verify = -1.0

    for k in k_values:
        metrics = simulate_speculative_verification(drafter, test_records, k)
        sweep_results[str(k)] = metrics

        # Best K maximizes the throughput metric: mean_tokens_per_verify
        if metrics["mean_tokens_per_verify"] > best_tokens_per_verify:
            best_tokens_per_verify = metrics["mean_tokens_per_verify"]
            best_k = k

    return {
        "dataset_statistics": {
            "total_records": len(records),
            "train_records": len(train_records),
            "test_records": len(test_records),
        },
        "sweep_results": sweep_results,
        "best_k": best_k,
    }
