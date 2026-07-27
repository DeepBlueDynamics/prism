from __future__ import annotations

import math
from collections import Counter

from .embeddings import TOKEN_RE
from .types import Document, SearchHit


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.documents: list[Document] = []
        self.term_frequencies: list[Counter[str]] = []
        self.document_frequencies: Counter[str] = Counter()
        self.avg_length = 0.0

    def build(self, documents: list[Document]) -> None:
        self.documents = documents
        self.term_frequencies = [Counter(TOKEN_RE.findall(d.text.lower())) for d in documents]
        self.document_frequencies = Counter()
        for tf in self.term_frequencies:
            self.document_frequencies.update(tf.keys())
        self.avg_length = (
            sum(sum(tf.values()) for tf in self.term_frequencies) / len(documents)
            if documents else 0.0
        )

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        if not self.documents:
            return []
        terms = TOKEN_RE.findall(query.lower())
        scores: list[SearchHit] = []
        n = len(self.documents)
        for doc, tf in zip(self.documents, self.term_frequencies):
            length = sum(tf.values())
            score = 0.0
            for term in terms:
                freq = tf[term]
                if not freq:
                    continue
                df = self.document_frequencies[term]
                idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                norm = freq + self.k1 * (1 - self.b + self.b * length / max(self.avg_length, 1e-9))
                score += idf * freq * (self.k1 + 1) / norm
            if score > 0:
                scores.append(SearchHit(doc, score))
        return sorted(scores, key=lambda hit: hit.score, reverse=True)[:top_k]
