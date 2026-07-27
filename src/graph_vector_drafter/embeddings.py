from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, Sequence

import numpy as np

TOKEN_RE = re.compile(r"(?u)\b[\w'-]+\b")


class Embedder(Protocol):
    dimensions: int

    def embed_documents(self, documents: Sequence[tuple[str | None, str]]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency-free signed feature hashing baseline.

    It is intentionally deterministic and suitable for tests/local bootstrapping.
    Replace it with a semantic embedder in production.
    """

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = TOKEN_RE.findall(text.lower())
            features = tokens + [f"{a}::{b}" for a, b in zip(tokens, tokens[1:])]
            for feature in features:
                digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
                value = int.from_bytes(digest, "little")
                matrix[row, value % self.dimensions] += 1.0 if value & 1 else -1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def embed_documents(self, documents: Sequence[tuple[str | None, str]]) -> np.ndarray:
        return self._embed([text for _, text in documents])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


class GeminiEmbedding2:
    """Gemini Embedding 2 adapter with retrieval-specific task prefixes."""

    def __init__(
        self,
        model: str = "gemini-embedding-2",
        dimensions: int = 768,
        task_name: str = "question answering",
        max_workers: int | None = None,
        client=None,
    ) -> None:
        try:
            from google import genai
        except ImportError as exc:
            if client is None:
                raise RuntimeError("Install graph-vector-drafter[gemini]") from exc
        self.model = model
        self.dimensions = dimensions
        self.task_name = task_name
        self.max_workers = max_workers or int(os.environ.get("GVD_EMBED_WORKERS", "4"))
        if self.max_workers < 1:
            raise ValueError("max_workers must be at least one")
        if client is not None:
            self._client = client
        else:
            try:
                self._client = genai.Client()
            except ValueError as exc:
                raise RuntimeError(
                    "Gemini credentials are missing. Set GOOGLE_API_KEY (or "
                    "GEMINI_API_KEY) before building or querying a Gemini index."
                ) from exc

    def embed_documents(self, documents: Sequence[tuple[str | None, str]]) -> np.ndarray:
        # A list of interleaved parts is aggregated into one vector by this API.
        # Issue one call per logical document; production bulk jobs should use
        # Gemini's Batch API instead.
        contents = [self._prepare_document(title, text) for title, text in documents]
        if self.max_workers == 1 or len(contents) < 2:
            vectors = [self._embed(content) for content in contents]
        else:
            # Preserve input order while overlapping independent network calls.
            # Set GVD_EMBED_WORKERS=1 for strict serial rate limits; use Gemini's
            # asynchronous Batch API for large offline jobs and lower pricing.
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                vectors = list(executor.map(self._embed, contents))
        return np.stack(vectors) if vectors else np.empty((0, self.dimensions), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(f"task: {self.task_name} | query: {text}")

    def _embed(self, content: str) -> np.ndarray:
        result = self._client.models.embed_content(
            model=self.model,
            contents=content,
            config={"output_dimensionality": self.dimensions},
        )
        if not result.embeddings:
            raise RuntimeError("Gemini returned no embedding")
        values = result.embeddings[0].values
        vector = np.asarray(values, dtype=np.float32)
        # MRL truncation requires renormalization for cosine/dot-product search.
        return vector / max(float(np.linalg.norm(vector)), 1e-12)

    @staticmethod
    def _prepare_document(title: str | None, text: str) -> str:
        return f"title: {title or 'none'} | text: {text}"
