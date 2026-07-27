from __future__ import annotations

import json
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from .embeddings import GeminiEmbedding2


@dataclass(frozen=True)
class CrossModalFixture:
    label: str
    modality: str
    path: Path


class MultimodalEmbedder(Protocol):
    dimensions: int
    def embed_fixture(self, fixture: CrossModalFixture) -> np.ndarray: ...


class GeminiCrossModalEmbedder:
    def __init__(self, model: str = "gemini-embedding-2", dimensions: int = 768) -> None:
        self.dimensions = dimensions
        self._embedder = GeminiEmbedding2(model=model, dimensions=dimensions)

    def embed_fixture(self, fixture: CrossModalFixture) -> np.ndarray:
        if fixture.modality == "text":
            content: Any = fixture.path.read_text(encoding="utf-8")
        else:
            from google.genai import types
            mime_type = mimetypes.guess_type(fixture.path.name)[0]
            if not mime_type or not mime_type.startswith(f"{fixture.modality}/"):
                raise ValueError(f"cannot infer a {fixture.modality} MIME type for {fixture.path}")
            content = types.Part.from_bytes(data=fixture.path.read_bytes(), mime_type=mime_type)
        return self._embedder._embed(content)


def load_crossmodal_fixtures(path: str | Path) -> list[CrossModalFixture]:
    manifest = Path(path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    items = payload["fixtures"] if isinstance(payload, dict) else payload
    fixtures = []
    for index, item in enumerate(items):
        modality = str(item["modality"]).lower()
        if modality not in {"text", "image", "audio"}:
            raise ValueError(f"fixture {index} has unsupported modality {modality!r}")
        fixture_path = Path(item["path"])
        if not fixture_path.is_absolute():
            fixture_path = manifest.parent / fixture_path
        if not fixture_path.is_file():
            raise FileNotFoundError(f"fixture {index} does not exist: {fixture_path}")
        fixtures.append(CrossModalFixture(str(item["label"]), modality, fixture_path.resolve()))
    if len(fixtures) < 2:
        raise ValueError("at least two fixtures are required")
    return fixtures


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.all(np.isfinite(vector)) or norm <= 1e-12:
        raise ValueError("embedder returned a non-finite or zero vector")
    return vector / norm


def _pairs(fixtures, similarity):
    return [{
        "left": {"label": fixtures[i].label, "modality": fixtures[i].modality, "path": str(fixtures[i].path)},
        "right": {"label": fixtures[j].label, "modality": fixtures[j].modality, "path": str(fixtures[j].path)},
        "same_label": fixtures[i].label == fixtures[j].label,
        "cross_modal": fixtures[i].modality != fixtures[j].modality,
        "cosine_similarity": float(similarity[i, j]),
    } for i in range(len(fixtures)) for j in range(i + 1, len(fixtures))]


def _mean(values) -> float | None:
    return float(np.mean(values)) if values else None


def save_fixture_embeddings(path: str | Path, fixtures: Sequence[CrossModalFixture], matrix: np.ndarray) -> None:
    """Persist normalized embeddings and identity metadata without object arrays."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        vectors=np.asarray(matrix, dtype=np.float32),
        labels=np.asarray([item.label for item in fixtures], dtype=np.str_),
        modalities=np.asarray([item.modality for item in fixtures], dtype=np.str_),
        paths=np.asarray([str(item.path) for item in fixtures], dtype=np.str_),
    )


def run_crossmodal_evaluation(
    fixtures: Sequence[CrossModalFixture], embedder: MultimodalEmbedder, *, seed: int = 42,
    embeddings_output: str | Path | None = None,
) -> dict[str, Any]:
    if len(fixtures) < 2:
        raise ValueError("at least two fixtures are required")
    vectors = [_normalize(embedder.embed_fixture(item)) for item in fixtures]
    dimensions = {len(v) for v in vectors}
    if len(dimensions) != 1:
        raise ValueError(f"embedding dimensions disagree: {sorted(dimensions)}")
    matrix = np.stack(vectors)
    if embeddings_output is not None:
        save_fixture_embeddings(embeddings_output, fixtures, matrix)
    similarity = matrix @ matrix.T
    pairs = _pairs(fixtures, similarity)
    matched = [p["cosine_similarity"] for p in pairs if p["cross_modal"] and p["same_label"]]
    unmatched = [p["cosine_similarity"] for p in pairs if p["cross_modal"] and not p["same_label"]]
    rng = np.random.default_rng(seed)
    labels = np.asarray([f.label for f in fixtures], dtype=object)
    shuffled = labels[rng.permutation(len(labels))]
    hits, shuffled_hits, chance_probabilities = [], [], []
    for i, fixture in enumerate(fixtures):
        candidates = [j for j, other in enumerate(fixtures) if other.modality != fixture.modality]
        if not any(fixtures[j].label == fixture.label for j in candidates):
            continue
        nearest = max(candidates, key=lambda j: float(similarity[i, j]))
        hits.append(fixtures[nearest].label == fixture.label)
        shuffled_hits.append(shuffled[nearest] == shuffled[i])
        # Chance is over semantic classes, not fixture frequency. This remains
        # meaningful when labels have repeated images or paraphrases.
        chance_probabilities.append(1.0 / len({fixtures[j].label for j in candidates}))
    random = rng.normal(size=matrix.shape).astype(np.float32)
    random /= np.maximum(np.linalg.norm(random, axis=1, keepdims=True), 1e-12)
    random_pairs = _pairs(fixtures, random @ random.T)
    random_similarity = random @ random.T
    random_hits = []
    for i, fixture in enumerate(fixtures):
        candidates = [j for j, other in enumerate(fixtures) if other.modality != fixture.modality]
        if not any(fixtures[j].label == fixture.label for j in candidates):
            continue
        nearest = max(candidates, key=lambda j: float(random_similarity[i, j]))
        random_hits.append(fixtures[nearest].label == fixture.label)
    random_matched = [p["cosine_similarity"] for p in random_pairs if p["cross_modal"] and p["same_label"]]
    random_unmatched = [p["cosine_similarity"] for p in random_pairs if p["cross_modal"] and not p["same_label"]]
    matched_mean, unmatched_mean = _mean(matched), _mean(unmatched)
    return {
        "schema_version": 2, "seed": seed, "fixture_count": len(fixtures),
        "dimensions": dimensions.pop(), "modalities": sorted({f.modality for f in fixtures}),
        "metrics": {
            "matched_cross_modal_cosine_mean": matched_mean,
            "unmatched_cross_modal_cosine_mean": unmatched_mean,
            "matched_unmatched_margin": matched_mean - unmatched_mean if matched_mean is not None and unmatched_mean is not None else None,
            "cross_modal_top1_label_accuracy": _mean(hits), "eligible_retrieval_queries": len(hits),
        },
        "controls": {
            "random_vector_matched_cosine_mean": _mean(random_matched),
            "random_vector_unmatched_cosine_mean": _mean(random_unmatched),
            "random_vector_top1_label_accuracy": _mean(random_hits),
            "shuffled_label_top1_accuracy": _mean(shuffled_hits),
            "analytical_chance_top1_accuracy": _mean(chance_probabilities),
        }, "pairs": pairs,
    }


def evaluate_crossmodal_manifest(manifest, output, *, embedder=None, model="gemini-embedding-2", dimensions=768, seed=42, embeddings_output=None):
    fixtures = load_crossmodal_fixtures(manifest)
    report = run_crossmodal_evaluation(
        fixtures, embedder or GeminiCrossModalEmbedder(model, dimensions),
        seed=seed, embeddings_output=embeddings_output,
    )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
