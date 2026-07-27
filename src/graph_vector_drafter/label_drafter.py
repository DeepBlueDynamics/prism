from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .crossmodal import load_crossmodal_fixtures


def _load_embeddings(manifest: str | Path, embeddings: str | Path):
    fixtures = load_crossmodal_fixtures(manifest)
    with np.load(embeddings, allow_pickle=False) as archive:
        required = {"vectors", "labels", "modalities", "paths"}
        if not required.issubset(archive.files):
            raise ValueError(f"embedding archive is missing: {sorted(required - set(archive.files))}")
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.str_)
        modalities = np.asarray(archive["modalities"], dtype=np.str_)
        paths = np.asarray(archive["paths"], dtype=np.str_)
    expected = (
        np.asarray([f.label for f in fixtures], dtype=np.str_),
        np.asarray([f.modality for f in fixtures], dtype=np.str_),
        np.asarray([str(f.path) for f in fixtures], dtype=np.str_),
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(fixtures):
        raise ValueError("embedding matrix shape does not match manifest")
    if not all(np.array_equal(actual, wanted) for actual, wanted in zip((labels, modalities, paths), expected)):
        raise ValueError("embedding archive metadata does not match manifest order")
    if not np.all(np.isfinite(vectors)):
        raise ValueError("embedding archive contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("embedding archive contains zero vectors")
    return vectors / norms, labels, modalities


def _fit_ridge(x: np.ndarray, y: np.ndarray, classes: np.ndarray, regularization: float) -> np.ndarray:
    targets = (y[:, None] == classes[None, :]).astype(np.float64)
    design = np.column_stack([x.astype(np.float64), np.ones(len(x))])
    penalty = np.eye(design.shape[1], dtype=np.float64) * regularization
    penalty[-1, -1] = 0.0
    return np.linalg.solve(design.T @ design + penalty, design.T @ targets)


def _predict(x: np.ndarray, weights: np.ndarray, classes: np.ndarray) -> np.ndarray:
    design = np.column_stack([x.astype(np.float64), np.ones(len(x))])
    return classes[np.argmax(design @ weights, axis=1)]


def _accuracy(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(predicted == actual))


def train_label_drafter(
    manifest: str | Path,
    embeddings: str | Path,
    output_directory: str | Path,
    *,
    seed: int = 42,
    regularization: float = 1e-2,
) -> dict[str, Any]:
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    vectors, labels, modalities = _load_embeddings(manifest, embeddings)
    classes = np.unique(labels)
    modality_names = np.unique(modalities)
    if len(classes) < 2 or len(modality_names) < 2:
        raise ValueError("label drafting requires at least two labels and two modalities")
    rng = np.random.default_rng(seed)
    random_vectors = rng.normal(size=vectors.shape).astype(np.float32)
    random_vectors /= np.linalg.norm(random_vectors, axis=1, keepdims=True)
    shuffled_labels = labels[rng.permutation(len(labels))]
    folds = []
    all_predictions, all_actual = [], []
    random_predictions, shuffled_predictions = [], []
    for held_out in modality_names:
        test = modalities == held_out
        train = ~test
        missing = set(classes) - set(labels[train])
        if missing:
            raise ValueError(f"training fold without {held_out} lacks labels: {sorted(missing)}")
        weights = _fit_ridge(vectors[train], labels[train], classes, regularization)
        predicted = _predict(vectors[test], weights, classes)
        random_weights = _fit_ridge(random_vectors[train], labels[train], classes, regularization)
        random_predicted = _predict(random_vectors[test], random_weights, classes)
        shuffled_weights = _fit_ridge(vectors[train], shuffled_labels[train], classes, regularization)
        shuffled_predicted = _predict(vectors[test], shuffled_weights, classes)
        folds.append({
            "held_out_modality": str(held_out), "examples": int(test.sum()),
            "accuracy": _accuracy(predicted, labels[test]),
            "random_vector_accuracy": _accuracy(random_predicted, labels[test]),
            "shuffled_label_accuracy": _accuracy(shuffled_predicted, labels[test]),
            "predictions": [
                {"actual": str(actual), "predicted": str(guess)}
                for actual, guess in zip(labels[test], predicted)
            ],
        })
        all_predictions.extend(predicted.tolist()); all_actual.extend(labels[test].tolist())
        random_predictions.extend(random_predicted.tolist()); shuffled_predictions.extend(shuffled_predicted.tolist())

    final_weights = _fit_ridge(vectors, labels, classes, regularization)
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "label_drafter.npz"
    np.savez_compressed(
        model_path, weights=final_weights.astype(np.float32), classes=classes.astype(np.str_),
        embedding_dimensions=np.asarray([vectors.shape[1]], dtype=np.int64),
    )
    report = {
        "schema_version": 1, "experiment": "leave-one-modality-out-label-drafter",
        "seed": seed, "regularization": regularization,
        "examples": len(labels), "embedding_dimensions": vectors.shape[1],
        "labels": classes.tolist(), "modalities": modality_names.tolist(),
        "metrics": {
            "accuracy": _accuracy(np.asarray(all_predictions), np.asarray(all_actual)),
            "random_vector_accuracy": _accuracy(np.asarray(random_predictions), np.asarray(all_actual)),
            "shuffled_label_accuracy": _accuracy(np.asarray(shuffled_predictions), np.asarray(all_actual)),
            "analytical_chance_accuracy": 1.0 / len(classes),
        },
        "folds": folds,
        "artifacts": {"model": str(model_path.resolve()), "embeddings": str(Path(embeddings).resolve())},
    }
    report_path = output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
