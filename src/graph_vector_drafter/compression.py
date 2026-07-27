from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .label_drafter import _accuracy, _fit_ridge, _load_embeddings, _predict


DEFAULT_DIMENSIONS = (8, 16, 32, 64, 128, 256, 384, 512, 768)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _distribution(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)), "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)), "max": float(np.max(values)),
    }


def _retrieval(query: np.ndarray, candidates: np.ndarray, query_labels: np.ndarray, candidate_labels: np.ndarray):
    similarity = _normalize(query) @ _normalize(candidates).T
    nearest = np.argmax(similarity, axis=1)
    return nearest, _accuracy(candidate_labels[nearest], query_labels)


def _fit_pca(train: np.ndarray):
    mean = train.mean(axis=0)
    centered = train - mean
    # SVD returns singular values in descending order. Keeping this explicit
    # avoids the common np.linalg.eigh ascending-eigenvalue failure mode.
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = singular_values ** 2 / max(len(train) - 1, 1)
    if np.any(np.diff(eigenvalues) > 1e-10):
        raise RuntimeError("PCA eigenvalues are not descending")
    tolerance = np.finfo(np.float64).eps * max(centered.shape) * (singular_values[0] if len(singular_values) else 0)
    rank = int(np.sum(singular_values > tolerance))
    return mean, components, eigenvalues, rank


def _semantic_accuracy(train_x, test_x, train_labels, test_labels, classes, regularization):
    weights = _fit_ridge(train_x, train_labels, classes, regularization)
    return _accuracy(_predict(test_x, weights, classes), test_labels)


def run_compression_sweep(
    manifest: str | Path,
    embeddings: str | Path,
    output: str | Path,
    *,
    dimensions: Sequence[int] = DEFAULT_DIMENSIONS,
    regularization: float = 1e-2,
    outlier_percentile: float = 95.0,
) -> dict[str, Any]:
    requested = sorted(set(int(value) for value in dimensions if int(value) > 0))
    if not requested:
        raise ValueError("at least one positive compression dimension is required")
    if not 0 < outlier_percentile < 100:
        raise ValueError("outlier_percentile must be between 0 and 100")
    vectors, labels, modalities = _load_embeddings(manifest, embeddings)
    classes = np.unique(labels)
    folds = []
    for held_out in np.unique(modalities):
        test_mask = modalities == held_out
        train_mask = ~test_mask
        train, test = vectors[train_mask], vectors[test_mask]
        train_labels, test_labels = labels[train_mask], labels[test_mask]
        full_neighbors, full_accuracy = _retrieval(test, train, test_labels, train_labels)
        mean, components, eigenvalues, rank = _fit_pca(train.astype(np.float64))
        total_variance = float(eigenvalues.sum())
        fold = {
            "held_out_modality": str(held_out), "train_examples": int(train_mask.sum()),
            "test_examples": int(test_mask.sum()), "train_rank": rank,
            "full_space": {
                "retrieval_top1_label_accuracy": full_accuracy,
                "label_drafter_accuracy": _semantic_accuracy(train, test, train_labels, test_labels, classes, regularization),
            },
            "pca": [], "mrl_prefix": [],
        }
        actual_pca_dimensions = sorted({min(value, rank) for value in requested if min(value, rank) > 0})
        centered_train, centered_test = train - mean, test - mean
        for dimension in actual_pca_dimensions:
            basis = components[:dimension]
            projected_train = centered_train @ basis.T
            projected_test = centered_test @ basis.T
            reconstructed_train = projected_train @ basis + mean
            reconstructed_test = projected_test @ basis + mean
            train_residual = np.linalg.norm(train - reconstructed_train, axis=1)
            test_residual = np.linalg.norm(test - reconstructed_test, axis=1)
            threshold = float(np.percentile(train_residual, outlier_percentile))
            neighbors, retrieval_accuracy = _retrieval(projected_test, projected_train, test_labels, train_labels)
            fold["pca"].append({
                "dimensions": dimension,
                "explained_variance_ratio": float(eigenvalues[:dimension].sum() / max(total_variance, 1e-12)),
                "retrieval_top1_label_accuracy": retrieval_accuracy,
                "full_neighbor_recall_at_1": float(np.mean(neighbors == full_neighbors)),
                "label_drafter_accuracy": _semantic_accuracy(projected_train, projected_test, train_labels, test_labels, classes, regularization),
                "residual_error": {"train": _distribution(train_residual), "test": _distribution(test_residual)},
                "outlier_threshold": threshold,
                "test_outlier_rate": float(np.mean(test_residual > threshold)),
            })
        for dimension in sorted({min(value, vectors.shape[1]) for value in requested}):
            prefix_train, prefix_test = train[:, :dimension], test[:, :dimension]
            neighbors, retrieval_accuracy = _retrieval(prefix_test, prefix_train, test_labels, train_labels)
            fold["mrl_prefix"].append({
                "dimensions": dimension,
                "retrieval_top1_label_accuracy": retrieval_accuracy,
                "full_neighbor_recall_at_1": float(np.mean(neighbors == full_neighbors)),
                "label_drafter_accuracy": _semantic_accuracy(prefix_train, prefix_test, train_labels, test_labels, classes, regularization),
            })
        folds.append(fold)
    report = {
        "schema_version": 1, "experiment": "pca-mrl-compression-sweep",
        "embedding_dimensions": vectors.shape[1], "requested_dimensions": requested,
        "outlier_percentile": outlier_percentile,
        "protocol": "leave-one-modality-out; PCA fitted on training fold only; MRL uses cached native prefix then renormalizes",
        "folds": folds,
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
