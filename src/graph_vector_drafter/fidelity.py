from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .compression import _fit_pca, _normalize
from .label_drafter import _accuracy, _fit_ridge, _load_embeddings, _predict


DEFAULT_DIMENSIONS = (8, 16, 32, 64, 128, 256, 384, 512, 768)


def _balanced_split(labels: np.ndarray, modalities: np.ndarray, seed: int, fraction: float):
    rng = np.random.default_rng(seed)
    train = np.ones(len(labels), dtype=bool)
    for label in np.unique(labels):
        for modality in np.unique(modalities):
            indices = np.flatnonzero((labels == label) & (modalities == modality))
            if len(indices) < 2:
                raise ValueError(f"need at least two fixtures for {label}/{modality}")
            count = max(1, int(round(len(indices) * fraction)))
            count = min(count, len(indices) - 1)
            train[rng.permutation(indices)[:count]] = False
    return train, ~train


def _wilson(correct: int, total: int) -> list[float]:
    if total == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [float(max(0, center - radius)), float(min(1, center + radius))]


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _geometry(reference: np.ndarray, candidate: np.ndarray, *, seed: int = 42,
              max_pairs: int = 200_000) -> dict[str, float]:
    reference, candidate = _normalize(reference), _normalize(candidate)
    pair_count = len(reference) * (len(reference) - 1) // 2
    if pair_count <= max_pairs:
        left, right = np.triu_indices(len(reference), 1)
    else:
        rng = np.random.default_rng(seed)
        left = rng.integers(0, len(reference), size=max_pairs)
        right = rng.integers(0, len(reference) - 1, size=max_pairs)
        right += right >= left
    ref_values = np.sum(reference[left] * reference[right], axis=1)
    got_values = np.sum(candidate[left] * candidate[right], axis=1)
    error = np.abs(ref_values - got_values)
    pearson = np.corrcoef(ref_values, got_values)[0, 1] if len(ref_values) > 1 else 1.0
    spearman = np.corrcoef(_ranks(ref_values), _ranks(got_values))[0, 1] if len(ref_values) > 1 else 1.0
    return {
        "cosine_pearson": float(np.nan_to_num(pearson)),
        "cosine_spearman": float(np.nan_to_num(spearman)),
        "cosine_mae": float(np.mean(error)),
        "cosine_error_p95": float(np.percentile(error, 95)),
        "cosine_error_max": float(np.max(error)),
        "evaluated_pairs": int(len(ref_values)),
        "available_pairs": int(pair_count),
    }


def _neighbor_metrics(reference_train: np.ndarray, reference_test: np.ndarray,
                      candidate_train: np.ndarray, candidate_test: np.ndarray,
                      ks: Sequence[int], block_size: int = 256) -> dict[str, float]:
    reference_train, reference_test = _normalize(reference_train), _normalize(reference_test)
    candidate_train, candidate_test = _normalize(candidate_train), _normalize(candidate_test)
    actual = {int(requested): min(int(requested), reference_train.shape[0]) for requested in ks}
    largest = max(actual.values())
    totals = {requested: 0.0 for requested in actual}
    for start in range(0, len(reference_test), block_size):
        stop = min(start + block_size, len(reference_test))
        ref_scores = reference_test[start:stop] @ reference_train.T
        got_scores = candidate_test[start:stop] @ candidate_train.T
        ref_top = np.argpartition(-ref_scores, largest - 1, axis=1)[:, :largest]
        got_top = np.argpartition(-got_scores, largest - 1, axis=1)[:, :largest]
        for requested, k in actual.items():
            # Sort only the small top-k candidate pool, preserving exact recall
            # while bounding the large score matrix to one query block.
            ref = np.take_along_axis(ref_top, np.argsort(-np.take_along_axis(ref_scores, ref_top, axis=1), axis=1), axis=1)[:, :k]
            got = np.take_along_axis(got_top, np.argsort(-np.take_along_axis(got_scores, got_top, axis=1), axis=1), axis=1)[:, :k]
            totals[requested] += sum(len(set(a) & set(b)) / k for a, b in zip(ref, got))
    return {f"neighbor_recall_at_{requested}": float(total / len(reference_test))
            for requested, total in totals.items()}


def _semantic(train_x, test_x, train_labels, test_labels, classes, regularization):
    prediction = _predict(test_x, _fit_ridge(train_x, train_labels, classes, regularization), classes)
    correct = int(np.sum(prediction == test_labels))
    return {
        "accuracy": correct / len(test_labels),
        "accuracy_wilson_95": _wilson(correct, len(test_labels)),
        "prediction_agreement_with_full": None,
        "predictions": prediction,
    }


def _quantize_int8(matrix: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(matrix), axis=1, keepdims=True) / 127.0
    scale = np.maximum(scale, 1e-12)
    return np.round(matrix / scale).clip(-127, 127).astype(np.int8).astype(np.float32) * scale


def run_fidelity_evaluation(
    manifest: str | Path,
    embeddings: str | Path,
    output: str | Path,
    *,
    dimensions: Sequence[int] = DEFAULT_DIMENSIONS,
    seed: int = 42,
    test_fraction: float = 0.2,
    regularization: float = 1e-2,
    outlier_percentile: float = 95.0,
    max_geometry_pairs: int = 200_000,
    neighbor_block_size: int = 256,
) -> dict[str, Any]:
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    if max_geometry_pairs < 1 or neighbor_block_size < 1:
        raise ValueError("geometry pair limit and neighbor block size must be positive")
    vectors, labels, modalities = _load_embeddings(manifest, embeddings)
    train_mask, test_mask = _balanced_split(labels, modalities, seed, test_fraction)
    train, test = vectors[train_mask], vectors[test_mask]
    train_labels, test_labels = labels[train_mask], labels[test_mask]
    classes = np.unique(labels)
    full = _semantic(train, test, train_labels, test_labels, classes, regularization)
    full_predictions = full.pop("predictions")
    requested = sorted({min(int(d), vectors.shape[1]) for d in dimensions if int(d) > 0})
    mean, components, eigenvalues, rank = _fit_pca(train.astype(np.float64))
    total_variance = max(float(eigenvalues.sum()), 1e-12)
    methods = []

    def evaluate(name, dimension, transformed_train, transformed_test, extra=None):
        semantic = _semantic(transformed_train, transformed_test, train_labels, test_labels, classes, regularization)
        predictions = semantic.pop("predictions")
        semantic["prediction_agreement_with_full"] = _accuracy(predictions, full_predictions)
        combined = np.vstack([transformed_train, transformed_test])
        reference = np.vstack([train, test])
        entry = {
            "method": name, "dimensions": int(dimension),
            "storage_bytes_per_vector_float32": int(dimension) * 4,
            "geometry": _geometry(reference, combined, seed=seed, max_pairs=max_geometry_pairs),
            "neighbors": _neighbor_metrics(train, test, transformed_train, transformed_test, (1, 5, 10), neighbor_block_size),
            "semantic": semantic,
        }
        if extra:
            entry.update(extra)
        methods.append(entry)

    for dimension in sorted({min(d, rank) for d in requested if min(d, rank) > 0}):
        basis = components[:dimension]
        train_pca, test_pca = (train - mean) @ basis.T, (test - mean) @ basis.T
        train_reconstruction = train_pca @ basis + mean
        test_reconstruction = test_pca @ basis + mean
        train_residual = np.linalg.norm(train - train_reconstruction, axis=1)
        test_residual = np.linalg.norm(test - test_reconstruction, axis=1)
        threshold = float(np.percentile(train_residual, outlier_percentile))
        evaluate("pca", dimension, train_pca, test_pca, {
            "explained_variance_ratio": float(eigenvalues[:dimension].sum() / total_variance),
            "outlier_test_rate": float(np.mean(test_residual > threshold)),
            "residual_train_mean": float(np.mean(train_residual)),
            "residual_test_mean": float(np.mean(test_residual)),
        })
    for dimension in requested:
        evaluate("mrl_prefix", dimension, train[:, :dimension], test[:, :dimension])

    quantization = []
    for name, converted, bytes_per_dimension in (
        ("float16", vectors.astype(np.float16).astype(np.float32), 2),
        ("symmetric_int8_per_vector", _quantize_int8(vectors), 1),
    ):
        candidate_train, candidate_test = converted[train_mask], converted[test_mask]
        semantic = _semantic(candidate_train, candidate_test, train_labels, test_labels, classes, regularization)
        predictions = semantic.pop("predictions")
        semantic["prediction_agreement_with_full"] = _accuracy(predictions, full_predictions)
        quantization.append({
            "method": name,
            "storage_bytes_per_vector": vectors.shape[1] * bytes_per_dimension,
            "geometry": _geometry(vectors, converted, seed=seed, max_pairs=max_geometry_pairs),
            "neighbors": _neighbor_metrics(train, test, candidate_train, candidate_test, (1, 5, 10), neighbor_block_size),
            "semantic": semantic,
        })

    rng = np.random.default_rng(seed + 1)
    noise = []
    for sigma in (0.001, 0.005, 0.01, 0.025, 0.05, 0.1):
        perturbed = _normalize(vectors + rng.normal(0, sigma, vectors.shape).astype(np.float32))
        semantic = _semantic(train, perturbed[test_mask], train_labels, test_labels, classes, regularization)
        predictions = semantic.pop("predictions")
        semantic["prediction_agreement_with_full"] = _accuracy(predictions, full_predictions)
        noise.append({
            "sigma": sigma,
            "neighbors": _neighbor_metrics(train, test, train, perturbed[test_mask], (1, 5, 10), neighbor_block_size),
            "semantic": semantic,
        })

    report = {
        "schema_version": 1,
        "experiment": "balanced-multimodal-fidelity-stress-test",
        "protocol": "deterministic stratified holdout within every label/modality group; PCA fit on training only",
        "scaling": {"max_geometry_pairs": max_geometry_pairs, "neighbor_block_size": neighbor_block_size},
        "examples": len(vectors), "train_examples": int(train_mask.sum()), "test_examples": int(test_mask.sum()),
        "labels": classes.tolist(), "modalities": np.unique(modalities).tolist(),
        "embedding_dimensions": vectors.shape[1], "pca_train_rank": rank,
        "full_space": {"semantic": full, "storage_bytes_per_vector_float32": vectors.shape[1] * 4},
        "compression": methods, "quantization": quantization, "noise": noise,
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
