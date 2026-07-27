from __future__ import annotations

import numpy as np


class PCAGate:
    def __init__(self, dimensions: int, percentile: float = 95.0) -> None:
        self.dimensions = dimensions
        self.percentile = percentile
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, vectors: np.ndarray) -> "PCAGate":
        if vectors.ndim != 2 or len(vectors) < 2:
            raise ValueError("PCA needs a 2D matrix with at least two rows")
        self.mean_ = vectors.mean(axis=0)
        centered = vectors - self.mean_
        max_rank = min(centered.shape[0] - 1, centered.shape[1])
        rank = min(self.dimensions, max_rank)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        self.components_ = vt[:rank].astype(np.float32)
        errors = self.reconstruction_error(vectors)
        self.threshold_ = float(np.percentile(errors, self.percentile))
        return self

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return ((vectors - self.mean_) @ self.components_.T).astype(np.float32)

    def inverse_transform(self, coordinates: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return coordinates @ self.components_ + self.mean_

    def reconstruction_error(self, vectors: np.ndarray) -> np.ndarray:
        coordinates = self.transform(vectors)
        reconstructed = self.inverse_transform(coordinates)
        return np.linalg.norm(vectors - reconstructed, axis=1)

    def split(self, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.threshold_ is None:
            raise RuntimeError("PCA gate is not fitted")
        errors = self.reconstruction_error(vectors)
        outliers = errors > self.threshold_
        return self.transform(vectors), errors, outliers

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA gate is not fitted")
