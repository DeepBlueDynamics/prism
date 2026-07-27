from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class PipelineConfig:
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-2"
    embedding_task_name: str = "question answering"
    embedding_dimensions: int = 768
    pca_dimensions: int = 64
    outlier_percentile: float = 95.0
    knn_k: int = 8
    community_iterations: int = 30
    community_probe_count: int = 32
    sparse_top_k: int = 5
    dense_top_k: int = 5
    outlier_route_threshold: float = 0.25
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.embedding_provider not in {"gemini", "hashing"}:
            raise ValueError("embedding_provider must be 'gemini' or 'hashing'")
        if not self.embedding_task_name.strip():
            raise ValueError("embedding_task_name cannot be empty")
        if self.embedding_dimensions < 2:
            raise ValueError("embedding_dimensions must be >= 2")
        if self.pca_dimensions < 1:
            raise ValueError("pca_dimensions must be >= 1")
        if not 0 < self.outlier_percentile < 100:
            raise ValueError("outlier_percentile must be between 0 and 100")
        if self.knn_k < 1:
            raise ValueError("knn_k must be >= 1")
        if self.community_probe_count < 1:
            raise ValueError("community_probe_count must be >= 1")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
