#!/usr/bin/env python3
"""Create a projection-training artifact from a corpus and cached embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from graph_vector_drafter.compression import _fit_pca


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("embeddings")
    parser.add_argument("output_directory")
    parser.add_argument("--dimensions", type=int, default=128)
    args = parser.parse_args()
    items = [json.loads(line) for line in Path(args.corpus).read_text(encoding="utf-8").splitlines() if line.strip()]
    with np.load(args.embeddings, allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        ids = np.asarray(archive["ids"], dtype=np.str_)
    expected = np.asarray([item["id"] for item in items], dtype=np.str_)
    if not np.array_equal(ids, expected) or len(vectors) != len(items):
        raise ValueError("embedding identities do not match corpus order")
    train = np.asarray([item["metadata"].get("split") == "train" for item in items])
    if not np.any(train):
        raise ValueError("corpus has no declared training split")
    mean, components, eigenvalues, rank = _fit_pca(vectors[train].astype(np.float64))
    dimensions = min(args.dimensions, rank)
    coordinates = (vectors - mean) @ components[:dimensions].T
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "index.npz", coordinates=coordinates.astype(np.float32),
                        pca_mean=mean.astype(np.float32), pca_components=components[:dimensions].astype(np.float32),
                        pca_eigenvalues=eigenvalues[:dimensions].astype(np.float32))
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "artifact": "projection-training-index",
        "documents": items, "embedding_dimensions": vectors.shape[1],
        "coordinate_dimensions": dimensions, "pca_fit_split": "train",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"documents": len(items), "dimensions": dimensions, "train_rank": rank}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
