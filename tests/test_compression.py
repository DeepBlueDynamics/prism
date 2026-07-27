from __future__ import annotations

import json
import numpy as np

from graph_vector_drafter.compression import _fit_pca, run_compression_sweep
from graph_vector_drafter.crossmodal import CrossModalFixture, save_fixture_embeddings


def make_inputs(tmp_path):
    labels = ("orange", "dog", "violin")
    modalities = ("text", "image", "audio")
    fixtures, vectors, items = [], [], []
    for label_index, label in enumerate(labels):
        for modality_index, modality in enumerate(modalities):
            path = tmp_path / f"{label}-{modality}.dat"
            path.write_bytes(b"fixture")
            fixtures.append(CrossModalFixture(label, modality, path.resolve()))
            vector = np.zeros(6, dtype=np.float32)
            vector[label_index] = 1
            vector[3 + modality_index] = .05
            vectors.append(vector / np.linalg.norm(vector))
            items.append({"label": label, "modality": modality, "path": path.name})
    manifest = tmp_path / "fixtures.json"
    manifest.write_text(json.dumps({"fixtures": items}))
    embeddings = tmp_path / "embeddings.npz"
    save_fixture_embeddings(embeddings, fixtures, np.stack(vectors))
    return manifest, embeddings


def test_pca_sweep_is_leakage_safe_and_reports_all_folds(tmp_path):
    manifest, embeddings = make_inputs(tmp_path)
    output = tmp_path / "compression.json"
    report = run_compression_sweep(manifest, embeddings, output, dimensions=(1, 2, 4, 6))
    assert json.loads(output.read_text()) == report
    assert {fold["held_out_modality"] for fold in report["folds"]} == {"text", "image", "audio"}
    for fold in report["folds"]:
        assert fold["train_examples"] == 6 and fold["test_examples"] == 3
        assert max(item["dimensions"] for item in fold["pca"]) <= fold["train_rank"]
        assert [item["explained_variance_ratio"] for item in fold["pca"]] == sorted(
            item["explained_variance_ratio"] for item in fold["pca"]
        )
        assert all("test_outlier_rate" in item for item in fold["pca"])
        assert fold["mrl_prefix"][-1]["dimensions"] == 6


def test_pca_eigenvalues_are_descending():
    matrix = np.asarray([[0, 0, 0], [10, 0, 0], [20, 1, 0], [30, 0, .1]], dtype=np.float64)
    _, _, eigenvalues, rank = _fit_pca(matrix)
    assert rank == 3
    assert np.all(np.diff(eigenvalues) <= 0)
