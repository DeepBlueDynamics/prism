from __future__ import annotations

import json

import numpy as np

from graph_vector_drafter.crossmodal import CrossModalFixture, save_fixture_embeddings
from graph_vector_drafter.fidelity import _balanced_split, _geometry, _neighbor_metrics, run_fidelity_evaluation


def make_inputs(tmp_path):
    fixtures, vectors, items = [], [], []
    for label_index, label in enumerate(("orange", "dog", "violin")):
        for modality_index, modality in enumerate(("text", "image", "audio")):
            for variant in range(3):
                path = tmp_path / f"{label}-{modality}-{variant}.dat"
                path.write_bytes(b"fixture")
                fixtures.append(CrossModalFixture(label, modality, path.resolve()))
                vector = np.zeros(12, dtype=np.float32)
                vector[label_index] = 1
                vector[3 + modality_index] = .03
                vector[6 + variant] = .01
                vectors.append(vector / np.linalg.norm(vector))
                items.append({"label": label, "modality": modality, "path": path.name})
    manifest = tmp_path / "fixtures.json"
    manifest.write_text(json.dumps({"fixtures": items}))
    embeddings = tmp_path / "embeddings.npz"
    save_fixture_embeddings(embeddings, fixtures, np.stack(vectors))
    return manifest, embeddings


def test_balanced_split_keeps_every_group_on_both_sides():
    labels = np.repeat(np.asarray(["a", "b"]), 6)
    modalities = np.tile(np.repeat(np.asarray(["text", "image"]), 3), 2)
    train, test = _balanced_split(labels, modalities, 42, .2)
    for label in ("a", "b"):
        for modality in ("text", "image"):
            group = (labels == label) & (modalities == modality)
            assert np.any(train & group) and np.any(test & group)


def test_fidelity_report_covers_compression_quantization_and_noise(tmp_path):
    manifest, embeddings = make_inputs(tmp_path)
    output = tmp_path / "fidelity.json"
    report = run_fidelity_evaluation(manifest, embeddings, output, dimensions=(1, 2, 4, 12))
    assert json.loads(output.read_text()) == report
    assert report["train_examples"] + report["test_examples"] == 27
    assert report["full_space"]["semantic"]["accuracy"] == 1.0
    assert {item["method"] for item in report["compression"]} == {"pca", "mrl_prefix"}
    assert {item["method"] for item in report["quantization"]} == {"float16", "symmetric_int8_per_vector"}
    assert len(report["noise"]) == 6
    for item in report["compression"]:
        assert 0 <= item["geometry"]["cosine_pearson"] <= 1
        assert "neighbor_recall_at_10" in item["neighbors"]
        assert len(item["semantic"]["accuracy_wilson_95"]) == 2


def test_scalable_metrics_sample_pairs_and_block_exact_neighbors():
    rng = np.random.default_rng(7)
    reference_train = rng.normal(size=(31, 12))
    reference_test = rng.normal(size=(11, 12))
    candidate_train = reference_train + rng.normal(0, .01, reference_train.shape)
    candidate_test = reference_test + rng.normal(0, .01, reference_test.shape)
    metrics = _neighbor_metrics(reference_train, reference_test, candidate_train, candidate_test,
                                (1, 5, 10), block_size=3)
    ref_order = np.argsort(-(reference_test / np.linalg.norm(reference_test, axis=1, keepdims=True)
                             @ (reference_train / np.linalg.norm(reference_train, axis=1, keepdims=True)).T), axis=1)
    got_order = np.argsort(-(candidate_test / np.linalg.norm(candidate_test, axis=1, keepdims=True)
                             @ (candidate_train / np.linalg.norm(candidate_train, axis=1, keepdims=True)).T), axis=1)
    for k in (1, 5, 10):
        expected = np.mean([len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ref_order, got_order)])
        assert np.isclose(metrics[f"neighbor_recall_at_{k}"], expected)
    geometry = _geometry(np.vstack([reference_train, reference_test]),
                         np.vstack([candidate_train, candidate_test]), max_pairs=100, seed=7)
    assert geometry["evaluated_pairs"] == 100
    assert geometry["available_pairs"] == 861
