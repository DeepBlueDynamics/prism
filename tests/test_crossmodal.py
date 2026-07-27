import json
import numpy as np
import pytest
from graph_vector_drafter.crossmodal import load_crossmodal_fixtures, run_crossmodal_evaluation, evaluate_crossmodal_manifest
from graph_vector_drafter.label_drafter import train_label_drafter

class FakeEmbedder:
    dimensions = 3
    def embed_fixture(self, fixture):
        vectors = {"orange": [10, .1, 0], "dog": [.1, 10, 0]}
        result = np.asarray(vectors[fixture.label], dtype=np.float32)
        result[2] = {"text": 0, "image": .01, "audio": .02}[fixture.modality]
        return result

def make_manifest(tmp_path):
    items = []
    for label in ("orange", "dog"):
        for modality, suffix in (("text", ".txt"), ("image", ".png"), ("audio", ".wav")):
            path = tmp_path / f"{label}-{modality}{suffix}"
            path.write_bytes(b"fixture")
            items.append({"label": label, "modality": modality, "path": path.name})
    manifest = tmp_path / "fixtures.json"
    manifest.write_text(json.dumps({"fixtures": items}))
    return manifest

def test_metrics_controls_and_json_output(tmp_path):
    manifest = make_manifest(tmp_path)
    fixtures = load_crossmodal_fixtures(manifest)
    report = run_crossmodal_evaluation(fixtures, FakeEmbedder(), seed=7)
    assert report == run_crossmodal_evaluation(fixtures, FakeEmbedder(), seed=7)
    assert report["metrics"]["cross_modal_top1_label_accuracy"] == 1.0
    assert report["metrics"]["matched_unmatched_margin"] > .9
    assert report["controls"]["analytical_chance_top1_accuracy"] == .5
    assert report["controls"]["random_vector_top1_label_accuracy"] is not None
    assert len(report["pairs"]) == 15
    output = tmp_path / "report.json"
    embeddings = tmp_path / "embeddings.npz"
    assert evaluate_crossmodal_manifest(
        manifest, output, embedder=FakeEmbedder(), embeddings_output=embeddings,
    ) == json.loads(output.read_text())
    with np.load(embeddings, allow_pickle=False) as archive:
        assert archive["vectors"].dtype == np.float32
        assert archive["labels"].dtype.kind == "U"
        assert np.allclose(np.linalg.norm(archive["vectors"], axis=1), 1.0)

    drafter = train_label_drafter(manifest, embeddings, tmp_path / "drafter", seed=7)
    assert drafter["metrics"]["accuracy"] == 1.0
    assert drafter["metrics"]["analytical_chance_accuracy"] == .5
    assert len(drafter["folds"]) == 3
    assert json.loads((tmp_path / "drafter" / "metrics.json").read_text()) == drafter
    with np.load(tmp_path / "drafter" / "label_drafter.npz", allow_pickle=False) as model:
        assert model["classes"].dtype.kind == "U"
        assert model["weights"].shape == (4, 2)

def test_manifest_validation(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"label": "x", "modality": "video", "path": "x.mp4"}]))
    with pytest.raises(ValueError, match="unsupported modality"):
        load_crossmodal_fixtures(path)

def test_label_drafter_rejects_archive_manifest_mismatch(tmp_path):
    manifest = make_manifest(tmp_path)
    fixtures = load_crossmodal_fixtures(manifest)
    embeddings = tmp_path / "embeddings.npz"
    run_crossmodal_evaluation(fixtures, FakeEmbedder(), embeddings_output=embeddings)
    with np.load(embeddings, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["labels"] = arrays["labels"][::-1]
    np.savez_compressed(embeddings, **arrays)
    with pytest.raises(ValueError, match="metadata does not match"):
        train_label_drafter(manifest, embeddings, tmp_path / "output")

def test_five_concept_manifest_is_fully_paired():
    payload = json.loads(open("data/multimodal-fixtures/fixtures-5-concepts.json", encoding="utf-8").read())
    pairs = {(item["label"], item["modality"]) for item in payload["fixtures"]}
    assert len(payload["fixtures"]) == 15
    assert pairs == {
        (label, modality)
        for label in ("orange", "dog", "violin", "car", "lighthouse")
        for modality in ("text", "image", "audio")
    }

def test_chance_control_counts_unique_labels_not_repeated_fixtures(tmp_path):
    fixtures = load_crossmodal_fixtures(make_manifest(tmp_path))
    # Duplicate one dog image many times; a frequency-based chance estimate
    # would change, while semantic two-class chance must remain 1/2.
    fixtures.extend([fixtures[4]] * 8)
    report = run_crossmodal_evaluation(fixtures, FakeEmbedder(), seed=7)
    assert report["controls"]["analytical_chance_top1_accuracy"] == .5
