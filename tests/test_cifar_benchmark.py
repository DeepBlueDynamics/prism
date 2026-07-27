from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest


SCRIPT = Path(__file__).parents[1] / "scripts" / "prepare_cifar_benchmark.py"
SPEC = importlib.util.spec_from_file_location("prepare_cifar_benchmark", SCRIPT)
assert SPEC and SPEC.loader
cifar = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cifar)


def make_archive(path: Path) -> str:
    records = []
    # Deliberately reverse labels to verify selection follows archive order but
    # manifest ordering remains canonical.
    for label in reversed(range(10)):
        channels = np.full((3, 32, 32), label * 20, dtype=np.uint8)
        records.append(bytes([label]) + channels.tobytes())
    payload = b"".join(records)
    with tarfile.open(path, "w:gz") as bundle:
        info = tarfile.TarInfo("cifar-10-batches-bin/data_batch_1.bin")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))
    return hashlib.md5(path.read_bytes()).hexdigest()


def test_preparation_uses_local_verified_archive_and_is_deterministic(tmp_path) -> None:
    archive = tmp_path / "mini.tar.gz"
    expected_md5 = make_archive(archive)
    cifar.obtain_archive(archive, "https://invalid.example/not-used", expected_md5)
    first = tmp_path / "first"
    second = tmp_path / "second"
    report = cifar.prepare(archive, first, images_per_label=1, image_size=32)
    cifar.prepare(archive, second, images_per_label=1, image_size=32)
    assert len(report["fixtures"]) == 60  # 1 image + 3 text + 2 audio per label
    assert (first / "airplane-image-00.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert (first / "dog-image-00.png").read_bytes() == (second / "dog-image-00.png").read_bytes()
    manifest = json.loads((first / "fixtures.json").read_text())
    assert {item["label"] for item in manifest["fixtures"]} == set(cifar.LABELS)
    audio = [item for item in manifest["fixtures"] if item["modality"] == "audio"]
    assert len(audio) == 20 and all("description_path" in item for item in audio)


def test_checksum_mismatch_fails_closed(tmp_path) -> None:
    archive = tmp_path / "mini.tar.gz"
    make_archive(archive)
    with pytest.raises(ValueError, match="checksum mismatch"):
        cifar.obtain_archive(archive, "https://invalid.example/not-used", "0" * 32)


def test_default_shape_is_exactly_150_fixtures(tmp_path) -> None:
    archive = tmp_path / "full-mini.tar.gz"
    records = []
    for sample in range(10):
        for label in range(10):
            channels = np.full((3, 32, 32), label * 20 + sample, dtype=np.uint8)
            records.append(bytes([label]) + channels.tobytes())
    payload = b"".join(records)
    with tarfile.open(archive, "w:gz") as bundle:
        info = tarfile.TarInfo("root/data_batch_1.bin")
        info.size = len(payload)
        bundle.addfile(info, io.BytesIO(payload))
    report = cifar.prepare(archive, tmp_path / "benchmark", image_size=32)
    assert len(report["fixtures"]) == 150
    counts = {
        modality: sum(item["modality"] == modality for item in report["fixtures"])
        for modality in ("image", "text", "audio")
    }
    assert counts == {"image": 100, "text": 30, "audio": 20}


def test_image_directory_source_is_deterministic_and_records_provenance(tmp_path) -> None:
    source = tmp_path / "mirror"
    for label in cifar.LABELS:
        directory = source / label
        directory.mkdir(parents=True)
        (directory / "b.png").write_bytes(b"second")
        (directory / "a.jpg").write_bytes(b"first")
    output = tmp_path / "benchmark"
    report = cifar.prepare_from_image_directory(source, output, images_per_label=1, provenance="https://example.test/revision")
    assert len(report["fixtures"]) == 60
    assert (output / "dog-image-00.jpg").read_bytes() == b"first"
    assert report["source"]["provenance"] == "https://example.test/revision"
