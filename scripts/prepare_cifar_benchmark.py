#!/usr/bin/env python3
"""Prepare a deterministic 150-fixture CIFAR-10 cross-modal benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import tarfile
import urllib.request
import zlib
from pathlib import Path

import numpy as np

OFFICIAL_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
OFFICIAL_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
LABELS = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
TEXT_TEMPLATES = (
    "A natural photograph of a {label}.",
    "This image depicts a {label}.",
    "The central subject is a {label}.",
)
AUDIO_TEMPLATES = (
    "A spoken description of a {label}.",
    "The object shown is a {label}.",
)
RECORD_BYTES = 1 + 32 * 32 * 3


def checksum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_archive(path: Path, url: str, expected_md5: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, temporary)
        temporary.replace(path)
    actual = checksum(path)
    if actual.lower() != expected_md5.lower():
        raise ValueError(f"checksum mismatch for {path}: expected {expected_md5}, got {actual}")


def read_records(archive: Path):
    with tarfile.open(archive, "r:gz") as bundle:
        members = sorted(
            (m for m in bundle.getmembers() if m.isfile() and Path(m.name).name.startswith("data_batch_") and m.name.endswith(".bin")),
            key=lambda member: member.name,
        )
        if not members:
            raise ValueError("archive contains no CIFAR binary training batches")
        for member in members:
            handle = bundle.extractfile(member)
            if handle is None:
                continue
            payload = handle.read()
            if len(payload) % RECORD_BYTES:
                raise ValueError(f"invalid CIFAR batch size in {member.name}")
            for offset in range(0, len(payload), RECORD_BYTES):
                record = payload[offset:offset + RECORD_BYTES]
                label = record[0]
                if label >= len(LABELS):
                    raise ValueError(f"invalid CIFAR label {label}")
                channels = np.frombuffer(record, dtype=np.uint8, offset=1).reshape(3, 32, 32)
                yield label, np.transpose(channels, (1, 2, 0))


def png_bytes(rgb: np.ndarray) -> bytes:
    height, width, channels = rgb.shape
    if channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("PNG input must be uint8 RGB")
    raw = b"".join(b"\x00" + rgb[row].tobytes() for row in range(height))
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def prepare(archive: Path, output: Path, images_per_label: int = 10, image_size: int = 224) -> dict:
    if images_per_label < 1 or image_size < 32:
        raise ValueError("images_per_label must be positive and image_size must be >= 32")
    selected = {index: [] for index in range(len(LABELS))}
    for label, image in read_records(archive):
        if len(selected[label]) < images_per_label:
            selected[label].append(image.copy())
        if all(len(images) == images_per_label for images in selected.values()):
            break
    missing = {LABELS[i]: images_per_label - len(images) for i, images in selected.items() if len(images) < images_per_label}
    if missing:
        raise ValueError(f"archive lacks requested samples: {missing}")
    output.mkdir(parents=True, exist_ok=True)
    fixtures = []
    indices = np.floor(np.arange(image_size) * 32 / image_size).astype(int)
    for label_index, label in enumerate(LABELS):
        for image_index, image in enumerate(selected[label_index]):
            filename = f"{label}-image-{image_index:02d}.png"
            upscaled = image[indices[:, None], indices[None, :]]
            (output / filename).write_bytes(png_bytes(upscaled))
            fixtures.append({"label": label, "modality": "image", "path": filename})
        for text_index, template in enumerate(TEXT_TEMPLATES):
            filename = f"{label}-text-{text_index:02d}.txt"
            (output / filename).write_text(template.format(label=label) + "\n", encoding="utf-8")
            fixtures.append({"label": label, "modality": "text", "path": filename})
        for audio_index, template in enumerate(AUDIO_TEMPLATES):
            description = template.format(label=label)
            description_name = f"{label}-audio-{audio_index:02d}.txt"
            wav_name = f"{label}-audio-{audio_index:02d}.wav"
            (output / description_name).write_text(description + "\n", encoding="utf-8")
            fixtures.append({"label": label, "modality": "audio", "path": wav_name, "description_path": description_name})
    manifest = {
        "schema_version": 1,
        "source": {"url": OFFICIAL_URL, "archive_md5": checksum(archive)},
        "selection": "first N training records per label in sorted batch order",
        "image_size": image_size,
        "fixtures": fixtures,
    }
    (output / "fixtures.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def prepare_from_image_directory(
    source: Path, output: Path, images_per_label: int = 10, *, provenance: str | None = None,
) -> dict:
    """Prepare from a CIFAR-derived mirror laid out as ``<label>/*.(png|jpg)``."""
    if images_per_label < 1:
        raise ValueError("images_per_label must be positive")
    output.mkdir(parents=True, exist_ok=True)
    fixtures = []
    for label in LABELS:
        label_directory = source / label
        candidates = sorted(
            (path for path in label_directory.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}),
            key=lambda path: path.name,
        ) if label_directory.is_dir() else []
        if len(candidates) < images_per_label:
            raise ValueError(f"source directory has only {len(candidates)} {label} images; need {images_per_label}")
        for index, original in enumerate(candidates[:images_per_label]):
            filename = f"{label}-image-{index:02d}{original.suffix.lower()}"
            shutil.copyfile(original, output / filename)
            fixtures.append({"label": label, "modality": "image", "path": filename})
        for text_index, template in enumerate(TEXT_TEMPLATES):
            filename = f"{label}-text-{text_index:02d}.txt"
            (output / filename).write_text(template.format(label=label) + "\n", encoding="utf-8")
            fixtures.append({"label": label, "modality": "text", "path": filename})
        for audio_index, template in enumerate(AUDIO_TEMPLATES):
            description = template.format(label=label)
            description_name = f"{label}-audio-{audio_index:02d}.txt"
            wav_name = f"{label}-audio-{audio_index:02d}.wav"
            (output / description_name).write_text(description + "\n", encoding="utf-8")
            fixtures.append({"label": label, "modality": "audio", "path": wav_name, "description_path": description_name})
    manifest = {
        "schema_version": 1,
        "source": {"type": "cifar-derived-image-directory", "directory": str(source.resolve()), "provenance": provenance},
        "selection": "lexicographically first N image filenames per canonical label",
        "fixtures": fixtures,
    }
    (output / "fixtures.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--archive", default="data/raw/cifar-10-binary.tar.gz")
    parser.add_argument("--url", default=OFFICIAL_URL)
    parser.add_argument("--md5", default=OFFICIAL_MD5)
    parser.add_argument("--images-per-label", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--image-source-dir", help="use a pre-extracted <label>/*.png|jpg mirror")
    parser.add_argument("--source-provenance", help="URL or revision describing the image mirror")
    args = parser.parse_args(argv)
    if args.image_source_dir:
        report = prepare_from_image_directory(
            Path(args.image_source_dir), Path(args.output), args.images_per_label,
            provenance=args.source_provenance,
        )
    else:
        archive = Path(args.archive)
        obtain_archive(archive, args.url, args.md5)
        report = prepare(archive, Path(args.output), args.images_per_label, args.image_size)
    print(json.dumps({"fixtures": len(report["fixtures"]), "output": str(Path(args.output) / "fixtures.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
