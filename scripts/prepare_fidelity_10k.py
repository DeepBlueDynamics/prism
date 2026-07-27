#!/usr/bin/env python3
"""Expand real cached multimodal embeddings into a deterministic 10K stress corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("embeddings")
    parser.add_argument("output_directory")
    parser.add_argument("--size", type=int, default=10_000)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.size < 2 or args.noise < 0:
        parser.error("size must be at least 2 and noise must be non-negative")

    source_manifest = Path(args.manifest).resolve()
    source = json.loads(source_manifest.read_text(encoding="utf-8"))["fixtures"]
    with np.load(args.embeddings, allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        labels = np.asarray(archive["labels"], dtype=np.str_)
        modalities = np.asarray(archive["modalities"], dtype=np.str_)
        paths = np.asarray(archive["paths"], dtype=np.str_)
    if len(source) != len(vectors):
        raise ValueError("source manifest and embedding archive lengths differ")

    groups = sorted({(str(label), str(modality)) for label, modality in zip(labels, modalities)})
    members = {group: np.flatnonzero((labels == group[0]) & (modalities == group[1])) for group in groups}
    selected = np.empty(args.size, dtype=np.int64)
    group_counts = {group: 0 for group in groups}
    for index in range(args.size):
        group = groups[index % len(groups)]
        choices = members[group]
        selected[index] = choices[group_counts[group] % len(choices)]
        group_counts[group] += 1

    rng = np.random.default_rng(args.seed)
    expanded = vectors[selected] + rng.normal(0, args.noise, (args.size, vectors.shape[1])).astype(np.float32)
    expanded /= np.maximum(np.linalg.norm(expanded, axis=1, keepdims=True), 1e-12)
    expanded_labels, expanded_modalities, expanded_paths = labels[selected], modalities[selected], paths[selected]
    fixtures = [{"label": str(label), "modality": str(modality), "path": str(path)}
                for label, modality, path in zip(expanded_labels, expanded_modalities, expanded_paths)]

    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    manifest_output = output / "fixtures.json"
    embeddings_output = output / "embeddings.npz"
    manifest_output.write_text(json.dumps({
        "schema_version": 1,
        "provenance": {
            "kind": "deterministic-perturbation-expansion",
            "source_manifest": str(source_manifest),
            "source_examples": len(source),
            "size": args.size,
            "noise_sigma": args.noise,
            "seed": args.seed,
            "warning": "Scale/robustness corpus; not 10,000 independently embedded source items.",
        },
        "fixtures": fixtures,
    }, indent=2), encoding="utf-8")
    np.savez_compressed(embeddings_output, vectors=expanded, labels=expanded_labels,
                        modalities=expanded_modalities, paths=expanded_paths)
    print(json.dumps({"manifest": str(manifest_output), "embeddings": str(embeddings_output),
                      "examples": args.size, "dimensions": vectors.shape[1]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
