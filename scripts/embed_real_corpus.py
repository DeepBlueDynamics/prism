#!/usr/bin/env python3
"""Resumably embed a JSONL corpus with Gemini Embedding 2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from graph_vector_drafter.embeddings import GeminiEmbedding2


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("output_directory")
    parser.add_argument("--dimensions", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model", default="gemini-embedding-2")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.dimensions < 1 or args.batch_size < 1 or args.workers < 1:
        parser.error("dimensions, batch size, and workers must be positive")
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
        parser.error("set GOOGLE_API_KEY or GEMINI_API_KEY in the process environment")

    corpus = Path(args.corpus).resolve()
    items = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    vector_path, state_path = output / "vectors.npy", output / "state.json"
    identity = [item["id"] for item in items]
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["corpus"] != str(corpus) or state["ids"] != identity or state["dimensions"] != args.dimensions:
            raise ValueError("checkpoint does not match corpus identity or embedding dimensions")
        completed = int(state["completed"])
        vectors = np.lib.format.open_memmap(vector_path, mode="r+", dtype=np.float32,
                                             shape=(len(items), args.dimensions))
    else:
        completed = 0
        vectors = np.lib.format.open_memmap(vector_path, mode="w+", dtype=np.float32,
                                             shape=(len(items), args.dimensions))
        state = {"schema_version": 1, "corpus": str(corpus), "ids": identity,
                 "model": args.model, "dimensions": args.dimensions, "completed": 0}
        atomic_json(state_path, state)

    embedder = GeminiEmbedding2(model=args.model, dimensions=args.dimensions,
                                task_name="document retrieval", max_workers=args.workers)
    for start in range(completed, len(items), args.batch_size):
        stop = min(start + args.batch_size, len(items))
        documents = [(item.get("metadata", {}).get("title"), item["text"]) for item in items[start:stop]]
        vectors[start:stop] = embedder.embed_documents(documents)
        vectors.flush()
        state["completed"] = stop
        atomic_json(state_path, state)
        print(f"embedded {stop}/{len(items)}", flush=True)

    np.savez_compressed(output / "embeddings.npz", vectors=np.asarray(vectors),
                        ids=np.asarray(identity, dtype=np.str_),
                        splits=np.asarray([item["metadata"]["split"] for item in items], dtype=np.str_),
                        work_ids=np.asarray([item["metadata"]["work_id"] for item in items], dtype=np.str_))
    atomic_json(output / "manifest.json", {**state, "completed": len(items),
                "embeddings": str((output / "embeddings.npz").resolve())})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
