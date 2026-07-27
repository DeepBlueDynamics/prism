#!/usr/bin/env python3
"""Generate held-out text directly from trained vector-prefix coordinates."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from graph_vector_drafter.drafter import build_torch_projection


def words(text: str) -> set[str]:
    return set(re.findall(r"(?u)\b\w+\b", text.lower()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("index")
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--model-name", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-projection", action="store_true")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    index = Path(args.index)
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    with np.load(index / "index.npz", allow_pickle=False) as archive:
        coordinates = np.asarray(archive["coordinates"], dtype=np.float32)
    eligible = [i for i, item in enumerate(manifest["documents"])
                if item.get("metadata", {}).get("split") == args.split]
    by_work: dict[str, list[int]] = {}
    for index_value in eligible:
        work_id = manifest["documents"][index_value].get("metadata", {}).get("work_id", "unknown")
        by_work.setdefault(work_id, []).append(index_value)
    selected = []
    while len(selected) < args.limit and any(by_work.values()):
        for work_id in sorted(by_work):
            if by_work[work_id] and len(selected) < args.limit:
                selected.append(by_work[work_id].pop(0))
    if not selected:
        raise ValueError(f"no documents found in split {args.split!r}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype).to(device).eval()
    projection = build_torch_projection(coordinates.shape[1], model.config.hidden_size, prefix_tokens=8).to(device)
    if not args.random_projection:
        projection.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    projection.eval()

    samples = []
    for index_value in selected:
        document = manifest["documents"][index_value]
        vector = torch.as_tensor(coordinates[index_value:index_value + 1], device=device)
        with torch.no_grad():
            prefix = projection(vector).to(dtype=model.get_input_embeddings().weight.dtype)
            generated = model.generate(inputs_embeds=prefix,
                                       attention_mask=torch.ones(prefix.shape[:2], dtype=torch.long, device=device),
                                       max_new_tokens=args.max_new_tokens, do_sample=False,
                                       pad_token_id=tokenizer.eos_token_id)
        draft = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        target = document["text"]
        target_words, draft_words = words(target), words(draft)
        samples.append({
            "id": document["id"], "work_id": document["metadata"].get("work_id"),
            "source_group": document["metadata"].get("source_group"),
            "draft": draft, "target": target,
            "target_word_recall": len(target_words & draft_words) / max(len(target_words), 1),
        })
    report = {
        "schema_version": 1, "split": args.split, "examples": len(samples),
        "random_projection": args.random_projection,
        "mean_target_word_recall": float(np.mean([item["target_word_recall"] for item in samples])),
        "samples": samples,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))
    for sample in samples[:3]:
        print(f"\n{sample['id']}\nDRAFT: {sample['draft']}\nTARGET: {sample['target'][:240]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
