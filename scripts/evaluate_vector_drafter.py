"""Generate and score held-out text from a trained vector-prefix adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from graph_vector_drafter.drafter import build_torch_projection


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())


def unigram_f1(prediction: str, reference: str) -> float:
    from collections import Counter

    pred, ref = Counter(words(prediction)), Counter(words(reference))
    overlap = sum((pred & ref).values())
    if not pred or not ref or not overlap:
        return 0.0
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def repeated_trigram_rate(text: str) -> float:
    tokens = words(text)
    grams = list(zip(tokens, tokens[1:], tokens[2:]))
    return 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)


def is_validation_chapter(chapter: str) -> bool:
    digest = hashlib.sha256(chapter.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF >= 0.8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("training_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    args = parser.parse_args()

    metrics = json.loads((args.training_dir / "metrics.json").read_text(encoding="utf-8"))
    config = metrics["provenance"]["training_config"]
    manifest = json.loads((args.index / "manifest.json").read_text(encoding="utf-8"))
    coordinates = np.load(args.index / "index.npz")["coordinates"]
    held_out = []
    for document, coordinate in zip(manifest["documents"], coordinates):
        metadata = document.get("metadata", {})
        if metadata.get("work_id") != "dumas-monte-cristo":
            continue
        chapter = metadata.get("chapter", "")
        if chapter and is_validation_chapter(chapter):
            held_out.append((document, coordinate))
    if not held_out:
        raise RuntimeError("No held-out Monte Cristo chunks found")

    # Choose samples across the validation set instead of cherry-picking outputs.
    selected = [held_out[i] for i in np.linspace(0, len(held_out) - 1, min(args.samples, len(held_out)), dtype=int)]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    model = AutoModelForCausalLM.from_pretrained(config["model_name"], dtype=dtype).to(device).eval()
    projection = build_torch_projection(
        coordinates.shape[1], model.config.hidden_size, prefix_tokens=config["prefix_tokens"]
    ).to(device)
    weights = torch.load(args.training_dir / "alignment_projection_best.pt", map_location=device, weights_only=True)
    projection.load_state_dict(weights)
    projection.eval()

    results = []
    with torch.inference_mode():
        for document, coordinate in selected:
            vector = torch.as_tensor(coordinate, dtype=torch.float32, device=device).unsqueeze(0)
            prefix = projection(vector).to(dtype=next(model.parameters()).dtype)
            mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=device)
            generated = model.generate(
                inputs_embeds=prefix,
                attention_mask=mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            prediction = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
            reference = document["text"]
            results.append({
                "id": document["id"],
                "chapter": document.get("metadata", {}).get("chapter"),
                "prediction": prediction,
                "reference_excerpt": reference[:700],
                "unigram_f1": unigram_f1(prediction, reference),
                "repeated_trigram_rate": repeated_trigram_rate(prediction),
            })

    report = {
        "checkpoint": str(args.training_dir / "alignment_projection_best.pt"),
        "split": "held-out chapters",
        "sample_count": len(results),
        "mean_unigram_f1": float(np.mean([r["unigram_f1"] for r in results])),
        "mean_repeated_trigram_rate": float(np.mean([r["repeated_trigram_rate"] for r in results])),
        "samples": results,
    }
    # Fail closed: a learned adapter is never promoted merely because training
    # completed. These intentionally modest gates reject unrelated or looping
    # prose while better semantic evaluation is added for production.
    report["quality_gate"] = {
        "minimum_mean_unigram_f1": 0.15,
        "maximum_mean_repeated_trigram_rate": 0.20,
        "accepted": (
            report["mean_unigram_f1"] >= 0.15
            and report["mean_repeated_trigram_rate"] <= 0.20
        ),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))


if __name__ == "__main__":
    main()
