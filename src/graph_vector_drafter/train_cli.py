from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .drafter import build_torch_projection


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AlignmentDataset(Dataset):
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.items[idx]
        return {
            "vector": torch.as_tensor(item["coordinate"], dtype=torch.float32),
            "target_text": item["text"],
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    vectors = torch.stack([item["vector"] for item in batch])
    texts = [item["target_text"] for item in batch]
    return {"vectors": vectors, "texts": texts}


def get_mock_model_and_tokenizer():
    from unittest.mock import MagicMock

    class DummyLM(nn.Module):
        def __init__(self, hidden_size: int = 32, vocab_size: int = 100) -> None:
            super().__init__()
            self.config = MagicMock()
            self.config.hidden_size = hidden_size
            self.config.vocab_size = vocab_size
            self.embeddings = nn.Embedding(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size)

        def get_input_embeddings(self) -> nn.Module:
            return self.embeddings

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            labels: torch.Tensor | None = None,
        ) -> Any:
            logits = self.lm_head(inputs_embeds)
            loss = None
            if labels is not None:
                # Shift logits and labels for causal LM loss calculation
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1)
                )

            output = MagicMock()
            output.loss = loss
            output.logits = logits
            return output

    class DummyTokenizer:
        def __init__(self, vocab_size: int = 100) -> None:
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.pad_token = "<pad>"
            self.eos_token = "<eos>"

        def __call__(
            self, texts: list[str], padding: bool = True, return_tensors: str = "pt", **kwargs
        ) -> Any:
            batch_size = len(texts)
            seq_len = 12
            input_ids = torch.randint(2, 90, (batch_size, seq_len), dtype=torch.long)
            attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)

            if padding and batch_size > 1:
                input_ids[:, -2:] = self.pad_token_id
                attention_mask[:, -2:] = 0

            class DummyEncoding:
                def __init__(self, ids, mask) -> None:
                    self.input_ids = ids
                    self.attention_mask = mask

                def to(self, device):
                    self.input_ids = self.input_ids.to(device)
                    self.attention_mask = self.attention_mask.to(device)
                    return self

            return DummyEncoding(input_ids, attention_mask)

    return DummyLM(), DummyTokenizer()


def train_vector_drafter(
    index_path: str | Path,
    output_dir: str | Path,
    model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 1e-4,
    gradient_accumulation_steps: int = 1,
    prefix_tokens: int = 8,
    seed: int = 42,
    max_length: int = 384,
    mock_lm: bool = False,
    work_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load persisted text/coordinates directly. Training must not require
    # embedding-provider credentials or make network calls.
    index_path = Path(index_path)
    manifest = json.loads((index_path / "manifest.json").read_text(encoding="utf-8"))
    arrays = np.load(index_path / "index.npz")
    coordinates = arrays["coordinates"]
    documents = manifest["documents"]
    if len(documents) != len(coordinates):
        raise ValueError("index manifest and coordinate matrix have different lengths")
    train_data = []
    for i, doc in enumerate(documents):
        metadata = doc.get("metadata", {})
        work_id = metadata.get("work_id")
        title = metadata.get("title")
        if not work_ids or work_id in set(work_ids):
            train_data.append({
                "id": doc["id"],
                "text": doc["text"],
                "coordinate": coordinates[i],
                "chapter": metadata.get("chapter", ""),
                "source_group": metadata.get("source_group", metadata.get("chapter", "")),
                "split": metadata.get("split"),
                "work_id": work_id,
            })

    if not train_data:
        raise ValueError("No documents matched the requested training corpus/work IDs.")

    # 2. Split train/validation by chapter
    declared_splits = {item["split"] for item in train_data if item["split"]}
    if declared_splits:
        unsupported = declared_splits - {"train", "validation", "test"}
        if unsupported:
            raise ValueError(f"unsupported declared splits: {sorted(unsupported)}")
        train_items = [item for item in train_data if item["split"] == "train"]
        val_items = [item for item in train_data if item["split"] == "validation"]
        train_chapters = sorted({item["source_group"] for item in train_items})
        val_chapters = sorted({item["source_group"] for item in val_items})
    else:
        unique_chapters = sorted(list(set(item["chapter"] for item in train_data if item["chapter"])))
        if not unique_chapters:
        # Fallback if no chapter metadata is present (split by item ID)
            unique_chapters = sorted(list(set(item["id"] for item in train_data)))

        train_chapters = []
        val_chapters = []
        for ch in unique_chapters:
            h = hashlib.sha256(ch.encode("utf-8")).hexdigest()
            if int(h[:8], 16) / 0xffffffff < 0.8:
                train_chapters.append(ch)
            else:
                val_chapters.append(ch)

    # Assign items to splits
        train_items = [item for item in train_data if item["chapter"] in train_chapters]
        val_items = [item for item in train_data if item["chapter"] in val_chapters]

    # Handle edge case where splits are empty
    if not train_items:
        train_items = train_data
    if not val_items:
        val_items = train_data[:1]  # small fallback validation set

    # 3. Load Target Language Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mock_lm:
        model, tokenizer = get_mock_model_and_tokenizer()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_dtype = (
            torch.bfloat16
            if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if device.type == "cuda" else torch.float32)
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=model_dtype,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Freeze language model weights
    for param in model.parameters():
        param.requires_grad = False
    model.to(device)
    model.eval()

    # 4. Initialize Projection Adapter
    input_dim = coordinates.shape[1]
    hidden_dim = model.config.hidden_size

    projection = build_torch_projection(input_dim, hidden_dim, prefix_tokens=prefix_tokens)
    projection.to(device)

    optimizer = torch.optim.AdamW(projection.parameters(), lr=lr)

    # Prepare datasets and loaders
    train_dataset = AlignmentDataset(train_items)
    val_dataset = AlignmentDataset(val_items)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )

    # Resume from checkpoint if it exists
    checkpoint_path = output_dir / "projection_checkpoint.pt"
    start_epoch = 0
    metrics_history = []

    if checkpoint_path.exists():
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        projection.load_state_dict(checkpoint["projection_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        metrics_history = checkpoint.get("metrics_history", [])

    # 5. Training Loop
    start_time = time.time()

    for epoch in range(start_epoch, epochs):
        projection.train()
        train_loss = 0.0
        steps = 0

        optimizer.zero_grad(set_to_none=True)

        for step_idx, batch in enumerate(train_loader):
            vectors = batch["vectors"].to(device)
            texts = batch["texts"]

            # Forward pass: project coordinates into LLM prefix tokens
            prefix = projection(vectors)

            # Tokenize targets and fetch LLM embeddings
            encoded = tokenizer(
                texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(device)
            target_embeddings = model.get_input_embeddings()(encoded.input_ids)
            prefix = prefix.to(dtype=target_embeddings.dtype)

            # Concat projected prefix tokens and target text embeddings
            inputs = torch.cat([prefix, target_embeddings], dim=1)

            # Build completion-only causal labels (ignore loss on prefix and pad positions)
            input_ids = encoded.input_ids.masked_fill(encoded.attention_mask == 0, -100)
            ignored = torch.full((vectors.shape[0], prefix_tokens), -100, dtype=torch.long, device=device)
            labels = torch.cat([ignored, input_ids], dim=1)

            # Build attention mask (prefix tokens are active)
            prefix_mask = torch.ones((vectors.shape[0], prefix_tokens), dtype=torch.long, device=device)
            attention_mask = torch.cat([prefix_mask, encoded.attention_mask], dim=1)

            output = model(inputs_embeds=inputs, attention_mask=attention_mask, labels=labels)
            if not torch.isfinite(output.loss):
                raise FloatingPointError(
                    "non-finite training loss; checkpoint was not updated"
                )
            loss = output.loss / gradient_accumulation_steps
            loss.backward()

            train_loss += float(loss.detach() * gradient_accumulation_steps)
            steps += 1

            if (step_idx + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        # Zero out remaining gradients if step bounds do not align
        if steps % gradient_accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        avg_train_loss = train_loss / steps if steps > 0 else 0.0

        # Validation Pass
        projection.eval()
        val_loss = 0.0
        val_steps = 0

        with torch.no_grad():
            for batch in val_loader:
                vectors = batch["vectors"].to(device)
                texts = batch["texts"]

                prefix = projection(vectors)
                encoded = tokenizer(
                    texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
                ).to(device)
                target_embeddings = model.get_input_embeddings()(encoded.input_ids)
                prefix = prefix.to(dtype=target_embeddings.dtype)
                inputs = torch.cat([prefix, target_embeddings], dim=1)

                input_ids = encoded.input_ids.masked_fill(encoded.attention_mask == 0, -100)
                ignored = torch.full((vectors.shape[0], prefix_tokens), -100, dtype=torch.long, device=device)
                labels = torch.cat([ignored, input_ids], dim=1)

                prefix_mask = torch.ones((vectors.shape[0], prefix_tokens), dtype=torch.long, device=device)
                attention_mask = torch.cat([prefix_mask, encoded.attention_mask], dim=1)

                output = model(inputs_embeds=inputs, attention_mask=attention_mask, labels=labels)
                if not torch.isfinite(output.loss):
                    raise FloatingPointError(
                        "non-finite validation loss; checkpoint was not updated"
                    )
                val_loss += float(output.loss.detach())
                val_steps += 1

        avg_val_loss = val_loss / val_steps if val_steps > 0 else 0.0
        print(f"Epoch {epoch + 1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
        }
        previous_best = min(
            (item["val_loss"] for item in metrics_history), default=float("inf")
        )
        metrics_history.append(epoch_metrics)

        if avg_val_loss <= previous_best:
            torch.save(projection.state_dict(), output_dir / "alignment_projection_best.pt")

        # Save epoch checkpoint
        torch.save({
            "projection_state_dict": projection.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "metrics_history": metrics_history,
            "config": {
                "model_name": model_name,
                "prefix_tokens": prefix_tokens,
                "pca_dimensions": input_dim,
                "hidden_size": hidden_dim,
                "max_length": max_length,
            }
        }, checkpoint_path)

    total_time = time.time() - start_time

    # Save final weight for resume/debugging; inference should use the best file.
    weight_path = output_dir / "alignment_projection.pt"
    torch.save(projection.state_dict(), weight_path)

    # Save report and provenance details
    report = {
        "provenance": {
            "gvd_index_path": str(Path(index_path).resolve()),
            "dataset": {
                "total_count": len(train_data),
                "train_count": len(train_items),
                "val_count": len(val_items),
                "train_chapters": train_chapters,
                "val_chapters": val_chapters,
            },
            "training_config": {
                "model_name": model_name,
                "prefix_tokens": prefix_tokens,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "seed": seed,
                "max_length": max_length,
            },
            "environment": {
                "hardware": "cuda" if torch.cuda.is_available() else "cpu",
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
                "training_duration_seconds": total_time,
            }
        },
        "metrics_history": metrics_history,
        "final_metrics": metrics_history[-1] if metrics_history else {},
        "best_metrics": min(metrics_history, key=lambda item: item["val_loss"])
        if metrics_history else {},
    }

    metrics_json_path = output_dir / "metrics.json"
    metrics_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Training completed successfully. Report saved to: {metrics_json_path}")

    return report
