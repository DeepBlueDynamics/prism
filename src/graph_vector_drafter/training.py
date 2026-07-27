from __future__ import annotations

from collections.abc import Iterable


def projection_training_step(model, projection, tokenizer, optimizer, batch: Iterable[dict]):
    """Train only the vector-prefix projection against target token sequences.

    Each item must contain ``vector`` (Tensor) and ``target_text`` (str). The
    transformer should be frozen by the caller before invoking this function.
    """
    import torch

    items = list(batch)
    device = next(model.parameters()).device
    vectors = torch.stack([item["vector"] for item in items]).to(device)
    encoded = tokenizer([item["target_text"] for item in items], padding=True, return_tensors="pt").to(device)
    prefix = projection(vectors)
    target_embeddings = model.get_input_embeddings()(encoded.input_ids)
    inputs = torch.cat([prefix, target_embeddings], dim=1)
    ignored = torch.full(prefix.shape[:2], -100, dtype=torch.long, device=device)
    labels = torch.cat([ignored, encoded.input_ids], dim=1)
    mask = torch.cat([torch.ones(prefix.shape[:2], dtype=torch.long, device=device), encoded.attention_mask], dim=1)
    optimizer.zero_grad(set_to_none=True)
    output = model(inputs_embeds=inputs, attention_mask=mask, labels=labels)
    output.loss.backward()
    optimizer.step()
    return float(output.loss.detach())


def freeze_transformer(model) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
