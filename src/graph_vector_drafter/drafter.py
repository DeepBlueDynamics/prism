from __future__ import annotations

from typing import Protocol

import numpy as np

from .graph import Community
from .types import SearchHit


class Drafter(Protocol):
    def draft(self, query: str, coordinate: np.ndarray, community: Community, hits: list[SearchHit]) -> str: ...


class ExtractiveDrafter:
    """Fast, grounded default used until a learned projection is trained."""

    def draft(self, query: str, coordinate: np.ndarray, community: Community, hits: list[SearchHit]) -> str:
        del coordinate
        evidence = " ".join(hit.document.text.strip().replace("\n", " ") for hit in hits[:3])
        return f"Community {community.id} context for '{query}': {evidence}".strip()


def build_torch_projection(input_dim: int, hidden_dim: int, prefix_tokens: int = 8, intermediate_dim: int | None = None):
    """Build the Phase-3 adapter lazily so the base install does not require PyTorch."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Install graph-vector-drafter[ml] to build the projection") from exc

    width = intermediate_dim or hidden_dim

    class DenseAlignmentProjection(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.prefix_tokens = prefix_tokens
            self.network = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, width),
                nn.GELU(),
                nn.Linear(width, prefix_tokens * hidden_dim),
            )
            # Match the small scale of token embeddings. Default Kaiming output
            # is far too large for a frozen LM and can overflow FP16 attention.
            nn.init.normal_(self.network[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.network[-1].bias)

        def forward(self, vectors: torch.Tensor) -> torch.Tensor:
            projected = self.network(vectors)
            return projected.view(*vectors.shape[:-1], self.prefix_tokens, hidden_dim)

    return DenseAlignmentProjection()


class HuggingFaceVectorDrafter:
    """Causal-LM wrapper that injects projected vectors as learned prefix tokens."""

    def __init__(self, model_name: str, input_dim: int, prefix_tokens: int = 8) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install graph-vector-drafter[ml]") from exc
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.projection = build_torch_projection(input_dim, self.model.config.hidden_size, prefix_tokens)

    def draft(self, query: str, coordinate: np.ndarray, community: Community, hits: list[SearchHit]) -> str:
        torch = self.torch
        device = next(self.model.parameters()).device
        vector = torch.as_tensor(coordinate, dtype=next(self.model.parameters()).dtype, device=device)[None]
        prefix = self.projection(vector)
        prompt = f"Question: {query}\nGrounded community hint: {community.summary}\nAnswer:"
        tokens = self.tokenizer(prompt, return_tensors="pt").to(device)
        token_embeddings = self.model.get_input_embeddings()(tokens.input_ids)
        inputs = torch.cat([prefix, token_embeddings], dim=1)
        mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=device)
        output = self.model.generate(inputs_embeds=inputs, attention_mask=mask, max_new_tokens=128)
        return self.tokenizer.decode(output[0], skip_special_tokens=True)
