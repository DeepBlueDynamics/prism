from __future__ import annotations

from typing import Protocol

from .embeddings import TOKEN_RE
from .types import SearchHit


class Verifier(Protocol):
    def verify(self, query: str, draft: str, evidence: list[SearchHit]) -> tuple[str, bool]: ...


class GroundingVerifier:
    """Conservative local verifier: reject unsupported drafts and return citations."""

    def verify(self, query: str, draft: str, evidence: list[SearchHit]) -> tuple[str, bool]:
        del query
        if not evidence:
            return "I could not find grounded evidence for that request.", False
        source_terms = set(TOKEN_RE.findall(" ".join(h.document.text for h in evidence).lower()))
        draft_terms = [t for t in TOKEN_RE.findall(draft.lower()) if len(t) > 3]
        coverage = sum(t in source_terms for t in draft_terms) / max(len(draft_terms), 1)
        citations = ", ".join(f"[{hit.document.id}]" for hit in evidence)
        if coverage < 0.45:
            fallback = " ".join(hit.document.text.strip() for hit in evidence[:3])
            return f"{fallback}\n\nSources: {citations}", False
        return f"{draft}\n\nSources: {citations}", True
