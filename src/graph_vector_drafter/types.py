from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SearchHit:
    document: Document
    score: float


@dataclass(slots=True)
class QueryResult:
    route: str
    answer: str
    hits: list[SearchHit]
    community_id: int | None = None
    draft: str | None = None
    verified: bool = False
    diagnostics: dict[str, Any] = field(default_factory=dict)
