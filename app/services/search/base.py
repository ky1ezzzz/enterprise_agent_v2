"""Abstract SearchProvider protocol and unified SearchHit model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SearchHit:
    title: str
    url: str
    content: str
    score: float = 0.0
    published_at: str | None = None
    provider: str = ""


class SearchProvider(Protocol):
    name: str
    is_external: bool

    async def search(self, query: str, *, max_results: int = 6) -> list[SearchHit]:
        ...
