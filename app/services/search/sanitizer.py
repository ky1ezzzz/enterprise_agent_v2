"""Pre-search query sanitizer that strips internal enterprise project terms before external calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.project_registry import ProjectRegistry


@dataclass
class SanitizeResult:
    original_query: str
    sanitized_query: str
    removed_terms: list[str] = field(default_factory=list)


class QuerySanitizer:
    """Removes internal project names, codes, aliases, and keywords before calling external web search."""

    def __init__(self, registry: ProjectRegistry) -> None:
        self.registry = registry

    def sanitize(self, query: str, *, allow_internal_terms: bool = False) -> SanitizeResult:
        if allow_internal_terms or not query.strip():
            return SanitizeResult(original_query=query, sanitized_query=query.strip())

        terms = self.registry.get_all_sensitive_terms()
        cleaned = query
        removed: list[str] = []

        for term in terms:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            if pattern.search(cleaned):
                cleaned = pattern.sub(" ", cleaned)
                removed.append(term)

        # Collapse extra spaces & punctuation left behind
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,，。、；;:-")
        if not cleaned:
            cleaned = "行业最新实践与技术方案"

        return SanitizeResult(
            original_query=query,
            sanitized_query=cleaned,
            removed_terms=removed,
        )
