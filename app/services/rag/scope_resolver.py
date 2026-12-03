"""Project scope resolution for RAG to prevent cross-project confusion on similar templates."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.project_registry import ProjectRegistry


@dataclass
class ResolvedScope:
    project_names: list[str] = field(default_factory=list)
    mode: str = "global"  # single_project | multi_project | global
    explicit: bool = False


class ScopeResolver:
    """Resolves user query or explicit filters to canonical project names via ProjectRegistry."""

    def __init__(self, registry: ProjectRegistry) -> None:
        self.registry = registry

    def resolve(
        self,
        query: str,
        *,
        explicit_projects: list[str] | None = None,
        router_projects: list[str] | None = None,
    ) -> ResolvedScope:
        # 1. Explicit filter from API/UI takes highest priority
        if explicit_projects:
            canonical = self._canonicalize(explicit_projects)
            if canonical:
                mode = "single_project" if len(canonical) == 1 else "multi_project"
                return ResolvedScope(project_names=canonical, mode=mode, explicit=True)

        # 2. Match directly from query via ProjectRegistry (handles aliases & fuzzy)
        matched = self.registry.match_query(query)

        # 3. Supplement with router-detected project mentions if query matcher found none
        if not matched and router_projects:
            matched = self._canonicalize(router_projects)

        if len(matched) == 1:
            return ResolvedScope(project_names=matched, mode="single_project")
        if len(matched) > 1:
            return ResolvedScope(project_names=matched, mode="multi_project")
        return ResolvedScope(project_names=[], mode="global")

    def _canonicalize(self, raw_names: list[str]) -> list[str]:
        known = {e.name for e in self.registry.entries}
        resolved: list[str] = []
        for item in raw_names:
            text = item.strip()
            if not text:
                continue
            if text in known:
                if text not in resolved:
                    resolved.append(text)
            else:
                for m in self.registry.match_query(text):
                    if m not in resolved:
                        resolved.append(m)
        return resolved
