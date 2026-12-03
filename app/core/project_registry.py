"""Project registry with mtime hot-reload and multi-level filename/path/body recognition."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml
from rapidfuzz import fuzz

logger = logging.getLogger(__name__)

_SEP_PATTERN = re.compile(r"[\s_\-—–【】\[\]()（）·.,，。/\\:;：；]+")
_HEADING_PATTERN = re.compile(r"^#{1,2}\s+(.+)$", re.MULTILINE)


def normalize_text(text: str) -> str:
    """Normalize Chinese/English text via NFKC, lowercase, and separator stripping."""
    if not text:
        return ""
    nfkc = unicodedata.normalize("NFKC", text).lower()
    return _SEP_PATTERN.sub("", nfkc)


@dataclass(frozen=True)
class ProjectEntry:
    name: str
    code: str = ""
    aliases: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()

    @property
    def exact_terms(self) -> list[str]:
        """Terms safe for high-precision filename/path/query matching (name, code, aliases)."""
        terms = [self.name]
        if self.code:
            terms.append(self.code)
        terms.extend(self.aliases)
        return [t for t in terms if t.strip()]

    @property
    def all_terms(self) -> list[str]:
        """All terms including body keywords (also used for external query sanitization)."""
        terms = self.exact_terms + list(self.keywords)
        # Deduplicate while preserving order
        seen: set[str] = set()
        result: list[str] = []
        for t in terms:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result


@dataclass
class ProjectMatchResult:
    project_names: list[str] = field(default_factory=list)
    project_codes: list[str] = field(default_factory=list)
    source: str = "unmatched"  # filename | path | fuzzy_filename | fuzzy_path | body | llm | ambiguous | unmatched
    confidence: float = 0.0
    matched_term: str = ""
    detail: str = ""


class ProjectRegistry:
    """Loads data/projects.yaml with automatic mtime hot-reload."""

    def __init__(self, yaml_path: str | Path, fuzzy_threshold: int = 85) -> None:
        self.yaml_path = Path(yaml_path)
        self.fuzzy_threshold = fuzzy_threshold
        self._last_mtime: float = -1.0
        self._entries: list[ProjectEntry] = []
        self._norm_exact_index: list[tuple[str, str, ProjectEntry]] = []  # (norm_term, raw_term, entry)
        self._reload_if_needed(force=True)

    def _reload_if_needed(self, force: bool = False) -> None:
        if not self.yaml_path.exists():
            if force:
                logger.warning("Project registry file not found: %s", self.yaml_path)
                self._entries = []
                self._norm_exact_index = []
            return
        mtime = self.yaml_path.stat().st_mtime
        if not force and mtime == self._last_mtime:
            return
        raw = yaml.safe_load(self.yaml_path.read_text(encoding="utf-8")) or {}
        projects_raw = raw.get("projects", []) if isinstance(raw, dict) else []
        entries: list[ProjectEntry] = []
        for item in projects_raw:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            entries.append(
                ProjectEntry(
                    name=str(item["name"]).strip(),
                    code=str(item.get("code", "")).strip(),
                    aliases=tuple(str(a).strip() for a in item.get("aliases", []) if str(a).strip()),
                    keywords=tuple(
                        str(k).strip() for k in item.get("keywords", []) if str(k).strip()
                    ),
                )
            )
        # Build normalized index sorted by normalized term length descending (longest alias wins)
        norm_index: list[tuple[str, str, ProjectEntry]] = []
        for entry in entries:
            for term in entry.exact_terms:
                norm = normalize_text(term)
                if len(norm) >= 2:
                    norm_index.append((norm, term, entry))
        norm_index.sort(key=lambda x: len(x[0]), reverse=True)

        self._entries = entries
        self._norm_exact_index = norm_index
        self._last_mtime = mtime

    @property
    def entries(self) -> list[ProjectEntry]:
        self._reload_if_needed()
        return list(self._entries)

    def list_projects(self) -> list[dict[str, object]]:
        self._reload_if_needed()
        return [
            {
                "name": e.name,
                "code": e.code,
                "aliases": list(e.aliases),
                "keywords": list(e.keywords),
            }
            for e in self._entries
        ]

    def get_all_sensitive_terms(self) -> list[str]:
        """Return all project names, codes, aliases, and keywords sorted longest-first."""
        self._reload_if_needed()
        terms: list[str] = []
        for entry in self._entries:
            terms.extend(entry.all_terms)
        # Deduplicate & sort longest first so partial overlaps don't leave fragments
        unique = list(dict.fromkeys(t for t in terms if len(t.strip()) >= 2))
        unique.sort(key=len, reverse=True)
        return unique

    def _exact_match_text(self, text: str) -> list[tuple[ProjectEntry, str]]:
        norm_target = normalize_text(text)
        if not norm_target:
            return []
        matched: dict[str, tuple[ProjectEntry, str]] = {}
        for norm_term, raw_term, entry in self._norm_exact_index:
            if norm_term in norm_target and entry.name not in matched:
                matched[entry.name] = (entry, raw_term)
        return list(matched.values())

    def _fuzzy_match_text(self, text: str) -> tuple[ProjectEntry, str, float] | None:
        norm_target = normalize_text(text)
        if len(norm_target) < 3:
            return None
        scores: list[tuple[float, ProjectEntry, str]] = []
        for entry in self._entries:
            best_score = 0.0
            best_term = ""
            for term in entry.exact_terms:
                norm_term = normalize_text(term)
                if len(norm_term) < 3:
                    continue
                # Avoid tiny target falsely partial-matching huge alias
                if len(norm_target) < max(3, int(len(norm_term) * 0.6)):
                    continue
                score = float(fuzz.partial_ratio(norm_term, norm_target))
                if score > best_score:
                    best_score = score
                    best_term = term
            if best_score >= self.fuzzy_threshold:
                scores.append((best_score, entry, best_term))
        if not scores:
            return None
        scores.sort(key=lambda x: x[0], reverse=True)
        # Require unique leader (at least 5 points ahead of runner-up)
        if len(scores) >= 2 and (scores[0][0] - scores[1][0]) < 5.0:
            return None
        return scores[0][1], scores[0][2], scores[0][0]

    def _body_keyword_match(self, markdown_text: str) -> ProjectMatchResult | None:
        if not markdown_text.strip():
            return None
        headings = " ".join(_HEADING_PATTERN.findall(markdown_text[:3000]))
        excerpt = markdown_text[:1500]
        norm_headings = normalize_text(headings)
        norm_excerpt = normalize_text(excerpt)

        counts: list[tuple[int, ProjectEntry, str]] = []
        for entry in self._entries:
            total_hits = 0
            best_term = ""
            for term in entry.all_terms:
                norm_term = normalize_text(term)
                if len(norm_term) < 2:
                    continue
                h_hits = norm_headings.count(norm_term) * 2
                b_hits = norm_excerpt.count(norm_term)
                hits = h_hits + b_hits
                if hits > 0 and not best_term:
                    best_term = term
                total_hits += hits
            if total_hits > 0:
                counts.append((total_hits, entry, best_term))

        if not counts:
            return None
        counts.sort(key=lambda x: x[0], reverse=True)
        top_hits, top_entry, top_term = counts[0]
        second_hits = counts[1][0] if len(counts) > 1 else 0

        if top_hits >= 2 and (second_hits == 0 or top_hits >= second_hits * 2):
            confidence = min(0.90, 0.75 + 0.03 * min(top_hits - 2, 5))
            return ProjectMatchResult(
                project_names=[top_entry.name],
                project_codes=[top_entry.code] if top_entry.code else [],
                source="body",
                confidence=round(confidence, 2),
                matched_term=top_term,
                detail=f"body_hits={top_hits}, second_hits={second_hits}",
            )
        return ProjectMatchResult(
            project_names=[],
            project_codes=[],
            source="ambiguous",
            confidence=0.0,
            detail=f"ambiguous body hits: {[(e.name, c) for c, e, _ in counts[:3]]}",
        )

    def match_document(
        self,
        file_path: str | Path,
        *,
        base_dir: str | Path | None = None,
        markdown_text: str = "",
        llm_matcher: Callable[[str, str, str, list[str]], list[str]] | None = None,
    ) -> ProjectMatchResult:
        """Identify project(s) for an offline document using 5-level priority:
        1. Filename exact/alias match (conf 1.00)
        2. Parent directory segments deepest-to-shallowest exact/alias match (conf 0.95)
        3. Fuzzy match on filename, then parent directory segments (conf score/100)
        4. Body headings + first 1500 chars keyword/alias count (conf 0.75-0.90)
        5. Optional LLM matcher fallback (conf 0.60)
        """
        self._reload_if_needed()
        path = Path(file_path)
        stem = path.stem

        try:
            rel_path = path.resolve().relative_to(Path(base_dir).resolve()) if base_dir else path
        except ValueError:
            rel_path = path

        # Priority 1: Filename
        filename_hits = self._exact_match_text(stem)
        if filename_hits:
            return ProjectMatchResult(
                project_names=[e.name for e, _ in filename_hits],
                project_codes=[e.code for e, _ in filename_hits if e.code],
                source="filename",
                confidence=1.0,
                matched_term=",".join(t for _, t in filename_hits),
                detail=f"Matched filename '{stem}'",
            )

        # Priority 2: File path parent directories (deepest-to-shallowest)
        parent_parts = list(reversed(rel_path.parent.parts))
        for segment in parent_parts:
            if segment in ("", ".", ".."):
                continue
            seg_hits = self._exact_match_text(segment)
            if seg_hits:
                return ProjectMatchResult(
                    project_names=[e.name for e, _ in seg_hits],
                    project_codes=[e.code for e, _ in seg_hits if e.code],
                    source="path",
                    confidence=0.95,
                    matched_term=",".join(t for _, t in seg_hits),
                    detail=f"Matched parent dir '{segment}' in '{rel_path.as_posix()}'",
                )

        # Priority 3a: Fuzzy match on filename
        fuzzy_file = self._fuzzy_match_text(stem)
        if fuzzy_file:
            entry, term, score = fuzzy_file
            return ProjectMatchResult(
                project_names=[entry.name],
                project_codes=[entry.code] if entry.code else [],
                source="fuzzy_filename",
                confidence=round(score / 100.0, 2),
                matched_term=term,
                detail=f"Fuzzy filename score={score:.1f}",
            )

        # Priority 3b: Fuzzy match on parent directory segments (deepest-to-shallowest)
        for segment in parent_parts:
            if segment in ("", ".", ".."):
                continue
            fuzzy_seg = self._fuzzy_match_text(segment)
            if fuzzy_seg:
                entry, term, score = fuzzy_seg
                return ProjectMatchResult(
                    project_names=[entry.name],
                    project_codes=[entry.code] if entry.code else [],
                    source="fuzzy_path",
                    confidence=round(score / 100.0, 2),
                    matched_term=term,
                    detail=f"Fuzzy parent dir '{segment}' score={score:.1f}",
                )

        # Priority 4: Body headings + first 1500 chars
        body_result = self._body_keyword_match(markdown_text)
        if body_result and body_result.project_names:
            return body_result

        # Priority 5: Optional LLM fallback
        if llm_matcher is not None and self._entries:
            candidates = [e.name for e in self._entries]
            try:
                chosen = llm_matcher(path.name, rel_path.as_posix(), markdown_text[:1200], candidates)
                valid_entries = [e for e in self._entries if e.name in chosen]
                if valid_entries:
                    return ProjectMatchResult(
                        project_names=[e.name for e in valid_entries],
                        project_codes=[e.code for e in valid_entries if e.code],
                        source="llm",
                        confidence=0.60,
                        matched_term=",".join(e.name for e in valid_entries),
                        detail="Matched via optional LLM fallback",
                    )
            except Exception as exc:
                logger.warning("LLM project matcher failed for %s: %s", path.name, exc)

        if body_result and body_result.source == "ambiguous":
            return body_result

        return ProjectMatchResult(
            project_names=[],
            project_codes=[],
            source="unmatched",
            confidence=0.0,
            detail=f"No project matched for '{rel_path.as_posix()}'",
        )

    def match_query(self, query: str) -> list[str]:
        """Resolve all mentioned canonical project names from a user query (exact -> fuzzy)."""
        self._reload_if_needed()
        exact = self._exact_match_text(query)
        if exact:
            return [e.name for e, _ in exact]
        # Also check keywords for query convenience when uniquely matched
        norm_query = normalize_text(query)
        kw_matches: list[str] = []
        for entry in self._entries:
            for kw in entry.keywords:
                norm_kw = normalize_text(kw)
                if len(norm_kw) >= 2 and norm_kw in norm_query:
                    kw_matches.append(entry.name)
                    break
        if kw_matches:
            return kw_matches
        fuzzy = self._fuzzy_match_text(query)
        if fuzzy:
            return [fuzzy[0].name]
        return []
