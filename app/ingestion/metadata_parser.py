"""Document metadata extraction combining file attributes and ProjectRegistry matching."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from app.core.project_registry import ProjectMatchResult, ProjectRegistry
from app.ingestion.file_detector import FileDetectionResult


@dataclass
class DocumentMetadata:
    doc_id: str
    file_name: str
    source_file: str  # Relative POSIX path under base_dir
    file_type: str
    doc_type: str  # project_doc | policy_doc | glossary_doc | general_doc
    sha256: str
    project_names: list[str] = field(default_factory=list)
    project_codes: list[str] = field(default_factory=list)
    match_source: str = "unmatched"
    match_confidence: float = 0.0
    matched_term: str = ""
    match_detail: str = ""

    def to_payload(self) -> dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "file_name": self.file_name,
            "source_file": self.source_file,
            "file_type": self.file_type,
            "doc_type": self.doc_type,
            "sha256": self.sha256,
            "project_names": list(self.project_names),
            "project_codes": list(self.project_codes),
            "match_source": self.match_source,
            "match_confidence": self.match_confidence,
        }


def _infer_doc_type(rel_posix: str, project_match: ProjectMatchResult) -> str:
    lower = rel_posix.lower()
    if project_match.project_names or "projects/" in lower or "项目" in rel_posix:
        return "project_doc"
    if any(k in lower for k in ("policy", "制度", "规范", "reimbursement", "报销", "security", "安全")):
        return "policy_doc"
    if any(k in lower for k in ("glossary", "指标", "口径", "metric")):
        return "glossary_doc"
    return "general_doc"


def parse_document_metadata(
    *,
    detection: FileDetectionResult,
    base_dir: Path,
    sha256: str,
    markdown_text: str,
    registry: ProjectRegistry,
    llm_matcher: Callable[[str, str, str, list[str]], list[str]] | None = None,
) -> DocumentMetadata:
    try:
        rel_posix = detection.path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel_posix = detection.path.name

    doc_id = hashlib.sha256(rel_posix.encode("utf-8")).hexdigest()[:24]

    match = registry.match_document(
        detection.path,
        base_dir=base_dir,
        markdown_text=markdown_text,
        llm_matcher=llm_matcher,
    )
    doc_type = _infer_doc_type(rel_posix, match)

    return DocumentMetadata(
        doc_id=doc_id,
        file_name=detection.path.name,
        source_file=rel_posix,
        file_type=detection.detected_type,
        doc_type=doc_type,
        sha256=sha256,
        project_names=match.project_names,
        project_codes=match.project_codes,
        match_source=match.source,
        match_confidence=match.confidence,
        matched_term=match.matched_term,
        match_detail=match.detail,
    )
