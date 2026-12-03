"""Schemas for Enterprise Knowledge Base Hybrid RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RagCitation(BaseModel):
    index: int = Field(..., ge=1, description="引用编号 [K n]")
    doc_id: str
    file_name: str
    source_file: str
    project_names: list[str] = Field(default_factory=list)
    section_path: str = ""
    chunk_index: int = 0
    score: float = 0.0
    rerank_score: float | None = None
    snippet: str = ""


class KnowledgeSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="知识库检索问题")
    user_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    project_names: list[str] | None = Field(default=None, description="可选显式限定项目名单")
    doc_type: str | None = Field(default=None, description="可选文档类型过滤")
    search_mode: Literal["hybrid", "dense", "sparse"] | None = Field(default=None)
    use_rerank: bool = True
    top_n: int | None = Field(default=None, ge=1, le=20)
    generate_answer: bool = True


class KnowledgeSearchResponse(BaseModel):
    query: str
    answer: str = ""
    resolved_projects: list[str] = Field(default_factory=list)
    scope_fallback: bool = False
    search_mode: str = "hybrid"
    rerank_provider: str = ""
    rerank_fallback: bool = False
    citations: list[RagCitation] = Field(default_factory=list)
    contexts: list[str] = Field(default_factory=list)
    request_id: str | None = None
