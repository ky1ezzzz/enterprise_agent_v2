"""Schemas for pluggable Web / Intranet search."""

from __future__ import annotations

from pydantic import BaseModel, Field


class WebSearchCitation(BaseModel):
    index: int = Field(..., ge=1, description="引用编号 [W n]")
    title: str
    url: str = ""
    snippet: str = ""
    published_at: str | None = None
    score: float = 0.0
    rerank_score: float | None = None
    provider: str = ""


class WebSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="联网/内网搜索问题")
    user_id: str | None = Field(default=None, max_length=128)
    session_id: str | None = Field(default=None, max_length=128)
    max_results: int | None = Field(default=None, ge=1, le=20)
    generate_answer: bool = True


class WebSearchResponse(BaseModel):
    query: str
    sanitized_query: str
    sanitized_terms: list[str] = Field(default_factory=list)
    provider: str
    answer: str = ""
    rerank_fallback: bool = False
    citations: list[WebSearchCitation] = Field(default_factory=list)
    request_id: str | None = None
