"""Schemas for Semantic Router, Agent Chat, and Unified Error Responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.rag import KnowledgeSearchResponse, RagCitation
from app.schemas.search import WebSearchCitation, WebSearchResponse
from app.schemas.sql import SqlQueryResponse

IntentType = Literal["sql_chart", "knowledge_rag", "web_search", "hybrid", "general_chat"]


class SubQueries(BaseModel):
    sql: str | None = None
    knowledge: str | None = None
    web: str | None = None


class IntentDecision(BaseModel):
    intent: IntentType = Field(default="general_chat")
    rewritten_query: str = Field(default="")
    sub_queries: SubQueries = Field(default_factory=SubQueries)
    mentioned_projects: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reason: str = Field(default="")


class AgentChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="用户提问")
    session_id: str = Field(default="default", min_length=1, max_length=128)
    user_id: str | None = Field(default=None, max_length=128)
    project_filter: list[str] | None = Field(default=None, description="可选显式限定项目")


class AgentChatResponse(BaseModel):
    request_id: str
    session_id: str
    intent: IntentType
    intent_decision: IntentDecision
    answer: str
    sql_result: SqlQueryResponse | None = None
    rag_result: KnowledgeSearchResponse | None = None
    web_result: WebSearchResponse | None = None
    citations: list[RagCitation] = Field(default_factory=list)
    web_citations: list[WebSearchCitation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
