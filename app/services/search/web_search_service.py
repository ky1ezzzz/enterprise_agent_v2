"""Web / Intranet search service combining sanitization, pluggable retrieval, Ollama reranking & synthesis."""

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.middleware.context import record_audit_field
from app.schemas.search import WebSearchCitation, WebSearchResponse
from app.services.rag.reranker import OllamaReranker
from app.services.search.base import SearchHit, SearchProvider
from app.services.search.sanitizer import QuerySanitizer

logger = logging.getLogger(__name__)

_WEB_SYSTEM_PROMPT = """你是企业信息检索助手。请严格依据下方检索到的外部网页或内网搜索结果回答用户问题。
规则：
1. 仅陈述参考来源中支持的事实，不编造数据或链接。
2. 在关键结论后使用 `[W 1]`、`[W 2]` 标注来源编号，必要时提示数据时效性。
3. 回答简洁、结构清晰。"""


class WebSearchService:
    """Executes query sanitization -> SearchProvider -> OllamaReranker -> grounded [W n] synthesis."""

    def __init__(
        self,
        *,
        provider: SearchProvider | None,
        sanitizer: QuerySanitizer,
        reranker: OllamaReranker,
        llm: BaseChatModel | None = None,
        allow_internal_terms: bool = False,
        default_max_results: int = 6,
    ) -> None:
        self.provider = provider
        self.sanitizer = sanitizer
        self.reranker = reranker
        self.llm = llm
        self.allow_internal_terms = allow_internal_terms
        self.default_max_results = default_max_results

    @property
    def enabled(self) -> bool:
        return self.provider is not None

    async def search_and_answer(
        self,
        query: str,
        *,
        max_results: int | None = None,
        generate_answer: bool = True,
        history_text: str = "",
    ) -> WebSearchResponse:
        if self.provider is None:
            return WebSearchResponse(
                query=query,
                sanitized_query=query,
                sanitized_terms=[],
                provider="none",
                answer="当前系统未开启外部或内网实时检索能力（WEB_SEARCH_PROVIDER=none）。",
                citations=[],
            )

        # Only sanitize when sending query to an external search provider
        allow_internal = self.allow_internal_terms or (not self.provider.is_external)
        san = self.sanitizer.sanitize(query, allow_internal_terms=allow_internal)
        limit = max_results or self.default_max_results

        hits: list[SearchHit] = await self.provider.search(san.sanitized_query, max_results=limit)

        rerank_fallback = False
        ordered: list[tuple[SearchHit, float | None]] = []
        if hits:
            if self.reranker.provider != "none":
                texts = [f"{h.title}\n{h.content}" for h in hits]
                outcome = await self.reranker.rerank_texts(
                    san.sanitized_query,
                    texts,
                    top_n=min(limit, len(hits)),
                )
                rerank_fallback = outcome.fallback
                for idx, rscore in outcome.items:
                    ordered.append((hits[idx], None if outcome.fallback else rscore))
            else:
                ordered = [(h, None) for h in hits]

        citations: list[WebSearchCitation] = []
        audit_web: list[dict[str, object]] = []
        for i, (hit, rscore) in enumerate(ordered, start=1):
            citations.append(
                WebSearchCitation(
                    index=i,
                    title=hit.title,
                    url=hit.url,
                    snippet=hit.content[:280],
                    published_at=hit.published_at,
                    score=round(hit.score, 4),
                    rerank_score=round(rscore, 4) if rscore is not None else None,
                    provider=hit.provider or self.provider.name,
                )
            )
            audit_web.append(
                {
                    "title": hit.title,
                    "url": hit.url,
                    "provider": hit.provider or self.provider.name,
                    "rerank_score": round(rscore, 4) if rscore is not None else None,
                }
            )

        record_audit_field(web_hits=audit_web)

        answer = ""
        if generate_answer:
            if not citations:
                answer = "实时检索未找到相关结果，请尝试更换更通用的检索关键词。"
            elif self.llm is None:
                answer = f"已完成实时检索，共获取 {len(citations)} 条结果。"
            else:
                blocks = [
                    f"[W {c.index}] 标题：{c.title}\n链接：{c.url}\n摘要：{c.snippet}"
                    for c in citations
                ]
                messages = [
                    SystemMessage(content=_WEB_SYSTEM_PROMPT),
                    HumanMessage(
                        content=(
                            f"### 对话历史\n{history_text or '（无）'}\n\n"
                            f"### 检索结果\n" + "\n\n".join(blocks) + "\n\n"
                            f"### 用户问题\n{query}"
                        )
                    ),
                ]
                resp = await self.llm.ainvoke(messages)
                answer = str(resp.content).strip()

        return WebSearchResponse(
            query=query,
            sanitized_query=san.sanitized_query,
            sanitized_terms=san.removed_terms,
            provider=self.provider.name,
            answer=answer,
            rerank_fallback=rerank_fallback,
            citations=citations,
        )
