"""Tests for Web/Intranet search providers, QuerySanitizer, and provider=none degradation."""

from __future__ import annotations

import json

import httpx
import pytest

from app.core.project_registry import ProjectRegistry
from app.services.rag.reranker import OllamaReranker
from app.services.search.intranet_provider import IntranetSearchProvider
from app.services.search.sanitizer import QuerySanitizer
from app.services.search.tavily_provider import TavilySearchProvider
from app.services.search.web_search_service import WebSearchService
from tests.conftest import FakeChatModel


class _FakeTavilyTool:
    def __init__(self) -> None:
        self.last_query: str = ""

    def invoke(self, payload: dict[str, str]) -> dict[str, object]:
        self.last_query = payload["query"]
        return {
            "results": [
                {
                    "title": "2025 金融风控 AI Agent 行业趋势",
                    "url": "https://example.com/risk-ai-2025",
                    "content": "银行实时风控正结合多智能体与图数据库降低延迟。",
                    "score": 0.91,
                }
            ]
        }


@pytest.mark.asyncio
async def test_tavily_sanitizes_internal_project_terms_before_external_call(
    project_registry: ProjectRegistry,
) -> None:
    fake_tool = _FakeTavilyTool()
    provider = TavilySearchProvider(api_key="tvly-test", tool_instance=fake_tool)
    svc = WebSearchService(
        provider=provider,
        sanitizer=QuerySanitizer(project_registry),
        reranker=OllamaReranker(provider="none"),
        llm=FakeChatModel(text_reply="根据 [W 1] 行业趋势如下。"),
        allow_internal_terms=False,
    )

    resp = await svc.search_and_answer("华东行风控 PRJ-2025-001 行业实时风控架构趋势")
    assert "华东行风控" not in fake_tool.last_query
    assert "PRJ-2025-001" not in fake_tool.last_query
    assert "华东行风控" in resp.sanitized_terms
    assert "PRJ-2025-001" in resp.sanitized_terms
    assert len(resp.citations) == 1
    assert resp.citations[0].url == "https://example.com/risk-ai-2025"


@pytest.mark.asyncio
async def test_intranet_provider_template_mapping_and_keeps_internal_terms(
    project_registry: ProjectRegistry,
) -> None:
    captured_body: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "code": 0,
                "data": {
                    "items": [
                        {
                            "title": "内网公告：华东银行风控运维升级",
                            "link": "http://portal.corp.local/news/101",
                            "summary": "本周六晚间进行集群演练。",
                            "publishTime": "2025-05-01",
                        }
                    ]
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = IntranetSearchProvider(
            url="http://search.corp.local/api/search",
            method="POST",
            auth_header="X-Api-Key: secret",
            body_template='{"keyword": "{query}", "size": {max_results}}',
            results_path="data.items",
            field_map={"title": "title", "url": "link", "content": "summary", "published_at": "publishTime"},
            client=client,
        )
        svc = WebSearchService(
            provider=provider,
            sanitizer=QuerySanitizer(project_registry),
            reranker=OllamaReranker(provider="none"),
            llm=FakeChatModel(text_reply="内网公告显示 [W 1] 将进行演练。"),
            allow_internal_terms=False,
        )
        resp = await svc.search_and_answer("华东行风控 内网公告")

    # Intranet provider is NOT external, so internal project terms are preserved
    assert "华东行风控" in str(captured_body.get("keyword"))
    assert resp.sanitized_terms == []
    assert resp.provider == "intranet"
    assert resp.citations[0].url == "http://portal.corp.local/news/101"
    assert resp.citations[0].published_at == "2025-05-01"


@pytest.mark.asyncio
async def test_disabled_search_provider_degrades_gracefully(project_registry: ProjectRegistry) -> None:
    svc = WebSearchService(
        provider=None,
        sanitizer=QuerySanitizer(project_registry),
        reranker=OllamaReranker(provider="none"),
    )
    resp = await svc.search_and_answer("最新行业新闻")
    assert resp.provider == "none"
    assert resp.citations == []
    assert "未开启" in resp.answer
