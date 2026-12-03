"""Configuration-driven Intranet Search API provider for zero-code migration from Tavily."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from app.core.exceptions import SearchServiceError
from app.services.search.base import SearchHit

logger = logging.getLogger(__name__)


def extract_nested_path(data: Any, dotted_path: str) -> Any:
    """Resolve nested dict keys using dotted path syntax like 'data.items'."""
    if not dotted_path:
        return data
    current = data
    for key in dotted_path.split("."):
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


class IntranetSearchProvider:
    """Calls an internal enterprise search REST API via configurable template & JSON field mapping."""

    name: str = "intranet"
    is_external: bool = False

    def __init__(
        self,
        *,
        url: str,
        method: str = "POST",
        auth_header: str = "",
        body_template: str = '{"keyword": "{query}", "size": {max_results}}',
        results_path: str = "data.items",
        field_map: dict[str, str] | None = None,
        timeout_seconds: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url
        self.method = method.upper()
        self.auth_header = auth_header
        self.body_template = body_template
        self.results_path = results_path
        self.field_map = field_map or {
            "title": "title",
            "url": "link",
            "content": "summary",
            "published_at": "publishTime",
        }
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _build_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.auth_header:
            if ":" in self.auth_header:
                k, v = self.auth_header.split(":", 1)
                headers[k.strip()] = v.strip()
            else:
                headers["Authorization"] = self.auth_header.strip()
        return headers

    def _render_body(self, query: str, max_results: int) -> dict[str, Any]:
        # Safely escape query string for JSON substitution
        escaped_query = json.dumps(query, ensure_ascii=False)[1:-1]
        rendered = self.body_template.replace("{query}", escaped_query).replace(
            "{max_results}", str(max_results)
        )
        return json.loads(rendered)

    async def search(self, query: str, *, max_results: int = 6) -> list[SearchHit]:
        if not self.url:
            raise SearchServiceError(
                public_message="内网检索 API 地址尚未配置",
                internal_detail="INTRANET_SEARCH_URL is empty",
            )

        headers = self._build_headers()
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.timeout_seconds)

        try:
            if self.method == "GET":
                params = {"q": query, "query": query, "size": max_results}
                resp = await client.get(self.url, params=params, headers=headers)
            else:
                payload = self._render_body(query, max_results)
                resp = await client.post(self.url, json=payload, headers=headers)
            resp.raise_for_status()
            body = resp.json()
        except Exception as exc:
            raise SearchServiceError(
                public_message="内网检索服务暂时不可用，请稍后重试",
                internal_detail=f"Intranet search API error: {exc}",
            ) from exc
        finally:
            if owns_client:
                await client.aclose()

        raw_items = extract_nested_path(body, self.results_path)
        if not isinstance(raw_items, list):
            return []

        title_k = self.field_map.get("title", "title")
        url_k = self.field_map.get("url", "url")
        content_k = self.field_map.get("content", "content")
        pub_k = self.field_map.get("published_at", "published_at")
        score_k = self.field_map.get("score", "score")

        hits: list[SearchHit] = []
        for item in raw_items[:max_results]:
            if not isinstance(item, dict):
                continue
            hits.append(
                SearchHit(
                    title=str(extract_nested_path(item, title_k) or "无标题"),
                    url=str(extract_nested_path(item, url_k) or ""),
                    content=str(extract_nested_path(item, content_k) or ""),
                    score=float(extract_nested_path(item, score_k) or 0.0),
                    published_at=extract_nested_path(item, pub_k),
                    provider=self.name,
                )
            )
        return hits
