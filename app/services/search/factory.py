"""Factory for creating Tavily, Intranet, or disabled SearchProvider from Settings."""

from __future__ import annotations

from app.core.config import Settings
from app.services.search.base import SearchProvider
from app.services.search.intranet_provider import IntranetSearchProvider
from app.services.search.tavily_provider import TavilySearchProvider


def create_search_provider(settings: Settings) -> SearchProvider | None:
    provider = settings.web_search_provider
    if provider == "none":
        return None
    if provider == "intranet":
        return IntranetSearchProvider(
            url=settings.intranet_search_url,
            method=settings.intranet_search_method,
            auth_header=settings.intranet_search_auth_header,
            body_template=settings.intranet_search_body_template,
            results_path=settings.intranet_search_results_path,
            field_map=settings.intranet_field_map_dict,
            timeout_seconds=settings.web_search_timeout_seconds,
        )
    return TavilySearchProvider(
        api_key=settings.tavily_api_key,
        search_depth=settings.web_search_depth,
        timeout_seconds=settings.web_search_timeout_seconds,
    )
