"""Tests for OllamaReranker (ollama_logprobs, auto fallback to ollama_score, http_rerank, error fallback)."""

from __future__ import annotations

import httpx
import pytest

from app.services.rag.reranker import OllamaReranker


@pytest.mark.asyncio
async def test_ollama_logprobs_exact_softmax_ordering() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        if "DOC_HIGH" in body:
            return httpx.Response(
                200,
                json={
                    "response": "yes",
                    "logprobs": [{"top_logprobs": [{"token": "yes", "logprob": -0.05}, {"token": "no", "logprob": -3.2}]}],
                },
            )
        return httpx.Response(
            200,
            json={
                "response": "no",
                "logprobs": [{"top_logprobs": [{"token": "no", "logprob": -0.02}, {"token": "yes", "logprob": -4.5}]}],
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        reranker = OllamaReranker(provider="ollama_logprobs", ollama_base_url="http://mock-ollama")
        outcome = await reranker.rerank_texts("预算", ["DOC_LOW 无关", "DOC_HIGH 相关"], top_n=2, client=client)

    assert outcome.fallback is False
    assert outcome.provider_used == "ollama_logprobs"
    assert outcome.items[0][0] == 1  # DOC_HIGH ranked first
    assert outcome.items[0][1] > 0.9
    assert outcome.items[1][0] == 0
    assert outcome.items[1][1] < 0.1


@pytest.mark.asyncio
async def test_ollama_logprobs_auto_falls_back_to_ollama_score_when_omitted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8")
        # First pass (logprobs) returns no logprobs field; second pass (ollama_score) returns numeric score
        if "相关性分数" in body:
            score = "0.92" if "TARGET" in body else "0.15"
            return httpx.Response(200, json={"response": score})
        return httpx.Response(200, json={"response": "yes"})  # missing logprobs

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        reranker = OllamaReranker(provider="ollama_logprobs", ollama_base_url="http://mock-ollama")
        outcome = await reranker.rerank_texts("问题", ["OTHER", "TARGET"], top_n=2, client=client)

    assert outcome.fallback is False
    assert outcome.provider_used == "ollama_score"
    assert outcome.items[0][0] == 1
    assert outcome.items[0][1] == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_http_rerank_and_connection_error_graceful_fallback() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"results": [{"index": 2, "relevance_score": 0.98}, {"index": 0, "relevance_score": 0.61}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as client:
        rr = OllamaReranker(provider="http_rerank", http_url="http://intranet-rerank/v1/rerank")
        out = await rr.rerank_texts("q", ["d0", "d1", "d2"], top_n=2, client=client)
        assert out.provider_used == "http_rerank"
        assert [idx for idx, _ in out.items] == [2, 0]

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_handler)) as client:
        rr_fail = OllamaReranker(provider="ollama_logprobs", ollama_base_url="http://down-ollama")
        out_fail = await rr_fail.rerank_texts("q", ["d0", "d1", "d2"], top_n=2, client=client)
        assert out_fail.fallback is True
        assert [idx for idx, _ in out_fail.items] == [0, 1]
