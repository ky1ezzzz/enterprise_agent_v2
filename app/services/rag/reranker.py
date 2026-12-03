"""Local Ollama Reranker supporting ollama_logprobs, ollama_score, http_rerank, and graceful fallback."""

from __future__ import annotations

import asyncio
import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import httpx
from langchain_core.callbacks import Callbacks
from langchain_core.documents import BaseDocumentCompressor, Document
from pydantic import ConfigDict

logger = logging.getLogger(__name__)

RerankMode = Literal["ollama_logprobs", "ollama_score", "http_rerank", "none"]

_NUMBER_RE = re.compile(r"(?:1(?:\.0+)?|0(?:\.\d+)?)")

_QWEN_RERANK_PROMPT = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
    "<Instruct>: Given a user query, retrieve relevant enterprise passages that answer the query.\n"
    "<Query>: {query}\n"
    "<Document>: {document}<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

_SCORE_PROMPT = (
    "请判断以下文档片段与用户问题的相关性，仅输出一个 0 到 1 之间的小数（如 0.85），不要输出其他任何解释。\n"
    "用户问题：{query}\n"
    "文档片段：{document}\n"
    "相关性分数："
)


@dataclass
class RerankOutcome:
    items: list[tuple[int, float]]  # list of (original_index, rerank_score) sorted desc
    provider_used: str
    fallback: bool = False


def _extract_yes_no_prob(payload: dict[str, Any]) -> float | None:
    """Compute P(yes) / (P(yes) + P(no)) from Ollama /api/generate logprobs response."""
    logprobs = payload.get("logprobs")
    if not isinstance(logprobs, list) or not logprobs:
        return None
    first = logprobs[0]
    top_lp = first.get("top_logprobs") if isinstance(first, dict) else None
    if not isinstance(top_lp, list) or not top_lp:
        return None

    yes_lp: float | None = None
    no_lp: float | None = None
    for entry in top_lp:
        if not isinstance(entry, dict):
            continue
        tok = str(entry.get("token", "")).strip().lower()
        lp = entry.get("logprob")
        if not isinstance(lp, (int, float)):
            continue
        if tok == "yes" and (yes_lp is None or lp > yes_lp):
            yes_lp = float(lp)
        elif tok == "no" and (no_lp is None or lp > no_lp):
            no_lp = float(lp)

    if yes_lp is None and no_lp is None:
        return None
    if yes_lp is None:
        return 0.0
    if no_lp is None:
        return 1.0

    # Numerically stable 2-class softmax
    max_lp = max(yes_lp, no_lp)
    p_yes = math.exp(yes_lp - max_lp)
    p_no = math.exp(no_lp - max_lp)
    return p_yes / (p_yes + p_no)


def _parse_numeric_score(text: str) -> float:
    cleaned = text.strip().lower()
    if cleaned.startswith("yes"):
        return 0.9
    if cleaned.startswith("no"):
        return 0.1
    m = _NUMBER_RE.search(cleaned)
    if m:
        return max(0.0, min(1.0, float(m.group(0))))
    return 0.5


class OllamaReranker(BaseDocumentCompressor):
    """Reranks retrieved chunks or web snippets locally via Ollama or intranet Cohere-compatible API."""

    provider: RerankMode = "ollama_logprobs"
    ollama_base_url: str = "http://localhost:11434"
    model: str = "dengcao/Qwen3-Reranker-0.6B:Q8_0"
    http_url: str = ""
    http_api_key: str = ""
    concurrency: int = 4
    timeout_seconds: float = 15.0
    top_n: int = 5

    model_config = ConfigDict(arbitrary_types_allowed=True)

    async def rerank_texts(
        self,
        query: str,
        texts: list[str],
        *,
        top_n: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> RerankOutcome:
        limit = top_n or self.top_n
        if not texts:
            return RerankOutcome(items=[], provider_used=self.provider, fallback=False)
        if self.provider == "none":
            return RerankOutcome(
                items=[(i, 1.0 / (i + 1)) for i in range(min(len(texts), limit))],
                provider_used="none",
                fallback=False,
            )

        owns_client = client is None
        http_client = client or httpx.AsyncClient(timeout=self.timeout_seconds)
        try:
            if self.provider == "http_rerank":
                scored = await self._rerank_via_http(http_client, query, texts, limit)
                return RerankOutcome(items=scored[:limit], provider_used="http_rerank", fallback=False)

            if self.provider == "ollama_logprobs":
                scored, used_mode = await self._rerank_via_ollama_logprobs(http_client, query, texts)
                return RerankOutcome(items=scored[:limit], provider_used=used_mode, fallback=False)

            # ollama_score
            scored = await self._rerank_via_ollama_score(http_client, query, texts)
            return RerankOutcome(items=scored[:limit], provider_used="ollama_score", fallback=False)
        except Exception as exc:
            logger.warning(
                "Reranker (%s) failed, gracefully falling back to RRF order: %s",
                self.provider,
                exc,
            )
            return RerankOutcome(
                items=[(i, 0.0) for i in range(min(len(texts), limit))],
                provider_used=self.provider,
                fallback=True,
            )
        finally:
            if owns_client:
                await http_client.aclose()

    async def _rerank_via_http(
        self,
        client: httpx.AsyncClient,
        query: str,
        texts: list[str],
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not self.http_url:
            raise ValueError("RERANK_HTTP_URL is empty for http_rerank provider")
        headers = {"Content-Type": "application/json"}
        if self.http_api_key:
            headers["Authorization"] = f"Bearer {self.http_api_key}"
        payload = {
            "model": self.model,
            "query": query,
            "documents": [t[:2000] for t in texts],
            "top_n": min(top_n, len(texts)),
        }
        resp = await client.post(self.http_url, json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        raw_results = data.get("results", [])
        scored = [
            (int(item["index"]), float(item["relevance_score"]))
            for item in raw_results
            if "index" in item and "relevance_score" in item
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    async def _score_one_logprobs(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        idx: int,
        query: str,
        doc: str,
    ) -> tuple[int, float | None, str]:
        url = f"{self.ollama_base_url.rstrip('/')}/api/generate"
        body = {
            "model": self.model,
            "prompt": _QWEN_RERANK_PROMPT.format(query=query, document=doc[:1600]),
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": 5,
            "options": {"temperature": 0.0, "num_predict": 1},
        }
        async with sem:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            payload = resp.json()
            prob = _extract_yes_no_prob(payload)
            return idx, prob, str(payload.get("response", ""))

    async def _rerank_via_ollama_logprobs(
        self,
        client: httpx.AsyncClient,
        query: str,
        texts: list[str],
    ) -> tuple[list[tuple[int, float]], str]:
        sem = asyncio.Semaphore(self.concurrency)
        tasks = [
            self._score_one_logprobs(client, sem, i, query, doc)
            for i, doc in enumerate(texts)
        ]
        results = await asyncio.gather(*tasks)

        # If Ollama server omitted logprobs completely, fall back to ollama_score
        if all(prob is None for _, prob, _ in results):
            logger.info("Ollama server omitted logprobs; automatically falling back to ollama_score")
            scored = await self._rerank_via_ollama_score(client, query, texts)
            return scored, "ollama_score"

        scored: list[tuple[int, float]] = []
        for idx, prob, raw_text in results:
            score = prob if prob is not None else _parse_numeric_score(raw_text)
            scored.append((idx, round(score, 6)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored, "ollama_logprobs"

    async def _score_one_numeric(
        self,
        client: httpx.AsyncClient,
        sem: asyncio.Semaphore,
        idx: int,
        query: str,
        doc: str,
    ) -> tuple[int, float]:
        url = f"{self.ollama_base_url.rstrip('/')}/api/generate"
        body = {
            "model": self.model,
            "prompt": _SCORE_PROMPT.format(query=query, document=doc[:1600]),
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 8},
        }
        async with sem:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            payload = resp.json()
            return idx, _parse_numeric_score(str(payload.get("response", "")))

    async def _rerank_via_ollama_score(
        self,
        client: httpx.AsyncClient,
        query: str,
        texts: list[str],
    ) -> list[tuple[int, float]]:
        sem = asyncio.Semaphore(self.concurrency)
        tasks = [
            self._score_one_numeric(client, sem, i, query, doc)
            for i, doc in enumerate(texts)
        ]
        scored = list(await asyncio.gather(*tasks))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """Synchronous BaseDocumentCompressor entry point."""
        texts = [d.page_content for d in documents]
        outcome = asyncio.run(self.rerank_texts(query, texts, top_n=self.top_n))
        output: list[Document] = []
        for idx, score in outcome.items:
            doc = documents[idx]
            meta = dict(doc.metadata)
            meta["rerank_score"] = score
            meta["rerank_fallback"] = outcome.fallback
            output.append(Document(page_content=doc.page_content, metadata=meta))
        return output

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """Async BaseDocumentCompressor entry point."""
        texts = [d.page_content for d in documents]
        outcome = await self.rerank_texts(query, texts, top_n=self.top_n)
        output: list[Document] = []
        for idx, score in outcome.items:
            doc = documents[idx]
            meta = dict(doc.metadata)
            meta["rerank_score"] = score
            meta["rerank_fallback"] = outcome.fallback
            output.append(Document(page_content=doc.page_content, metadata=meta))
        return output
