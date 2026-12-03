"""Shared offline test fixtures (FakeEmbeddings, FakeChatModel, in-memory Qdrant)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from qdrant_client import QdrantClient

from app.core.project_registry import ProjectRegistry
from app.services.rag.sparse_encoder import ChineseBM25SparseEncoder
from app.services.rag.vector_store import QdrantHybridStore

ROOT_DIR = Path(__file__).resolve().parents[1]


class DeterministicHashEmbeddings(Embeddings):
    """Zero-network deterministic 64-dim bag-of-ngrams embeddings for offline Qdrant tests."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        clean = text.strip().lower()
        if not clean:
            vec[0] = 1.0
            return vec
        # Character bigrams + single chars give reliable Chinese & English lexical overlap
        grams = [clean[i : i + 2] for i in range(max(len(clean) - 1, 1))]
        for g in grams:
            h = hashlib.md5(g.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "big") % self.dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeStructuredRunnable:
    def __init__(self, schema: type[Any], handler: Callable[[type[Any], Any], Any]) -> None:
        self.schema = schema
        self.handler = handler

    async def ainvoke(self, messages: Any) -> Any:
        return self.handler(self.schema, messages)

    def invoke(self, messages: Any) -> Any:
        return self.handler(self.schema, messages)


class FakeChatModel:
    """Minimal duck-typed async ChatModel supporting ainvoke() and with_structured_output()."""

    def __init__(
        self,
        *,
        text_reply: str | Callable[[Any], str] = "这是模拟生成的回答。",
        structured_handler: Callable[[type[Any], Any], Any] | None = None,
    ) -> None:
        self._text_reply = text_reply
        self._structured_handler = structured_handler

    def with_structured_output(self, schema: type[Any]) -> FakeStructuredRunnable:
        if self._structured_handler is None:
            raise RuntimeError(f"No structured_handler registered for {schema}")
        return FakeStructuredRunnable(schema, self._structured_handler)

    async def ainvoke(self, messages: Any) -> AIMessage:
        content = self._text_reply(messages) if callable(self._text_reply) else self._text_reply
        return AIMessage(content=content)

    def invoke(self, messages: Any) -> AIMessage:
        content = self._text_reply(messages) if callable(self._text_reply) else self._text_reply
        return AIMessage(content=content)


@pytest.fixture
def project_registry() -> ProjectRegistry:
    return ProjectRegistry(ROOT_DIR / "data" / "projects.yaml", fuzzy_threshold=85)


@pytest.fixture
def fake_embeddings() -> DeterministicHashEmbeddings:
    return DeterministicHashEmbeddings(dim=64)


@pytest.fixture
def memory_hybrid_store(fake_embeddings: DeterministicHashEmbeddings) -> QdrantHybridStore:
    client = QdrantClient(":memory:")
    return QdrantHybridStore(
        client=client,
        collection_name="test_enterprise_knowledge",
        embeddings=fake_embeddings,
        sparse_encoder=ChineseBM25SparseEncoder(title_boost=2.5),
    )
