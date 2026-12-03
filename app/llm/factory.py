"""Factory functions for OpenAI-compatible Chat LLM and local Ollama Embeddings."""

from __future__ import annotations

from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI

from app.core.config import Settings


def create_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
    temperature: float | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """Create an OpenAI-compatible ChatOpenAI client."""
    return ChatOpenAI(
        model=model or settings.openai_model,
        api_key=settings.openai_api_key or "sk-placeholder",
        base_url=settings.openai_base_url,
        temperature=settings.openai_temperature if temperature is None else temperature,
        timeout=settings.openai_timeout_seconds,
        streaming=streaming,
    )


def create_embeddings(settings: Settings) -> OllamaEmbeddings:
    """Create a local OllamaEmbeddings client (keeps internal documents strictly on-premise)."""
    return OllamaEmbeddings(
        model=settings.ollama_embedding_model,
        base_url=settings.ollama_base_url,
    )
