"""Application settings loaded from environment variables / .env file."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "Enterprise AI Agent"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # OpenAI-compatible LLM
    openai_api_key: str = ""
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_temperature: float = 0.0
    openai_timeout_seconds: int = 45

    # Local Ollama (Embedding + Rerank)
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "bge-m3"
    ollama_rerank_model: str = "dengcao/Qwen3-Reranker-0.6B:Q8_0"
    rerank_provider: Literal["ollama_logprobs", "ollama_score", "http_rerank", "none"] = (
        "ollama_logprobs"
    )
    rerank_http_url: str = ""
    rerank_http_api_key: str = ""
    rerank_concurrency: int = Field(default=4, ge=1, le=32)
    rerank_timeout_seconds: float = Field(default=15.0, gt=0)

    # Web / Intranet Search
    web_search_provider: Literal["tavily", "intranet", "none"] = "tavily"
    tavily_api_key: str = ""
    web_search_max_results: int = Field(default=6, ge=1, le=20)
    web_search_depth: Literal["basic", "advanced"] = "basic"
    web_search_timeout_seconds: float = Field(default=15.0, gt=0)
    web_search_allow_internal_terms: bool = False

    # Intranet Search API (for future zero-code switch)
    intranet_search_url: str = ""
    intranet_search_method: Literal["GET", "POST"] = "POST"
    intranet_search_auth_header: str = ""
    intranet_search_body_template: str = '{"keyword": "{query}", "size": {max_results}}'
    intranet_search_results_path: str = "data.items"
    intranet_search_field_map: str = (
        '{"title":"title","url":"link","content":"summary","published_at":"publishTime"}'
    )

    # Project Registry
    project_registry_path: str = "./data/projects.yaml"
    project_fuzzy_threshold: int = Field(default=85, ge=50, le=100)

    # MySQL Read-Only BI Database
    mysql_dsn: str = (
        "mysql+pymysql://agent_readonly:agent_readonly_pwd@localhost:3306/"
        "enterprise_bi?charset=utf8mb4"
    )
    sql_allowed_tables: str = ""
    sql_max_rows: int = Field(default=200, ge=1, le=2000)
    sql_max_retries: int = Field(default=2, ge=0, le=5)
    sql_query_timeout_seconds: int = Field(default=15, ge=1, le=120)
    sql_schema_cache_ttl_seconds: int = Field(default=300, ge=10)

    # Qdrant & Hybrid RAG
    qdrant_mode: Literal["remote", "local"] = "remote"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_local_path: str = "./data/qdrant_local"
    qdrant_collection_name: str = "enterprise_knowledge"

    rag_search_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    rag_dense_top_k: int = Field(default=20, ge=1, le=100)
    rag_sparse_top_k: int = Field(default=20, ge=1, le=100)
    rag_fusion_top_k: int = Field(default=15, ge=1, le=100)
    rag_rerank_top_n: int = Field(default=5, ge=1, le=30)
    rag_title_boost: float = Field(default=2.5, ge=1.0, le=10.0)
    rag_max_chunks_per_doc: int = Field(default=3, ge=1, le=20)

    # Redis & Session Memory
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "ent_agent"
    redis_socket_timeout_seconds: float = Field(default=2.0, gt=0)
    session_memory_backend: Literal["redis", "memory"] = "redis"
    session_ttl_seconds: int = Field(default=3600, ge=60)
    session_max_turns: int = Field(default=10, ge=1, le=50)

    # Middleware: Rate Limit, Timeout, Audit
    rate_limit_enabled: bool = True
    rate_limit_backend: Literal["redis", "memory"] = "redis"
    rate_limit_requests_per_minute: int = Field(default=15, ge=1, le=1000)
    rate_limit_max_concurrent: int = Field(default=2, ge=1, le=50)
    rate_limit_concurrency_lease_seconds: int = Field(default=210, ge=10, le=3600)
    rate_limit_fail_open: bool = True

    global_request_timeout_seconds: float = Field(default=60.0, gt=0)
    stream_request_timeout_seconds: float = Field(default=180.0, gt=0)

    audit_log_enabled: bool = True
    audit_log_path: str = "./logs/audit.jsonl"
    audit_log_retention_days: int = Field(default=30, ge=1, le=365)

    # Evaluation & HuggingFace mirror
    ragas_llm_model: str = ""
    hf_endpoint: str = ""

    @field_validator("openai_base_url", "qdrant_api_key", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def allowed_tables_set(self) -> set[str]:
        if not self.sql_allowed_tables.strip():
            return set()
        return {t.strip().lower() for t in self.sql_allowed_tables.split(",") if t.strip()}

    @property
    def intranet_field_map_dict(self) -> dict[str, str]:
        try:
            parsed = json.loads(self.intranet_search_field_map)
            return {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {"title": "title", "url": "url", "content": "content"}

    @property
    def project_registry_file(self) -> Path:
        return Path(self.project_registry_path)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
