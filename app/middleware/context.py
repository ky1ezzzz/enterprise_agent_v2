"""Request-scoped ContextVars for Request-ID, user identity, and audit collection."""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class AuditRecord:
    """Mutable per-request audit record populated across middleware and business services."""

    request_id: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    user_id: str = "anonymous"
    session_id: str | None = None
    method: str = ""
    path: str = ""
    client_ip: str = ""
    raw_query: str | None = None
    intent: str | None = None
    generated_sql: str | None = None
    sql_retried: int = 0
    hit_documents: list[dict[str, Any]] = field(default_factory=list)
    web_hits: list[dict[str, Any]] = field(default_factory=list)
    status_code: int = 200
    error_code: str | None = None
    error_detail_internal: str | None = None
    rate_limited: bool = False
    ttft_ms: float | None = None
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "request_id": self.request_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "method": self.method,
            "path": self.path,
            "client_ip": self.client_ip,
            "raw_query": self.raw_query,
            "intent": self.intent,
            "generated_sql": self.generated_sql,
            "sql_retried": self.sql_retried,
            "hit_documents": self.hit_documents,
            "web_hits": self.web_hits,
            "status_code": self.status_code,
            "error_code": self.error_code,
            "error_detail_internal": self.error_detail_internal,
            "rate_limited": self.rate_limited,
            "ttft_ms": self.ttft_ms,
            "latency_ms": round(self.latency_ms, 2),
        }


_request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_user_id_var: ContextVar[str] = ContextVar("user_id", default="anonymous")
_audit_record_var: ContextVar[AuditRecord | None] = ContextVar("audit_record", default=None)


def get_request_id() -> str:
    return _request_id_var.get()


def set_request_id(request_id: str) -> Token[str]:
    return _request_id_var.set(request_id)


def reset_request_id(token: Token[str]) -> None:
    _request_id_var.reset(token)


def get_user_id() -> str:
    return _user_id_var.get()


def set_user_id(user_id: str) -> Token[str]:
    return _user_id_var.set(user_id)


def reset_user_id(token: Token[str]) -> None:
    _user_id_var.reset(token)


def get_audit_record() -> AuditRecord | None:
    return _audit_record_var.get()


def set_audit_record(record: AuditRecord | None) -> Token[AuditRecord | None]:
    return _audit_record_var.set(record)


def reset_audit_record(token: Token[AuditRecord | None]) -> None:
    _audit_record_var.reset(token)


def record_audit_field(**kwargs: Any) -> None:
    """Safely update fields on the active request's AuditRecord (no-op outside request context)."""
    record = _audit_record_var.get()
    if record is None:
        return
    for key, value in kwargs.items():
        if value is None:
            continue
        if key == "raw_query" and isinstance(value, str):
            record.raw_query = value[:2000]
        elif key == "hit_documents" and isinstance(value, list):
            record.hit_documents = value[:20]
        elif key == "web_hits" and isinstance(value, list):
            record.web_hits = value[:20]
        elif hasattr(record, key):
            setattr(record, key, value)
