"""Pure ASGI Audit Log + Request-ID middleware writing structured JSONL entries."""

from __future__ import annotations

import json
import logging
import time
import uuid
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.middleware.asgi_utils import (
    get_client_ip,
    get_header,
    peek_json_body,
    sanitize_request_id,
    sanitize_user_id,
    upsert_header,
)
from app.middleware.context import (
    AuditRecord,
    reset_audit_record,
    reset_request_id,
    reset_user_id,
    set_audit_record,
    set_request_id,
    set_user_id,
)

logger = logging.getLogger(__name__)

_SKIP_AUDIT_PREFIXES: tuple[str, ...] = ("/static", "/favicon.ico", "/docs", "/openapi.json", "/redoc")
_BODY_PEEK_PATHS: frozenset[str] = frozenset(
    {
        "/api/v1/agent/chat",
        "/api/v1/agent/chat/stream",
        "/api/v1/sql/query",
        "/api/v1/knowledge/search",
        "/api/v1/search/web",
    }
)


class JsonlAuditWriter:
    """Thread-safe daily-rotating JSONL writer for enterprise audit logs."""

    def __init__(self, log_path: str | Path, retention_days: int = 30) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._logger = logging.getLogger(f"enterprise_agent.audit.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        for h in list(self._logger.handlers):
            self._logger.removeHandler(h)
        handler = TimedRotatingFileHandler(
            filename=str(self.log_path),
            when="midnight",
            interval=1,
            backupCount=retention_days,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(handler)
        self._handler = handler

    def write(self, record: AuditRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False)
        self._logger.info(line)
        self._handler.flush()

    def close(self) -> None:
        self._logger.removeHandler(self._handler)
        self._handler.close()


class AuditLogMiddleware:
    """Outermost pure ASGI middleware initializing Request-ID, User-ID, and writing full audit logs."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        enabled: bool = True,
        log_path: str | Path = "./logs/audit.jsonl",
        retention_days: int = 30,
    ) -> None:
        self.app = app
        self.enabled = enabled
        self.writer = JsonlAuditWriter(log_path, retention_days) if enabled else None

    @staticmethod
    def _should_audit(path: str) -> bool:
        if path == "/" or path == "/health":
            return False
        return not any(path.startswith(p) for p in _SKIP_AUDIT_PREFIXES)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_ts = time.perf_counter()
        path = str(scope.get("path", ""))
        method = str(scope.get("method", "GET")).upper()
        client_ip = get_client_ip(scope)

        # 1. Request-ID: trust valid upstream X-Request-ID (e.g. Nginx), else generate
        incoming_req_id = sanitize_request_id(get_header(scope, "x-request-id"))
        request_id = incoming_req_id or f"req_{uuid.uuid4().hex[:16]}"

        # 2. Peek JSON body once on business query endpoints to capture raw_query/session_id/user_id
        body_dict = None
        if path in _BODY_PEEK_PATHS:
            body_dict, receive = await peek_json_body(scope, receive)

        # 3. Resolve user_id priority: X-User-ID header -> JSON body user_id -> client IP fallback
        header_uid = sanitize_user_id(get_header(scope, "x-user-id"))
        body_uid = (
            sanitize_user_id(str(body_dict.get("user_id")))
            if isinstance(body_dict, dict) and body_dict.get("user_id")
            else None
        )
        user_id = header_uid or body_uid or f"ip:{client_ip}"

        raw_query: str | None = None
        session_id: str | None = None
        if isinstance(body_dict, dict):
            for qk in ("message", "question", "query"):
                if body_dict.get(qk):
                    raw_query = str(body_dict[qk])[:2000]
                    break
            if body_dict.get("session_id"):
                session_id = str(body_dict["session_id"])[:128]

        record = AuditRecord(
            request_id=request_id,
            user_id=user_id,
            session_id=session_id,
            method=method,
            path=path,
            client_ip=client_ip,
            raw_query=raw_query,
        )

        # Store on scope state for downstream inspection
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        state["user_id"] = user_id

        req_tok = set_request_id(request_id)
        uid_tok = set_user_id(user_id)
        aud_tok = set_audit_record(record)

        first_body_sent = False

        async def send_wrapper(message: Message) -> None:
            nonlocal first_body_sent
            if message["type"] == "http.response.start":
                record.status_code = int(message.get("status", 200))
                raw_headers = list(message.get("headers") or [])
                raw_headers = upsert_header(raw_headers, "X-Request-ID", request_id)
                message = {**message, "headers": raw_headers}
            elif message["type"] == "http.response.body" and not first_body_sent:
                if message.get("body"):
                    first_body_sent = True
                    record.ttft_ms = round((time.perf_counter() - start_ts) * 1000.0, 2)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            record.latency_ms = (time.perf_counter() - start_ts) * 1000.0
            if self.enabled and self.writer is not None and self._should_audit(path):
                try:
                    self.writer.write(record)
                    logger.info(
                        "AUDIT %s %s status=%d intent=%s sql=%s docs=%d latency=%.1fms",
                        method,
                        path,
                        record.status_code,
                        record.intent or "-",
                        "yes" if record.generated_sql else "no",
                        len(record.hit_documents),
                        record.latency_ms,
                    )
                except Exception as exc:
                    logger.warning("Failed to write audit log: %s", exc)
            reset_audit_record(aud_tok)
            reset_user_id(uid_tok)
            reset_request_id(req_tok)
