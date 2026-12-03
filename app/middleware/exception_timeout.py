"""Pure ASGI middleware for global request/SSE timeout and sanitized exception handling."""

from __future__ import annotations

import asyncio
import logging
import traceback

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.exceptions import (
    AppBaseError,
    RequestTimeoutError,
    sanitize_public_message,
)
from app.middleware.asgi_utils import (
    send_json_response,
    send_sse_error_event,
    upsert_header,
)
from app.middleware.context import get_request_id, record_audit_field

logger = logging.getLogger(__name__)


class ExceptionTimeoutMiddleware:
    """Enforces global timeouts (sync & SSE) and intercepts all errors without leaking internals."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        global_timeout_seconds: float = 60.0,
        stream_timeout_seconds: float = 180.0,
    ) -> None:
        self.app = app
        self.global_timeout_seconds = global_timeout_seconds
        self.stream_timeout_seconds = stream_timeout_seconds

    def _timeout_for_path(self, path: str) -> float | None:
        if path.startswith("/static") or path in ("/", "/favicon.ico"):
            return None
        if path.endswith("/stream"):
            return self.stream_timeout_seconds
        return self.global_timeout_seconds

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        timeout = self._timeout_for_path(path)
        request_id = get_request_id()

        response_started = False
        is_sse = path.endswith("/stream")

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started, is_sse
            if message["type"] == "http.response.start":
                response_started = True
                raw_headers = list(message.get("headers") or [])
                for k, v in raw_headers:
                    if k.lower() == b"content-type" and b"text/event-stream" in v.lower():
                        is_sse = True
                raw_headers = upsert_header(raw_headers, "X-Request-ID", request_id)
                message = {**message, "headers": raw_headers}
            await send(message)

        try:
            if timeout is not None:
                await asyncio.wait_for(
                    self.app(scope, receive, send_wrapper),
                    timeout=timeout,
                )
            else:
                await self.app(scope, receive, send_wrapper)
        except TimeoutError:
            err = RequestTimeoutError(
                internal_detail=f"Request timed out after {timeout}s on {path}",
            )
            logger.warning("Request timed out (%ss) on %s", timeout, path)
            record_audit_field(
                status_code=err.status_code,
                error_code=err.code,
                error_detail_internal=err.internal_detail,
            )
            await self._emit_error(send, err, request_id, response_started, is_sse)
        except AppBaseError as exc:
            logger.warning(
                "Handled application error [%s] (%d): %s",
                exc.code,
                exc.status_code,
                exc.internal_detail,
            )
            record_audit_field(
                status_code=exc.status_code,
                error_code=exc.code,
                error_detail_internal=exc.internal_detail,
            )
            await self._emit_error(send, exc, request_id, response_started, is_sse)
        except asyncio.CancelledError:
            # Propagate client disconnect / server shutdown cancellation cleanly
            raise
        except Exception as exc:
            tb_summary = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            logger.exception("Unhandled exception on %s: %s", path, tb_summary)
            safe_err = AppBaseError(
                public_message="系统内部处理异常，请稍后重试或联系管理员并提供 request_id",
                code="INTERNAL_ERROR",
                status_code=500,
                internal_detail=f"{type(exc).__name__}: {str(exc)[:400]}",
            )
            record_audit_field(
                status_code=500,
                error_code="INTERNAL_ERROR",
                error_detail_internal=safe_err.internal_detail,
            )
            await self._emit_error(send, safe_err, request_id, response_started, is_sse)

    @staticmethod
    async def _emit_error(
        send: Send,
        err: AppBaseError,
        request_id: str,
        response_started: bool,
        is_sse: bool,
    ) -> None:
        safe_msg = sanitize_public_message(
            err.public_message,
            fallback=err.default_public_message,
        )
        if not response_started:
            headers = {"X-Request-ID": request_id, **err.headers}
            await send_json_response(
                send,
                err.status_code,
                {
                    "error": {
                        "code": err.code,
                        "message": safe_msg,
                        "request_id": request_id,
                    }
                },
                headers=headers,
            )
        elif is_sse:
            await send_sse_error_event(
                send,
                code=err.code,
                message=safe_msg,
                request_id=request_id,
            )
